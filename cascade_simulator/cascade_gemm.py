"""CASCADE GEMM tile traffic and double-buffered latency estimates."""

import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

from cascade_simulator.cascade_attention import PES_PER_CHIPLET, SRAM_PER_PE
from cascade_simulator.model_profiles import BF16, INT32, PRECISION_BITS, matrix_bytes

GEMM_OPTIONS = ("gemm-tile-m", "gemm-tile-n", "gemm-tile-k")


@dataclass(frozen=True)
class GemmTile:
    m: int = 16
    n: int = 64
    k: int = 64

    def __post_init__(self):
        if any(type(dim) is not int or dim < 1 for dim in (self.m, self.n, self.k)):
            raise ValueError("GEMM tile dimensions must be positive integers")
        if self.scratchpad_bytes > SRAM_PER_PE:
            raise ValueError(f"GEMM tile needs {self.scratchpad_bytes:,} bytes per PE; only "
                             f"{SRAM_PER_PE:,} bytes are available")

    @property
    def scratchpad_bytes(self):
        return 2 * BF16 * self.k * (self.m + self.n) + INT32 * self.m * self.n

    def report(self):
        return {**asdict(self), "scratchpad_bytes_per_pe": self.scratchpad_bytes}


def add_gemm_arguments(parser):
    group = parser.add_argument_group("CASCADE GEMM tiles")
    for axis, value in asdict(GemmTile()).items():
        group.add_argument(f"--gemm-tile-{axis}", type=int, help=f"Tile {axis.upper()} dimension (default: {value})")


def gemm_from_arguments(args):
    settings = {axis: getattr(args, f"gemm_tile_{axis}") for axis in ("m", "n", "k")}
    return GemmTile(**{axis: value for axis, value in settings.items() if value is not None})


@lru_cache(maxsize=256)
def routed_row_counts(batch, experts, top_k, routing):
    """Return (rows per expert, number of experts) for active grouped GEMMs."""
    if routing == "max-distinct":
        active = min(experts, batch * top_k)
        width, extra = divmod(batch * top_k, active)
        return ((width, active - extra), (width + 1, extra)) if extra else ((width, active),)
    if top_k == experts:
        return ((batch, experts),)
    p = top_k / experts
    log_p, log_q, log_factorial = math.log(p), math.log1p(-p), math.lgamma(batch + 1)
    return tuple((rows, experts * math.exp(
        log_factorial - math.lgamma(rows + 1) - math.lgamma(batch - rows + 1)
        + rows * log_p + (batch - rows) * log_q))
        for rows in range(1, batch + 1))


def gemm_work(model, tile, work, rows, inputs, outputs, component, matrices, expert_rows):
    storage, compute = model.storage_for(component), model.compute_precision
    matrix_loads = (math.fsum(math.ceil(m / tile.m) * count for m, count in expert_rows)
                    if expert_rows is not None else matrices * math.ceil(rows / tile.m))
    columns = math.ceil(outputs / PES_PER_CHIPLET)
    n_tiles = math.ceil(columns / tile.n) + math.ceil((outputs - columns) / tile.n)
    rereads = max(0, matrix_loads - matrices)
    extra_weights = rereads * matrix_bytes(inputs, outputs, storage)
    extra_activations = rows * inputs * max(0, n_tiles - 1)
    work = replace(work, weight_bytes=work.weight_bytes + extra_weights,
                   activation_bytes=work.activation_bytes + BF16 * extra_activations,
                   vector_ops=work.vector_ops + rereads * inputs * outputs * (storage != compute)
                   + extra_activations * (compute != "bf16"))
    dq_ops = matrix_loads * inputs * outputs * (PRECISION_BITS[storage] < PRECISION_BITS[compute])
    return work, dq_ops


def gemm_seconds(chip, tile, cost, work, rows, inputs, outputs, storage, expert_rows):
    """Resource bottleneck plus unavoidable startup and drain for the tiled operator."""
    columns = min(outputs, tile.n * PES_PER_CHIPLET)
    k_first, k_last = min(inputs, tile.k), (inputs - 1) % tile.k + 1
    m_first, m_last = min(rows, tile.m), (rows - 1) % tile.m + 1
    if expert_rows is not None:
        active = math.fsum(count for _, count in expert_rows)
        m_first = math.fsum(min(m, tile.m) * count for m, count in expert_rows) / active
        m_last = math.fsum(((m - 1) % tile.m + 1) * count for m, count in expert_rows) / active
    n_last = (outputs - 1) % (tile.n * PES_PER_CHIPLET) + 1
    bw = chip.hbm_tbps * chip.hbm_efficiency * 1e12
    first_load = (BF16 * m_first * k_first * min(columns, PES_PER_CHIPLET)
                  + matrix_bytes(k_first, columns, storage)) / bw
    last_store = BF16 * m_last * n_last / bw
    last_matmul = 2 * m_last * n_last * k_last / (chip.tensor_tflops * chip.tensor_efficiency * 1e12)
    reads = (work.hbm_bytes - BF16 * rows * outputs) / bw
    return max(cost.roofline_s, first_load + cost.compute_s + last_store, reads + last_matmul + last_store)
