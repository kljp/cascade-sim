"""Tile-level timing for CASCADE decode GQA with FuseMax-style resource binding."""

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import NamedTuple

from cascade_simulator.model_profiles import BF16, INT32, PRECISION_BITS


ATTENTION_OPTIONS = ("attention-tile-size", "attention-softmax-tops", "attention-reduction-gops",
                     "attention-special-gops", "attention-conversion-gops", "attention-overlap")
PES_PER_CHIPLET = 2
SRAM_PER_PE = 2 * 1024**2
SOFTMAX_OPS_PER_SCORE = 11


@dataclass(frozen=True)
class AttentionOptions:
    tile_size: int = 128
    softmax_tops: float = 11
    reduction_gops: float = 128
    special_gops: float = 32
    conversion_gops: float = 128
    overlap: bool = True

    def __post_init__(self):
        if type(self.tile_size) is not int or self.tile_size < 1:
            raise ValueError("Attention tile size must be a positive integer")
        rates = (self.softmax_tops, self.reduction_gops, self.special_gops, self.conversion_gops)
        if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
            raise ValueError("Attention operation rates must be finite and positive")

    def report(self, chip):
        return {**asdict(self), "fp32_arithmetic_gflops": chip.vector_tops * 1000,
                "simd_efficiency": chip.vector_efficiency, "pes_per_chiplet": PES_PER_CHIPLET,
                "sram_bytes_per_pe": SRAM_PER_PE, "model": "fusemax-inspired",
                "tensor_softmax_ops_per_score": SOFTMAX_OPS_PER_SCORE,
                "softmax_rate_basis": "methodology default: 22 BF16 TFLOPS / 2 FLOPs per array operation",
                "simd_specialized_rate_basis": "uncalibrated analytical assumptions for state and format work",
                "accumulator_precision": "fp32 assumed"}


def add_attention_arguments(parser):
    group = parser.add_argument_group("CASCADE decode attention")
    group.add_argument("--attention-tile-size", type=int, help="KV tokens per tile (default: 128)")
    group.add_argument("--attention-softmax-tops", type=float,
                       help="Tensor-array throughput for score-wise softmax in TOPS per chiplet (default: 11)")
    group.add_argument("--attention-reduction-gops", type=float,
                       help="Billions of effective reduction operations/s per chiplet (default: 128)")
    group.add_argument("--attention-special-gops", type=float,
                       help="Billions of exponentials or reciprocals/s per chiplet (default: 32)")
    group.add_argument("--attention-conversion-gops", type=float,
                       help="Billions of converted elements/s per chiplet (default: 128)")
    group.add_argument("--attention-overlap", choices=("on", "off"),
                       help="Overlap eligible work across tiles (default: on)")


def attention_from_arguments(args):
    settings = {name: getattr(args, f"attention_{name}")
                for name in ("tile_size", "softmax_tops", "reduction_gops", "special_gops", "conversion_gops")}
    return AttentionOptions(**{k: v for k, v in settings.items() if v is not None},
                            overlap=args.attention_overlap != "off")


class VectorWork(NamedTuple):
    arithmetic: int = 0
    reduction: int = 0
    special: int = 0
    conversion: int = 0


def vector_times(work, chip, options, pe_count=1):
    rates = (chip.vector_tops * 1000, options.reduction_gops, options.special_gops, options.conversion_gops)
    return tuple(ops * pe_count / (rate * 1e9 * chip.vector_efficiency) for ops, rate in zip(work, rates))


def normalization_work(rows, width, sinks):
    # Include the sink as a zero-value virtual score once, with a stable rescale.
    return VectorWork(rows * (width + 6 * sinks), rows * sinks, rows * (1 + 2 * sinks),
                      rows * width)


def merge_work(rows, width):
    return VectorWork(rows * (3 * width + 5), rows, 2 * rows)


class Service(NamedTuple):
    kv_read: float = 0
    qk: float = 0
    softmax: float = 0
    av: float = 0
    update: float = 0
    normalize: float = 0
    arithmetic: float = 0
    reduction: float = 0
    special: float = 0
    conversion: float = 0
    vector_ops: float = 0
    other_hbm: float = 0
    kv_convert: float = 0
    query_prepare: float = 0
    local_merge: float = 0

    @property
    def vector(self):
        return self.arithmetic + self.reduction + self.special + self.conversion

    @property
    def tensor(self):
        return self.qk + self.softmax + self.av

    @property
    def hbm(self):
        return self.kv_read + self.other_hbm

    @property
    def bottleneck(self):
        return max(("hbm", "tensor", "vector"), key=lambda name: getattr(self, name))

    def report(self, scale):
        return {name: value * scale for name, value in zip(self._fields, self)
                if name not in ("vector_ops", "other_hbm")}


ATTENTION_SERVICE_FIELDS = tuple(Service().report(1))


class Timeline(NamedTuple):
    read_end: float = 0
    av_end: float = 0
    previous_av_end: float = 0
    update_end: float = 0
    previous_update_end: float = 0

    def advance(self, service, overlap):
        if not overlap:
            done = self.update_end + sum(service[:5]) + service.kv_convert
            return Timeline(update_end=done)
        # The alternating KV buffer can be reused once AV has consumed it.
        read_end = max(self.read_end, self.previous_av_end) + service.kv_read
        conversion_end = (max(read_end, self.update_end) + service.kv_convert
                          if service.kv_convert else read_end)
        # QK, score-wise softmax and AV share the Tensor array. The next
        # Tensor tile can overlap the previous SIMD update on a second output buffer.
        score_end = max(self.av_end, conversion_end) + service.qk + service.softmax
        av_end = max(score_end, self.previous_update_end) + service.av
        update_end = max(av_end, self.update_end) + service.update
        return Timeline(read_end, av_end, self.av_end, update_end, self.update_end)


class AttentionWave:
    """One set of resident KV groups, scheduled in lockstep on both PEs."""

    def __init__(self, groups, queries_per_group, width, kv_bytes, storage, compute, sinks, finalize,
                 chip, options, *, sequence_shards=1, cores=PES_PER_CHIPLET, update_ops=3):
        self.groups = groups
        self.rows = groups * queries_per_group
        self.width = width
        self.kv_bytes = kv_bytes
        self.chip, self.options = chip, options
        self.storage, self.compute = storage, compute
        self.sinks = sinks and finalize
        self.sequence_shards = sequence_shards
        self.cores = cores
        self.update_ops = update_ops
        self.tile_size = options.tile_size * sequence_shards
        self.pe_rows = ((groups + cores - 1) // cores) * queries_per_group
        self.pe_groups = self.pe_rows // queries_per_group
        self.bw = chip.hbm_tbps * chip.hbm_efficiency * 1e12
        rate = chip.kv_cache_tensor_tflops or chip.tensor_tflops
        self.tensor_rate = rate * chip.tensor_efficiency * 1e12 / cores
        self.softmax_rate = options.softmax_tops * chip.tensor_efficiency * 1e12 / cores
        self.input_bytes = BF16 * (self.rows * width + self.rows * self.sinks)
        self.output_bytes = BF16 * self.rows * width * finalize
        query_cast = VectorWork(conversion=self.pe_rows * width * (compute != "bf16"))
        norm = normalization_work(self.pe_rows, width, self.sinks) if finalize else VectorWork()
        merge = VectorWork(*(ops * (sequence_shards - 1) for ops in merge_work(self.rows, width)))
        query_time = vector_times(query_cast, chip, options, cores)
        norm_time = vector_times(norm, chip, options, cores)
        merge_time = vector_times(merge, chip, options, PES_PER_CHIPLET)
        fixed_vector = tuple(a + b + c for a, b, c in zip(query_time, norm_time, merge_time))
        self.fixed = Service(query_prepare=sum(query_time), normalize=sum(norm_time),
                             local_merge=sum(merge_time),
                             arithmetic=fixed_vector[0], reduction=fixed_vector[1],
                             special=fixed_vector[2], conversion=fixed_vector[3],
                             vector_ops=(sum(query_cast) * sequence_shards + sum(norm)) * self.rows / self.pe_rows
                             + sum(merge),
                             other_hbm=(self.input_bytes + self.output_bytes) / self.bw)
        start = self.input_bytes / self.bw + sum(query_time)
        self.prefix = [Timeline(read_end=start, update_end=start)]
        self.tiles = {}

    def tile(self, tokens, first):
        key = (tokens, first)
        if key not in self.tiles:
            pe_tokens = (tokens + self.sequence_shards - 1) // self.sequence_shards
            scores = self.pe_rows * pe_tokens
            # Score-wise max, exponentials and sums are priced on the array.
            # SIMD computes one exponential and rescales the FP32 sum and output per row.
            rows_to_update = 0 if first else self.pe_rows
            update = VectorWork(rows_to_update * (2 * self.width + self.update_ops), special=rows_to_update)
            cast_elements = 2 * self.pe_groups * self.width * pe_tokens * (self.storage != self.compute)
            cast = VectorWork(conversion=cast_elements)
            update_times = vector_times(update, self.chip, self.options, self.cores)
            cast_time = vector_times(cast, self.chip, self.options, self.cores)[3]
            tensor_s = 2 * scores * self.width / self.tensor_rate
            ops = (sum(update) * self.rows / self.pe_rows * min(tokens, self.sequence_shards)
                   + 2 * self.groups * self.width * tokens * (self.storage != self.compute))
            self.tiles[key] = Service(
                kv_read=self.groups * tokens * self.kv_bytes / self.bw, qk=tensor_s, av=tensor_s,
                softmax=scores * SOFTMAX_OPS_PER_SCORE / self.softmax_rate,
                update=sum(update_times), kv_convert=cast_time, arithmetic=update_times[0],
                special=update_times[2], conversion=cast_time, vector_ops=ops)
        return self.tiles[key]

    def seconds(self, slots):
        full, tail = divmod(slots, self.tile_size)
        while len(self.prefix) <= full:
            service = self.tile(self.tile_size, len(self.prefix) == 1)
            self.prefix.append(self.prefix[-1].advance(service, self.options.overlap))
        state = self.prefix[full]
        if tail:
            state = state.advance(self.tile(tail, full == 0), self.options.overlap)
        return state.update_end + self.fixed.local_merge + self.fixed.normalize + self.output_bytes / self.bw

    def service(self, slots):
        full, tail = divmod(slots, self.tile_size)
        portions = [(self.fixed, 1)]
        if full:
            portions.append((self.tile(self.tile_size, True), 1))
            if full > 1:
                portions.append((self.tile(self.tile_size, False), full - 1))
        if tail:
            portions.append((self.tile(tail, full == 0), 1))
        return sum_services(portions)


def sum_services(portions):
    return Service(*(math.fsum(service[i] * count for service, count in portions)
                     for i in range(len(Service._fields))))


class Attention:
    """Model the chiplet's attention time and report work independently of overlap."""

    def __init__(self, model, chip, options, batch, heads, kv_heads, kv_bytes, cp):
        self.groups = batch * kv_heads
        self.rows = batch * heads
        self.width = model.spec.head_dim
        self.kv_bytes = kv_bytes
        self.sinks = model.spec.attention_sinks and cp == 1
        self.finalize = cp == 1
        self.launch_s = chip.launch_us * 1e-6
        queries = heads // kv_heads
        storage, compute = model.kv_cache_stored_precision, model.kv_cache_compute_precision
        tile = options.tile_size
        # Double-buffer packed KV, scores, and probabilities. Include converted KV
        # when needed plus resident Q, running state, and two AV output buffers.
        compute_bits = PRECISION_BITS[compute]
        tensor_bytes = (self.width * compute_bits + 7) // 8
        kv_sram = kv_bytes + 2 * tensor_bytes * (storage != compute)
        state_bytes = BF16 * self.width + INT32 * (3 * self.width + 2) + BF16 * self.sinks
        prob_bytes = (tile * compute_bits + 7) // 8
        query_sram = state_bytes + 2 * (tile * INT32 + prob_bytes) + tensor_bytes * (compute != "bf16")
        group_sram = 2 * tile * kv_sram + queries * query_sram
        groups_per_pe = SRAM_PER_PE // group_sram
        if not groups_per_pe:
            raise ValueError(f"Attention tile size {tile} exceeds the SRAM budget for one KV group")
        capacity = groups_per_pe * PES_PER_CHIPLET
        full, tail = divmod(self.groups, capacity)
        self.peak_sram_bytes_per_pe = ((min(self.groups, capacity) + PES_PER_CHIPLET - 1)
                                      // PES_PER_CHIPLET * group_sram)
        self.waves = [
            (AttentionWave(size, queries, self.width, kv_bytes, storage, compute, self.sinks,
                           self.finalize, chip, options), count)
            for size, count in ((capacity, full), (tail, bool(tail))) if count
        ]
        # A single group can split its sequence across the otherwise idle PE.
        self.split_wave = (AttentionWave(1, queries, self.width, kv_bytes, storage, compute,
                                         self.sinks, self.finalize, chip, options,
                                         sequence_shards=PES_PER_CHIPLET)
                           if self.groups == 1 else None)

    def seconds(self, slots):
        if self.split_wave is not None and slots >= PES_PER_CHIPLET:
            return self.launch_s + self.split_wave.seconds(slots)
        return self.launch_s + sum(wave.seconds(slots) * count for wave, count in self.waves)

    def service(self, slots):
        if self.split_wave is not None and slots >= PES_PER_CHIPLET:
            return self.split_wave.service(slots)
        return sum_services([(wave.service(slots), count) for wave, count in self.waves])

    def aggregate(self, slots):
        counts = Counter(slots)
        samples = [(self.service(n), self.seconds(n), count) for n, count in counts.items()]
        services = sum_services([(service, count) for service, _, count in samples])
        memory_calls = sum(count for service, _, count in samples if service.bottleneck == "hbm")
        return services, math.fsum(seconds * count for _, seconds, count in samples), memory_calls
