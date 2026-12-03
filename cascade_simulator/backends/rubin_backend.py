"""Head-wise tensor parallelism over Rubin's NVLink fabric."""

import math
from dataclasses import dataclass, replace

from cascade_simulator.model_profiles import BF16, INT32

DEFAULT_NVLINK_GBPS = 1800
DEFAULT_NVLINK_HOP_NS = 900


class UnsupportedPartitionError(ValueError):
    """The model's dimensions cannot be evenly partitioned across all ranks."""


@dataclass(frozen=True)
class RubinTP:
    devices: int
    nvlink_gbps: float = DEFAULT_NVLINK_GBPS
    hop_ns: float = DEFAULT_NVLINK_HOP_NS

    def __post_init__(self):
        if type(self.devices) is not int or self.devices < 2:
            raise ValueError("NVLink tensor parallelism needs at least two Rubin devices")
        if not math.isfinite(self.nvlink_gbps) or self.nvlink_gbps <= 0:
            raise ValueError("NVLink bandwidth must be finite and positive")
        if not math.isfinite(self.hop_ns) or self.hop_ns < 0:
            raise ValueError("NVLink hop latency must be finite and nonnegative")

    def shard(self, model):
        spec, ranks = model.spec, self.devices
        dimensions = (spec.q_heads, spec.vocab, spec.expert_width, spec.dense_width)
        if any(size % ranks for size in dimensions):
            raise UnsupportedPartitionError(f"{spec.name} cannot evenly shard query heads, vocabulary, and FFN widths "
                                            f"across {ranks} Rubin devices")
        shards = min(spec.kv_heads, ranks)
        if spec.kv_heads % shards or ranks % shards:
            raise UnsupportedPartitionError(f"TP{ranks} cannot evenly shard or replicate {spec.kv_heads} KV heads")
        spec = replace(spec, q_heads=spec.q_heads // ranks, kv_heads=spec.kv_heads // shards,
                       vocab=spec.vocab // ranks, expert_width=spec.expert_width // ranks,
                       dense_width=spec.dense_width // ranks)
        return replace(model, spec=spec)

    def all_reduce(self, rows, hidden):
        # Reduce-scatter plus all-gather on a logical ring. The rate is per rank and per direction.
        return self.ring_transfer(2 * (self.devices - 1), rows * hidden * BF16 / self.devices)

    def shard_ffn(self, model):
        spec, ranks = model.spec, self.devices
        if any(width % ranks for width in (spec.vocab, spec.expert_width, spec.dense_width)):
            raise UnsupportedPartitionError(f"{spec.name} cannot evenly shard vocabulary and FFN widths "
                                            f"across {ranks} Rubin devices")
        return replace(model, spec=replace(spec, vocab=spec.vocab // ranks,
                                           expert_width=spec.expert_width // ranks,
                                           dense_width=spec.dense_width // ranks))

    def broadcast(self, size):
        # Forward one copy per round on the same logical ring as the other collectives.
        return self.ring_transfer(self.devices - 1, size)

    def gather_token_candidates(self, batch):
        # All-gather each rank's local argmax score and its token ID.
        return self.ring_transfer(self.devices - 1, batch * (BF16 + INT32))

    def ring_transfer(self, rounds, bytes_per_round):
        return (rounds * bytes_per_round,
                rounds * (bytes_per_round / (self.nvlink_gbps * 1e9) + self.hop_ns * 1e-9))
