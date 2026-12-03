"""Transformer workload profiles and operation-level traffic estimates."""

from dataclasses import dataclass
from math import expm1, log1p

BF16 = 2
INT32 = 4
STORED_PRECISIONS = ("bf16", "fp16", "fp8", "mxfp4")
COMPUTE_PRECISIONS = ("bf16", "fp16", "fp8", "fp4")
PRECISION_BITS = {"bf16": 16, "fp16": 16, "fp8": 8, "fp4": 4, "mxfp4": 4}
EXPERT_ROUTING_MODES = ("expected", "max-distinct")
DEFAULT_EXPERT_ROUTING = "expected"


@dataclass(frozen=True)
class Work:
    operation: str
    tensor_flops: float = 0
    vector_ops: float = 0
    weight_bytes: float = 0
    activation_bytes: float = 0
    kv_read_bytes: float = 0
    kv_write_bytes: float = 0

    @property
    def hbm_bytes(self):
        return self.weight_bytes + self.activation_bytes + self.kv_read_bytes + self.kv_write_bytes


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: tuple[str, ...]
    hidden: int
    expert_width: int
    q_heads: int
    kv_heads: int
    head_dim: int
    experts: int
    top_k: int
    vocab: int
    max_context: int = 131_072
    window: int | None = None
    shared_experts: int = 0
    dense_width: int = 0
    qkv_bias: bool = False
    output_bias: bool = False
    expert_bias: bool = False
    router_bias: bool = False
    router_correction_bias: bool = False
    attention_sinks: bool = False
    qk_norm: bool = False
    rotary_fraction: float = 1
    swiglu_ops: int = 5
    default_expert_storage: str = "bf16"
    default_projection_storage: str = "bf16"
    default_compute: str = "bf16"


GPT_OSS = ModelSpec(
    "GPT-OSS-120B", ("sliding", "full") * 18, 2880, 2880, 64, 8, 64, 128, 4, 201_088,
    window=128, qkv_bias=True, output_bias=True, expert_bias=True, router_bias=True,
    attention_sinks=True, swiglu_ops=9, default_expert_storage="mxfp4",
)
QWEN3 = ModelSpec(
    "Qwen3-30B-A3B", ("full",) * 48, 2048, 768, 32, 4, 128, 128, 8, 151_936,
    qk_norm=True,
)
GLM_AIR = ModelSpec(
    "GLM-4.5-Air", ("full_dense",) + ("full",) * 45, 4096, 1408, 96, 8, 128, 128, 8, 151_552,
    shared_experts=1, dense_width=10_944, qkv_bias=True, router_correction_bias=True,
    rotary_fraction=0.5, default_expert_storage="fp8", default_projection_storage="fp8",
)
MODEL_PROFILES = {
    "gpt-oss-120b": GPT_OSS,
    "qwen3-30b-a3b": QWEN3,
    "glm-4.5-air": GLM_AIR,
}


def matrix_bytes(inputs, outputs, precision):
    if precision == "fp8":
        return outputs * (inputs + 4)  # One FP32 scale per output channel.
    if precision == "mxfp4":
        return outputs * ((inputs + 31) // 32) * 17  # 16 packed bytes + 1 scale byte.
    return inputs * outputs * BF16


def causal_pairs(context, window=None):
    ramp = context if window is None else min(context, window)
    return ramp * (ramp + 1) // 2 + (context - ramp) * ramp


@dataclass(frozen=True)
class Model:
    spec: ModelSpec
    stored_precision: str | None = None
    compute_precision: str | None = None
    kv_cache_stored_precision: str = "bf16"
    kv_cache_compute_precision: str | None = None
    expert_routing: str = DEFAULT_EXPERT_ROUTING

    def __post_init__(self):
        if self.expert_routing not in EXPERT_ROUTING_MODES:
            raise ValueError(f"Unsupported expert routing: {self.expert_routing}")
        if self.stored_precision is not None and self.stored_precision not in STORED_PRECISIONS:
            raise ValueError(f"Unsupported stored precision: {self.stored_precision}")
        compute = self.spec.default_compute if self.compute_precision is None else self.compute_precision
        if compute not in COMPUTE_PRECISIONS:
            raise ValueError(f"Unsupported compute precision: {compute}")
        object.__setattr__(self, "compute_precision", compute)
        if self.kv_cache_stored_precision not in STORED_PRECISIONS:
            raise ValueError(f"Unsupported KV cache stored precision: {self.kv_cache_stored_precision}")
        kv_compute = compute if self.kv_cache_compute_precision is None else self.kv_cache_compute_precision
        if kv_compute not in COMPUTE_PRECISIONS:
            raise ValueError(f"Unsupported KV cache compute precision: {kv_compute}")
        object.__setattr__(self, "kv_cache_compute_precision", kv_compute)

    @property
    def q(self):
        return self.spec.q_heads * self.spec.head_dim

    @property
    def kv(self):
        return 2 * self.spec.kv_heads * self.spec.head_dim

    @property
    def qkv(self):
        return self.q + self.kv

    @property
    def kv_cache_bytes_per_token(self):
        return matrix_bytes(self.spec.head_dim, 2 * self.spec.kv_heads,
                            self.kv_cache_stored_precision)

    def storage_for(self, component):
        if self.stored_precision is not None:
            return self.stored_precision
        if component in ("routed_experts", "shared_experts"):
            return self.spec.default_expert_storage
        if component in ("attention", "dense_ffn"):
            return self.spec.default_projection_storage
        return "bf16"

    def precision_report(self):
        components = ["embedding", "attention", "router", "routed_experts", "lm_head"]
        if self.spec.shared_experts:
            components.append("shared_experts")
        if self.spec.dense_width:
            components.append("dense_ffn")
        storage = {name: self.storage_for(name) for name in components}
        formats = set(storage.values())
        return {
            "stored_precision": next(iter(formats)) if len(formats) == 1 else "mixed",
            "stored_precision_by_component": storage,
            "compute_precision": self.compute_precision,
            "activation_precision": "bf16",
            "kv_cache_precision": self.kv_cache_stored_precision,
            "kv_cache_stored_precision": self.kv_cache_stored_precision,
            "kv_cache_compute_precision": self.kv_cache_compute_precision,
        }

    def linear_bytes(self, inputs, outputs, component, bias=False):
        return matrix_bytes(inputs, outputs, self.storage_for(component)) + BF16 * outputs * bias

    def weight_bytes(self):
        spec = self.spec
        attention = self.linear_bytes(spec.hidden, self.qkv, "attention", spec.qkv_bias)
        attention += self.linear_bytes(self.q, spec.hidden, "attention", spec.output_bias)
        attention += BF16 * (spec.q_heads * spec.attention_sinks + 2 * spec.head_dim * spec.qk_norm)
        block_common = attention + 2 * spec.hidden * BF16
        routed = spec.experts * self.ffn_bytes(spec.expert_width, "routed_experts", spec.expert_bias)
        shared = spec.shared_experts * self.ffn_bytes(spec.expert_width, "shared_experts")
        router = self.linear_bytes(spec.hidden, spec.experts, "router", spec.router_bias)
        router += spec.experts * INT32 * spec.router_correction_bias
        dense = self.ffn_bytes(spec.dense_width, "dense_ffn") if spec.dense_width else 0
        return (
            len(spec.layers) * block_common
            + (len(spec.layers) - spec.layers.count("full_dense")) * (routed + shared + router)
            + spec.layers.count("full_dense") * dense
            + self.linear_bytes(spec.hidden, spec.vocab, "embedding")
            + self.linear_bytes(spec.hidden, spec.vocab, "lm_head")
            + spec.hidden * BF16
        )

    def ffn_bytes(self, width, component, bias=False):
        h = self.spec.hidden
        return self.linear_bytes(h, 2 * width, component, bias) + self.linear_bytes(width, h, component, bias)

    def cache_bytes(self, batch, context):
        spec = self.spec
        slots = sum(min(context, spec.window) if layer == "sliding" else context for layer in spec.layers)
        return batch * slots * self.kv_cache_bytes_per_token

    def workspace_bytes(self, rows, batch):
        spec = self.spec
        attention = BF16 * rows * (2 * spec.hidden + self.qkv + self.q)
        routed = spec.top_k * rows
        route_metadata = routed * (BF16 + INT32)
        moe = BF16 * (rows * spec.hidden + routed * (max(spec.hidden, spec.expert_width)
                                                    + 2 * spec.expert_width))
        shared = rows * spec.hidden * BF16 * bool(spec.shared_experts)
        dense = BF16 * rows * (spec.hidden + max(spec.hidden, spec.dense_width) + 2 * spec.dense_width)
        logits = BF16 * batch * (spec.hidden + spec.vocab)
        return max(attention, moe + route_metadata + shared, dense, logits)

    def embedding(self, rows):
        h = self.spec.hidden
        return Work("token_embedding", vector_ops=rows * h * (self.storage_for("embedding") != "bf16"),
                    weight_bytes=self.linear_bytes(h, rows, "embedding"),
                    activation_bytes=rows * (INT32 + h * BF16))

    def norm(self, name, rows):
        h = self.spec.hidden
        return Work(name, vector_ops=4 * rows * h, weight_bytes=h * BF16,
                    activation_bytes=2 * rows * h * BF16)

    def projection(self, name, rows, inputs, outputs, component, bias=False, matrices=1):
        elements = inputs * outputs
        weight_conversion = matrices * elements * (self.storage_for(component) != self.compute_precision)
        input_conversion = rows * inputs * (self.compute_precision != "bf16")
        return Work(
            name,
            tensor_flops=2 * rows * elements,
            vector_ops=weight_conversion + input_conversion + rows * outputs * bias,
            weight_bytes=matrices * self.linear_bytes(inputs, outputs, component, bias),
            activation_bytes=rows * (inputs + outputs) * BF16,
        )

    def residual(self, name, rows):
        return Work(name, vector_ops=rows * self.spec.hidden,
                    activation_bytes=3 * rows * self.spec.hidden * BF16)

    def before_attention(self, rows):
        spec = self.spec
        operations = [
            self.norm("attention_rms_norm", rows),
            self.projection("qkv_projection", rows, spec.hidden, self.qkv, "attention", spec.qkv_bias),
        ]
        qk = self.q + self.kv // 2
        if spec.qk_norm:
            operations.append(Work("qk_rms_norm", vector_ops=4 * rows * qk,
                                   weight_bytes=2 * spec.head_dim * BF16,
                                   activation_bytes=2 * rows * qk * BF16))
        rotary = int(qk * spec.rotary_fraction)
        operations.append(Work("rope", vector_ops=3 * rows * rotary,
                               activation_bytes=2 * rows * rotary * BF16))
        return operations

    def kv_cache_write(self, rows):
        elements = rows * self.kv
        return Work(
            "kv_cache_write",
            vector_ops=elements * (self.kv_cache_stored_precision != "bf16"),
            activation_bytes=elements * BF16,
            kv_write_bytes=rows * self.kv_cache_bytes_per_token,
        )

    def prefill_attention(self, batch, past, end, kind, query_tile):
        window = self.spec.window if kind == "sliding" else None
        pairs = causal_pairs(end, window) - causal_pairs(past, window)
        slots = 0
        staged_slots = 0
        for start in range(past, end, query_tile):
            stop = min(start + query_tile, end)
            first_key = max(0, start + 1 - window) if window is not None else 0
            slots += stop - first_key
            staged_slots += stop - max(past, first_key)
        return self.attention(batch * (end - past), batch * pairs, batch * slots, batch * staged_slots)

    def attention(self, rows, pairs, kv_slots, staged_kv_slots=0):
        spec = self.spec
        cached_slots = kv_slots - staged_kv_slots
        compute = self.kv_cache_compute_precision
        input_conversion = (
            (self.q * rows + self.kv * staged_kv_slots) * (compute != "bf16")
            + self.kv * cached_slots * (compute != self.kv_cache_stored_precision)
        )
        return Work(
            "gqa_attention",
            tensor_flops=4 * self.q * pairs,
            vector_ops=(5 * spec.q_heads * (pairs + rows * spec.attention_sinks)
                        + self.q * rows + input_conversion),
            weight_bytes=spec.q_heads * BF16 * spec.attention_sinks,
            activation_bytes=2 * self.q * BF16 * rows,
            kv_read_bytes=(cached_slots * self.kv_cache_bytes_per_token
                           + staged_kv_slots * self.kv * BF16),
        )

    def expected_active_experts(self, rows):
        if self.expert_routing == "max-distinct":
            return min(self.spec.experts, rows * self.spec.top_k)
        return -self.spec.experts * expm1(rows * log1p(-self.spec.top_k / self.spec.experts))

    def ffn(self, prefix, rows, width, component, matrices=1, bias=False):
        h = self.spec.hidden
        return [
            self.projection(f"{prefix}_gate_up_projection", rows, h, 2 * width, component, bias, matrices),
            Work(f"{prefix}_swiglu", vector_ops=self.spec.swiglu_ops * rows * width,
                 activation_bytes=3 * rows * width * BF16),
            self.projection(f"{prefix}_down_projection", rows, width, h, component, bias, matrices),
        ]

    def after_attention(self, rows, kind="full"):
        s = self.spec
        return [
            self.projection("o_projection", rows, self.q, s.hidden, "attention", s.output_bias),
            self.residual("attention_residual", rows),
        ] + self.ffn_block(rows, kind)

    def ffn_block(self, rows, kind, *, split_residual=False):
        s = self.spec
        operations = [
            self.norm("moe_rms_norm" if kind != "full_dense" else "ffn_rms_norm", rows),
        ]
        if kind == "full_dense":
            return operations + self.ffn("dense_ffn", rows, s.dense_width, "dense_ffn") + [
                self.residual("ffn_residual", rows)
            ]

        routed = s.top_k * rows
        operations.append(self.projection("moe_router_projection", rows, s.hidden, s.experts,
                                          "router", s.router_bias))
        operations.append(Work(
            "moe_topk_and_dispatch",
            vector_ops=rows * s.experts * s.top_k + 5 * routed,
            weight_bytes=s.experts * INT32 * s.router_correction_bias,
            activation_bytes=(rows * (s.experts + s.hidden) * BF16
                              + routed * (s.hidden * BF16 + BF16 + INT32)),
        ))
        operations.extend(self.ffn("moe", routed, s.expert_width, "routed_experts",
                                   self.expected_active_experts(rows), s.expert_bias))
        if s.shared_experts:
            operations.extend(self.ffn("shared_expert", rows * s.shared_experts, s.expert_width,
                                       "shared_experts", s.shared_experts))
        if split_residual:
            operations.append(Work("moe_combine", vector_ops=(2 * routed + rows * s.shared_experts) * s.hidden,
                                   activation_bytes=((routed + rows * (1 + s.shared_experts)) * s.hidden * BF16
                                                     + routed * (BF16 + INT32))))
            operations.append(self.residual("ffn_residual", rows))
        else:
            operations.append(Work("moe_combine_and_residual",
                                   vector_ops=(2 * routed + rows * (1 + s.shared_experts)) * s.hidden,
                                   activation_bytes=((routed + rows * (2 + s.shared_experts)) * s.hidden * BF16
                                                     + routed * (BF16 + INT32))))
        return operations

    def output_head(self, batch):
        vocab = self.spec.vocab
        return [
            self.norm("final_rms_norm", batch),
            self.projection("lm_head", batch, self.spec.hidden, vocab, "lm_head"),
            Work("greedy_token_selection", vector_ops=batch * (vocab - 1),
                 activation_bytes=batch * (vocab * BF16 + INT32)),
        ]


DEFAULT_MODEL = Model(GPT_OSS)
