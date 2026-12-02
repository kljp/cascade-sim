"""Work and storage model for the OpenAI GPT-OSS-120B checkpoint."""

from dataclasses import dataclass
from math import expm1, log1p

BF16 = 2
INT32 = 4
LAYERS = tuple("sliding" if layer % 2 == 0 else "full" for layer in range(36))
MAX_CONTEXT = 131_072
WINDOW = 128  # Includes the current token.
HIDDEN = 2880
INTERMEDIATE = 2880
Q_HEADS = 64
KV_HEADS = 8
HEAD_DIM = 64
EXPERTS = 128
TOP_K = 4
VOCAB = 201_088
Q = Q_HEADS * HEAD_DIM
KV = 2 * KV_HEADS * HEAD_DIM
QKV = Q + KV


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
        return (
            self.weight_bytes + self.activation_bytes
            + self.kv_read_bytes + self.kv_write_bytes
        )


def dense_parameters(inputs, outputs, bias=True):
    return inputs * outputs + (outputs if bias else 0)


def packed_expert_bytes(elements):
    """MXFP4 matrices have an 8-bit scale per 32 four-bit values."""
    if elements % 32:
        raise ValueError("Expert matrix must contain whole MXFP4 blocks")
    return elements // 32 * 17


def weight_bytes():
    attention = dense_parameters(HIDDEN, QKV) + dense_parameters(Q, HIDDEN) + Q_HEADS
    router = dense_parameters(HIDDEN, EXPERTS)
    norms = 2 * HIDDEN
    expert = packed_expert_bytes(3 * HIDDEN * INTERMEDIATE)
    expert += BF16 * (2 * INTERMEDIATE + HIDDEN)
    block = BF16 * (attention + router + norms) + EXPERTS * expert
    return len(LAYERS) * block + BF16 * (2 * VOCAB * HIDDEN + HIDDEN)


def cache_bytes(batch, context):
    """Persistent KV cache with eviction in sliding-window layers."""
    slots = sum(min(context, WINDOW) if layer == "sliding" else context for layer in LAYERS)
    return batch * slots * KV * BF16


def workspace_bytes(rows, batch):
    """Conservative peak of explicit tensors in a layer or the output head."""
    attention = BF16 * rows * (2 * HIDDEN + QKV + Q)
    routed = TOP_K * rows
    route_metadata = routed * (BF16 + INT32)
    # Gate/up input and output coexist, or the gated activation and raw output coexist.
    moe = BF16 * (rows * HIDDEN + routed * (max(HIDDEN, INTERMEDIATE) + 2 * INTERMEDIATE))
    logits = BF16 * batch * (HIDDEN + VOCAB)
    return max(attention, moe + route_metadata, logits)


def embedding(rows):
    return Work(
        "token_embedding",
        weight_bytes=rows * HIDDEN * BF16,
        activation_bytes=rows * (INT32 + HIDDEN * BF16),
    )


def norm(name, rows):
    return Work(name, vector_ops=4 * rows * HIDDEN, weight_bytes=HIDDEN * BF16,
                activation_bytes=2 * rows * HIDDEN * BF16)


def linear(name, rows, inputs, outputs, bias=True):
    return Work(name, tensor_flops=2 * rows * inputs * outputs,
                vector_ops=rows * outputs if bias else 0,
                weight_bytes=dense_parameters(inputs, outputs, bias) * BF16,
                activation_bytes=rows * (inputs + outputs) * BF16)


def residual(name, rows):
    return Work(name, vector_ops=rows * HIDDEN, activation_bytes=3 * rows * HIDDEN * BF16)


def before_attention(rows):
    rotary = Q + KV // 2
    return [
        norm("attention_rms_norm", rows),
        linear("qkv_projection", rows, HIDDEN, QKV),
        Work("rope", vector_ops=3 * rows * rotary, activation_bytes=2 * rows * rotary * BF16),
    ]


def kv_cache_write(rows):
    size = rows * KV * BF16
    return Work("kv_cache_write", activation_bytes=size, kv_write_bytes=size)


def causal_pairs(context, window=None):
    """Cumulative count of unmasked (query, key) pairs in one sequence."""
    ramp = context if window is None else min(context, window)
    return ramp * (ramp + 1) // 2 + (context - ramp) * ramp


def prefill_attention(batch, past, end, kind, query_tile):
    window = WINDOW if kind == "sliding" else None
    pairs = causal_pairs(end, window) - causal_pairs(past, window)
    # Across a tile, the union of visible KV positions is contiguous.
    # Each KV head's data is shared by its eight query heads.
    slots = 0
    for start in range(past, end, query_tile):
        stop = min(start + query_tile, end)
        first_key = max(0, start + 1 - window) if window is not None else 0
        slots += stop - first_key
    return attention(batch * (end - past), batch * pairs, batch * slots)


def attention(rows, pairs, kv_slots):
    return Work(
        "gqa_attention",
        tensor_flops=4 * Q_HEADS * HEAD_DIM * pairs,
        # Proxy for scale, reductions, exponentiation and normalization with a sink per head.
        vector_ops=5 * Q_HEADS * (pairs + rows) + Q * rows,
        weight_bytes=Q_HEADS * BF16,
        activation_bytes=2 * Q * BF16 * rows,
        kv_read_bytes=KV * BF16 * kv_slots,
    )


def expected_active_experts(rows):
    """Independent, uniform top-k selections across tokens."""
    return -EXPERTS * expm1(rows * log1p(-TOP_K / EXPERTS))


def expert_projection(name, routed_rows, active_experts, inputs, outputs):
    elements = inputs * outputs
    return Work(
        name,
        tensor_flops=2 * routed_rows * elements,
        # In-kernel BF16 upcast proxy, charged once per fetched weight.
        vector_ops=active_experts * elements + routed_rows * outputs,
        weight_bytes=active_experts * (packed_expert_bytes(elements) + outputs * BF16),
        activation_bytes=routed_rows * (inputs + outputs) * BF16,
    )


def after_attention(rows):
    routed = TOP_K * rows
    experts = expected_active_experts(rows)
    return [
        linear("o_projection", rows, Q, HIDDEN),
        residual("attention_residual", rows),
        norm("moe_rms_norm", rows),
        linear("moe_router_projection", rows, HIDDEN, EXPERTS),
        Work("moe_topk_and_dispatch", vector_ops=rows * EXPERTS * TOP_K + 5 * routed,
             activation_bytes=rows * (EXPERTS + HIDDEN) * BF16
             + routed * (HIDDEN * BF16 + BF16 + INT32)),
        expert_projection("moe_gate_up_projection", routed, experts, HIDDEN, 2 * INTERMEDIATE),
        Work("moe_swiglu", vector_ops=9 * routed * INTERMEDIATE,
             activation_bytes=3 * routed * INTERMEDIATE * BF16),
        expert_projection("moe_down_projection", routed, experts, INTERMEDIATE, HIDDEN),
        Work("moe_combine_and_residual", vector_ops=(2 * routed + rows) * HIDDEN,
             activation_bytes=(routed + 2 * rows) * HIDDEN * BF16 + routed * (BF16 + INT32)),
    ]


def output_head(batch):
    """Compute logits for the last position per request and select the next token."""
    return [
        norm("final_rms_norm", batch),
        linear("lm_head", batch, HIDDEN, VOCAB, bias=False),
        Work("greedy_token_selection", vector_ops=batch * (VOCAB - 1),
             activation_bytes=batch * (VOCAB * BF16 + INT32)),
    ]
