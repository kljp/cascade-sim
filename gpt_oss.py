"""Compatibility helpers for the default GPT-OSS-120B workload."""

from cascade_simulator.model_profiles import BF16, INT32, DEFAULT_MODEL, GPT_OSS, Work, causal_pairs

LAYERS = GPT_OSS.layers
MAX_CONTEXT = GPT_OSS.max_context
WINDOW = GPT_OSS.window
HIDDEN = GPT_OSS.hidden
INTERMEDIATE = GPT_OSS.expert_width
Q_HEADS = GPT_OSS.q_heads
KV_HEADS = GPT_OSS.kv_heads
HEAD_DIM = GPT_OSS.head_dim
EXPERTS = GPT_OSS.experts
TOP_K = GPT_OSS.top_k
VOCAB = GPT_OSS.vocab
Q = DEFAULT_MODEL.q
KV = DEFAULT_MODEL.kv
QKV = DEFAULT_MODEL.qkv

weight_bytes = DEFAULT_MODEL.weight_bytes
cache_bytes = DEFAULT_MODEL.cache_bytes
workspace_bytes = DEFAULT_MODEL.workspace_bytes
embedding = DEFAULT_MODEL.embedding
norm = DEFAULT_MODEL.norm
residual = DEFAULT_MODEL.residual
before_attention = DEFAULT_MODEL.before_attention
kv_cache_write = DEFAULT_MODEL.kv_cache_write
prefill_attention = DEFAULT_MODEL.prefill_attention
attention = DEFAULT_MODEL.attention
expected_active_experts = DEFAULT_MODEL.expected_active_experts
after_attention = DEFAULT_MODEL.after_attention
output_head = DEFAULT_MODEL.output_head


def dense_parameters(inputs, outputs, bias=True):
    return inputs * outputs + outputs * bias


def packed_expert_bytes(elements):
    if elements % 32:
        raise ValueError("Expert matrix must contain whole MXFP4 blocks")
    return elements // 32 * 17


def linear(name, rows, inputs, outputs, bias=True):
    return DEFAULT_MODEL.projection(name, rows, inputs, outputs, "attention", bias)


def expert_projection(name, routed_rows, active_experts, inputs, outputs):
    return DEFAULT_MODEL.projection(name, routed_rows, inputs, outputs, "routed_experts",
                                    bias=True, matrices=active_experts)
