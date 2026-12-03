"""Analytical attention–FFN disaggregation across AMMA packages and Rubin GPUs."""

import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from cascade_simulator.cascade_attention import (AttentionOptions, AttentionWave, Service, merge_work, normalization_work,
                               sum_services, vector_times)
from cascade_simulator.backends.cascade_backend import Operation, kernel
from cascade_simulator.backends.cascade_topology import DEFAULT_TOPOLOGY, Topology
from cascade_simulator.model_profiles import BF16, INT32, Work
from cascade_simulator.backends.rubin_backend import UnsupportedPartitionError

ACCELERATOR = "amma+rubin"
CHIPLETS = 16
CORES_PER_CHIPLET = 12
SRAM_PER_CORE = 32 * 1024
KV_BLOCKS = {"GPT-OSS-120B": 32, "Qwen3-30B-A3B": 16, "GLM-4.5-Air": 8}
D2D_GBPS = 1500
D2D_HOP_NS = 15
D2D_OPTIONS = ("amma-d2d-gbps", "amma-d2d-hop-ns")
GB = 10**9
MS = 1000

# Connect every adjacent pair across the boundaries of the 2x2 sub-meshes.
BRIDGES = tuple((row * 4 + 1, row * 4 + 2) for row in range(4))
BRIDGES += tuple((4 + col, 8 + col) for col in range(4))
MESH = Topology(2, 2, DEFAULT_TOPOLOGY.clusters, BRIDGES, ())
ALL_CHIPLETS = tuple(MESH.chiplets)
LINKS = ("d2d", "pcie_p2p", "pcie_host", "nvlink")


@dataclass(frozen=True)
class D2DLink:
    gbps: float = D2D_GBPS
    hop_ns: float = D2D_HOP_NS

    def __post_init__(self):
        if not math.isfinite(self.gbps) or self.gbps <= 0:
            raise ValueError("AMMA D2D bandwidth must be finite and positive")
        if not math.isfinite(self.hop_ns) or self.hop_ns < 0:
            raise ValueError("AMMA D2D hop latency must be finite and nonnegative")


def device_counts(devices, accelerator):
    if accelerator == ACCELERATOR:
        if isinstance(devices, str):
            values = devices.split(",")
            devices = tuple(int(value) for value in values) if all(value.strip().isdecimal() for value in values) else ()
        if (isinstance(devices, (tuple, list)) and len(devices) == 2
                and all(type(value) is int and value > 0 for value in devices)):
            return tuple(devices)
        raise ValueError("AMMA+Rubin requires --devices AMMA,RUBIN with two positive integers")
    if isinstance(devices, str) and devices.strip().isdecimal():
        devices = int(devices)
    if type(devices) is not int or devices < 1:
        raise ValueError("Device count must be a positive integer")
    return devices


@lru_cache
def mesh_tree(group):
    """Build a shortest-path tree constrained to the collective's rectangular sub-mesh."""
    levels = []
    parents = {group[0]}
    frontier = (group[0],)
    while len(parents) < len(group):
        edges = []
        for parent in frontier:
            for child in MESH.neighbors[parent]:
                if child in group and child not in parents:
                    parents.add(child)
                    edges.append((parent, child))
        levels.append(tuple(edges))
        frontier = tuple(child for _, child in edges)
    return tuple(levels)


def mesh_collective(group, size, *, link=D2DLink(), sharded=False):
    """Price tree broadcast or reduction; sharded transfers carry subtree fragments."""
    levels = mesh_tree(group)
    subtree = Counter(dict.fromkeys(group, 1))
    seconds = 0.0
    total_bytes = 0
    for edges in reversed(levels):
        messages = [(edge, size * (subtree[edge[1]] if sharded else 1)) for edge in edges]
        seconds += MESH.communication_round(messages, link.gbps * GB, link.hop_ns * 1e-9)
        total_bytes += sum(payload for _, payload in messages)
        for parent, child in edges:
            subtree[parent] += subtree[child]
    return total_bytes, seconds


@dataclass(frozen=True)
class Mapping:
    amma_devices: int
    rubin_devices: int
    tp: int
    cp: int

    @classmethod
    def build(cls, model, devices):
        amma, rubin = devices
        heads = model.spec.kv_heads
        if heads % amma:
            raise UnsupportedPartitionError(
                f"{model.spec.name} cannot evenly partition {heads} KV heads across {amma} AMMA packages")
        tp = heads // amma
        if CHIPLETS % tp:
            raise UnsupportedPartitionError(f"AMMA cannot evenly assign {tp} KV heads to {CHIPLETS} chiplets")
        return cls(amma, rubin, tp, CHIPLETS // tp)

    @property
    def cp_group(self):
        rows = 1 if self.cp <= 2 else 2 if self.cp <= 8 else 4
        cols = self.cp // rows
        return tuple(row * 4 + col for row in range(rows) for col in range(cols))


@dataclass(frozen=True)
class Transfer:
    operation: str
    link: str
    size: float
    seconds: float
    dma_legs: int = 0


def pcie_transfer(name, link, size, network, messages, *, host_staged=False):
    legs = messages * (2 if host_staged else 1)
    seconds = legs * (size / (network.pcie_gbps * GB) + network.pcie_hop_ns * 1e-9)
    return Transfer(name, link, size * legs, seconds, legs)


def attention_waves(model, chip, batch, options):
    spec = model.spec
    queries = spec.q_heads // spec.kv_heads
    width = spec.head_dim
    waves = []
    for offset in range(0, batch, CORES_PER_CHIPLET):
        requests = min(CORES_PER_CHIPLET, batch - offset)
        waves.append(AttentionWave(
            requests, queries, width, model.kv_cache_bytes_per_token // spec.kv_heads,
            model.kv_cache_stored_precision, model.kv_cache_compute_precision, False, False, chip, options,
            sequence_shards=CORES_PER_CHIPLET // requests, cores=CORES_PER_CHIPLET, update_ops=11))
    return waves


def attention_result(waves, slots):
    service = sum_services([(wave.service(slots), 1) for wave in waves])
    seconds = math.fsum(wave.seconds(slots) for wave in waves)
    return service, seconds


def rubin_weights(model):
    spec = model.spec
    dense_layers = spec.layers.count("full_dense")
    moe_layers = len(spec.layers) - dense_layers
    routed = spec.experts * model.ffn_bytes(spec.expert_width, "routed_experts", spec.expert_bias)
    shared = spec.shared_experts * model.ffn_bytes(spec.expert_width, "shared_experts")
    router = model.linear_bytes(spec.hidden, spec.experts, "router", spec.router_bias)
    router += spec.experts * INT32 * spec.router_correction_bias
    return ((len(spec.layers) + 1) * spec.hidden * BF16
            + moe_layers * (routed + shared + router)
            + dense_layers * model.ffn_bytes(spec.dense_width, "dense_ffn")
            + model.linear_bytes(spec.hidden, spec.vocab, "embedding")
            + model.linear_bytes(spec.hidden, spec.vocab, "lm_head"))


def decode_memory(model, rubin_model, chip, rubin, mapping, workload, qkv_weights, output_weights):
    spec = model.spec
    kv_slots = sum(math.ceil((min(workload.final_cache_context, spec.window) if kind == "sliding"
                              else workload.final_cache_context) / mapping.cp) for kind in spec.layers)
    kv = workload.batch_size * kv_slots * (model.kv_cache_bytes_per_token // spec.kv_heads)
    fixed = spec.hidden * BF16 + 2 * spec.head_dim * BF16 * spec.qk_norm
    fixed += (spec.q_heads // spec.kv_heads) * BF16 * spec.attention_sinks
    amma_weights = len(spec.layers) * (fixed + qkv_weights + output_weights + spec.hidden * BF16 * spec.output_bias)
    # The ingress/root chiplet also holds full activation DMA buffers and FP32 CP states.
    amma_workspace = workload.batch_size * (
        BF16 * (4 * spec.hidden + model.qkv // spec.kv_heads)
        + INT32 * (spec.q_heads // spec.kv_heads) * (spec.head_dim + 2))
    r_weights = rubin_weights(rubin_model)
    rows = workload.batch_size
    r_spec = rubin_model.spec
    routed_rows = rows * r_spec.top_k
    ffn = BF16 * (rows * (4 + bool(r_spec.shared_experts)) * spec.hidden
                  + routed_rows * (max(spec.hidden, r_spec.expert_width) + 2 * r_spec.expert_width))
    ffn += routed_rows * (BF16 + INT32)
    dense = BF16 * rows * (2 * spec.hidden + max(spec.hidden, r_spec.dense_width) + 2 * r_spec.dense_width)
    logits = BF16 * rows * (spec.hidden + r_spec.vocab)
    r_workspace = max(ffn, dense, logits)
    amma_peak = (amma_weights + kv + amma_workspace) / GB + chip.reserve_gb
    rubin_peak = (r_weights + r_workspace) / GB + rubin.reserve_gb
    if not workload.decode_steps:
        amma_peak = rubin_peak = None
    shortfall = max(0, (amma_peak or 0) - chip.hbm_gb, (rubin_peak or 0) - rubin.hbm_gb)
    return {
        "decode_amma": {"capacity_gb": chip.hbm_gb, "peak_estimate_gb": amma_peak,
                        "resident_weights_gb": amma_weights / GB, "final_kv_cache_gb": kv / GB},
        "decode_rubin": {"capacity_gb": rubin.hbm_gb, "peak_estimate_gb": rubin_peak,
                         "resident_weights_gb": r_weights / GB, "final_kv_cache_gb": 0},
        "decode_system_capacity_gb": mapping.amma_devices * CHIPLETS * chip.hbm_gb
        + mapping.rubin_devices * rubin.hbm_gb,
        "oom_phases": ["decode"] if shortfall else [],
        "shortfall_gb": shortfall,
    }


def row(layer, kind, executor, work, seconds, calls, *, scale=1, tensor=0, vector=0, hbm=0, launch=0,
        compute_calls=0, memory_calls=0, transfer=None, attention=Service()):
    result = {"phase": "decode", "layer": layer, "layer_type": kind,
              "operation": work.operation, "executor": executor, "calls": calls}
    result.update({name: getattr(work, name) * scale for name in (
        "tensor_flops", "vector_ops", "weight_bytes", "activation_bytes", "kv_read_bytes", "kv_write_bytes", "hbm_bytes")})
    result.update(tensor_ms=tensor * MS, vector_ms=vector * MS, hbm_ms=hbm * MS,
                  launch_ms=launch * MS, compute_bound_calls=compute_calls, memory_bound_calls=memory_calls,
                  overlap_saved_ms=max(0, tensor + vector + hbm + launch - seconds) * MS,
                  latency_ms=seconds * MS, pcie_dma_legs=transfer.dma_legs * calls if transfer else 0)
    for link in LINKS:
        active = transfer and transfer.link == link
        result[f"{link}_ms"] = transfer.seconds * calls * MS if active else 0
        result[f"{link}_bytes"] = transfer.size * calls if active else 0
    result.update({f"attention_{field}_ms": value for field, value in attention.report(MS).items()})
    return result


def fixed_rows(layer, kind, actions, calls):
    for executor, action in actions:
        if isinstance(action, Transfer):
            yield row(layer, kind, executor, Work(action.operation), action.seconds * calls, calls, transfer=action)
        else:
            yield row(layer, kind, executor, action.work, action.seconds * calls, calls, scale=calls,
                      tensor=action.tensor_s * calls, vector=action.vector_s * calls,
                      hbm=action.hbm_s * calls, launch=action.launch_s * calls,
                      compute_calls=action.compute_calls * calls, memory_calls=action.memory_calls * calls)


def kv_handoff(model, chip, network, mapping, workload, *, d2d_link=D2DLink()):
    slots = sum(min(workload.cached_context, model.spec.window) if kind == "sliding" else workload.cached_context
                for kind in model.spec.layers)
    per_head = workload.batch_size * slots * (model.kv_cache_bytes_per_token // model.spec.kv_heads)
    largest = workload.batch_size * sum(
        math.ceil((min(workload.cached_context, model.spec.window) if kind == "sliding"
                   else workload.cached_context) / mapping.cp) for kind in model.spec.layers)
    largest *= model.kv_cache_bytes_per_token // model.spec.kv_heads
    total = per_head * model.spec.kv_heads
    host = pcie_transfer("prompt_kv_host", "pcie_host", total, network, 1, host_staged=True)
    p2p = pcie_transfer("prompt_kv_p2p", "pcie_p2p", per_head * mapping.tp, network, mapping.amma_devices - 1)
    # Weight each routed edge by the shard destined for each downstream chiplet.
    _, d2d_s = mesh_collective(ALL_CHIPLETS, largest, link=d2d_link, sharded=True)
    write_s = largest / (chip.hbm_tbps * chip.hbm_efficiency * 1e12)
    return {"latency_ms": MS * (host.seconds + p2p.seconds + max(d2d_s, write_s)),
            "pcie_bytes": host.size + p2p.size, "pcie_ms": MS * (host.seconds + p2p.seconds),
            "pcie_host_ms": host.seconds * MS, "pcie_p2p_ms": p2p.seconds * MS,
            "d2d_ms": d2d_s * MS, "hbm_write_ms": write_s * MS}


def simulate_decode(model, workload, chip, rubin, mapping, network, nvlink, *, d2d_link=D2DLink(), prefill=False):
    spec = model.spec
    batch, steps = workload.batch_size, workload.decode_steps
    cp = mapping.cp
    queries = spec.q_heads // spec.kv_heads
    q_width = queries * spec.head_dim
    qkv_width = q_width + 2 * spec.head_dim
    qkv = model.projection("qkv_projection", batch, spec.hidden, qkv_width // cp, "attention", spec.qkv_bias)
    output = model.projection("o_projection", batch, q_width // cp, spec.hidden, "attention")
    rubin_model = nvlink.shard_ffn(model) if nvlink else model
    memory = decode_memory(model, rubin_model, chip, rubin, mapping, workload, qkv.weight_bytes, output.weight_bytes)
    tile = KV_BLOCKS[spec.name]
    # Score-wise array throughput is set by the BF16 array clock, independently of KV matmul packing.
    options = AttentionOptions(tile_size=tile, softmax_tops=24.0)
    settings = {
        "chiplets_per_package": CHIPLETS, "cores_per_chiplet": CORES_PER_CHIPLET, "sram_bytes_per_core": SRAM_PER_CORE,
        "kv_block_tokens": tile, "softmax_array_tops_per_chiplet": options.softmax_tops,
        "softmax_update_ops_per_row": 2 * spec.head_dim + 12,
        "tensor_tflops": chip.tensor_tflops * CHIPLETS,
        "kv_cache_tensor_tflops": chip.kv_cache_tensor_tflops * CHIPLETS,
        "fp32_simd_gflops": chip.vector_tops * CHIPLETS * 1000,
        "hbm_tbps": chip.hbm_tbps * CHIPLETS, "hbm_gb": chip.hbm_gb * CHIPLETS,
        "decode_power_w": chip.decode_power_w,
        "package_topology": {
            "chiplet_grid": [4, 4],
            "physical_links": len(MESH.edges),
            "physical_edges": [(MESH.coordinates(a), MESH.coordinates(b)) for a, b in sorted(MESH.edges)],
            "master_chiplet": MESH.coordinates(ALL_CHIPLETS[0]),
            "first_cp_group": [MESH.coordinates(node) for node in mapping.cp_group],
        },
    }
    if not steps:
        return [], memory, settings, None, None, None

    waves = attention_waves(model, chip, batch, options)
    size = batch * spec.hidden * BF16
    cp_group = mapping.cp_group

    def d2d(name, group, payload, *, sharded=False):
        byte_count, seconds = mesh_collective(group, payload, link=d2d_link, sharded=sharded)
        return "amma", Transfer(name, "d2d", byte_count, seconds)

    def p2p(name):
        return "amma", pcie_transfer(name, "pcie_p2p", size, network, mapping.amma_devices - 1)

    def staged(name):
        return "host", pcie_transfer(name, "pcie_host", size, network, 1, host_staged=True)

    def nvlink_op(name, cost):
        byte_count, seconds = cost
        return "rubin", Transfer(name, "nvlink", byte_count, seconds)

    def amma(work):
        return "amma", kernel(chip, work)

    def gpu(work):
        return "rubin", kernel(rubin, work)

    prefix = [staged("rubin_to_amma_activation"), d2d("amma_d2d_input_broadcast", ALL_CHIPLETS, size),
              amma(model.norm("attention_rms_norm", batch)), amma(qkv)]
    if mapping.amma_devices > 1:
        prefix.insert(1, p2p("amma_pcie_input_broadcast"))
    if cp > 1:
        shard_bytes = batch * (qkv_width // cp) * BF16
        gathered, gather_s = mesh_collective(cp_group, shard_bytes, link=d2d_link, sharded=True)
        broadcast, broadcast_s = mesh_collective(cp_group, shard_bytes * cp, link=d2d_link)
        prefix.append(("amma", Transfer("amma_cp_qkv_all_gather", "d2d",
                                        gathered + broadcast, gather_s + broadcast_s)))
    qk = q_width + spec.head_dim
    if spec.qk_norm:
        prefix.append(amma(Work("qk_rms_norm", vector_ops=4 * batch * qk,
                                weight_bytes=2 * spec.head_dim * BF16, activation_bytes=2 * batch * qk * BF16)))
    prefix.append(amma(Work("rope", vector_ops=int(3 * batch * qk * spec.rotary_fraction),
                            activation_bytes=2 * batch * qk * BF16)))
    kv_bytes = model.kv_cache_bytes_per_token // spec.kv_heads
    kv_elements = 2 * batch * spec.head_dim
    prefix.append(amma(Work("kv_cache_write", vector_ops=kv_elements * (model.kv_cache_stored_precision != "bf16"),
                            activation_bytes=kv_elements * BF16, kv_write_bytes=batch * kv_bytes)))

    # Reduce full-precision partial softmax states to a CP root, then scatter the result shards.
    suffix = []
    state_rows = batch * queries
    if cp > 1:
        suffix.append(d2d("amma_cp_attention_state_reduce", cp_group, state_rows * (spec.head_dim + 2) * INT32))
        merge = merge_work(state_rows * (cp - 1), spec.head_dim)
        times = vector_times(merge, chip, options)
        suffix.append(("amma", Operation(Work("amma_cp_attention_state_merge", vector_ops=sum(merge)),
                                         sum(times), vector_s=sum(times), compute_calls=1)))
        shard_bytes = (batch * (q_width // cp) + 2 * state_rows) * INT32
        suffix.append(d2d("amma_cp_attention_state_scatter", cp_group, shard_bytes,
                          sharded=True))
    norm = normalization_work(state_rows, spec.head_dim // cp, spec.attention_sinks)
    norm_time = sum(vector_times(norm, chip, options))
    result_bytes = batch * (q_width // cp) * BF16
    accumulator_bytes = batch * (q_width // cp) * INT32
    norm_work = Work("amma_attention_normalize", vector_ops=sum(norm),
                     weight_bytes=state_rows * spec.attention_sinks * BF16,
                     activation_bytes=result_bytes + accumulator_bytes)
    norm_hbm = chip.cost(norm_work).hbm_s
    suffix.append(("amma", Operation(norm_work, norm_time + norm_hbm, vector_s=norm_time,
                                     hbm_s=norm_hbm, compute_calls=int(norm_time >= norm_hbm),
                                     memory_calls=int(norm_time < norm_hbm))))
    suffix += [amma(output), d2d("amma_d2d_output_reduce", ALL_CHIPLETS, size),
               amma(Work("amma_d2d_output_sum", vector_ops=batch * spec.hidden * len(mesh_tree(ALL_CHIPLETS))))]
    if mapping.amma_devices > 1:
        suffix.append(p2p("amma_pcie_output_reduce"))
        suffix.append(amma(Work("amma_pcie_output_sum", vector_ops=batch * spec.hidden * (mapping.amma_devices - 1))))
    if spec.output_bias:
        suffix.append(amma(Work("o_projection_bias", vector_ops=batch * spec.hidden, weight_bytes=spec.hidden * BF16)))
    suffix.append(staged("amma_to_rubin_activation"))
    if nvlink:
        suffix.append(nvlink_op("rubin_attention_broadcast", nvlink.broadcast(size)))
    suffix.append(gpu(model.residual("attention_residual", batch)))

    embedding = [gpu(rubin_model.embedding(batch))]
    output_head = [gpu(work) for work in rubin_model.output_head(batch)]
    if nvlink:
        embedding.append(nvlink_op("nvlink_embedding_all_reduce", nvlink.all_reduce(batch, spec.hidden)))
        output_head.append(nvlink_op("nvlink_token_all_gather", nvlink.gather_token_candidates(batch)))
    rows = list(fixed_rows("embedding", "embedding", embedding, steps))
    first_attention_s = last_attention_s = 0.0
    summaries, layer_rows = {}, {}
    for kind in dict.fromkeys(spec.layers):
        window = spec.window if kind == "sliding" else None

        def slots(context):
            return math.ceil((min(window, context) if window else context) / cp)

        counts = Counter(map(slots, workload.decode_contexts))
        samples = {n: attention_result(waves, n) for n in counts}
        service = sum_services([(samples[n][0], count) for n, count in counts.items()])
        elapsed = math.fsum(samples[n][1] * count for n, count in counts.items())
        compute_calls = sum(count for n, count in counts.items() if samples[n][0].bottleneck != "hbm")
        tokens = batch * sum(n * count for n, count in counts.items())
        work = Work("gqa_attention", tensor_flops=4 * tokens * q_width, vector_ops=service.vector_ops,
                    activation_bytes=batch * q_width * BF16 * steps, kv_read_bytes=tokens * kv_bytes)
        launch = steps * chip.launch_us * 1e-6
        attention = row(None, kind, "amma", work, elapsed + launch, steps, tensor=service.tensor,
                        vector=service.vector, hbm=service.hbm, launch=launch, compute_calls=compute_calls,
                        memory_calls=steps - compute_calls, attention=service)
        layer_count = spec.layers.count(kind)
        first_attention_s += samples[slots(workload.decode_contexts[0])][1] * layer_count
        last_service, last_seconds = samples[slots(workload.decode_contexts[-1])]
        last_attention_s += last_seconds * layer_count
        summaries[kind] = {
            "latency_us": (last_seconds + chip.launch_us * 1e-6) * 1e6,
            "hbm_bound_us": last_service.kv_read * 1e6,
            "bottleneck": last_service.bottleneck,
            **{f"{field}_us": value for field, value in last_service.report(1e6).items()},
        }
        tail = [gpu(work) for work in rubin_model.ffn_block(batch, kind, split_residual=nvlink is not None)]
        if nvlink:
            # All-Reduce of FFN output leaves the activation ready on the Rubin root for the next layer.
            tail.insert(len(tail) - 1, nvlink_op("nvlink_ffn_all_reduce", nvlink.all_reduce(batch, spec.hidden)))
        layer_rows[kind] = [
            *fixed_rows(None, kind, prefix, steps), attention, *fixed_rows(None, kind, suffix + tail, steps)]
    for layer, kind in enumerate(spec.layers, 1):
        rows.extend({**item, "layer": layer} for item in layer_rows[kind])
    rows.extend(fixed_rows("output_head", "output", output_head, steps))
    fixed_ms = math.fsum(item["latency_ms"] if item["operation"] != "gqa_attention" else item["launch_ms"]
                         for item in rows) / steps
    settings["last_step_attention"] = summaries
    handoff = kv_handoff(model, chip, network, mapping, workload, d2d_link=d2d_link) if prefill else None
    return rows, memory, settings, fixed_ms + first_attention_s * MS, fixed_ms + last_attention_s * MS, handoff
