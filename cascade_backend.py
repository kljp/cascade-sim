"""Analytical decode and pipeline scheduling on the CASCADE chiplet array."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from cascade_topology import (
    BRIDGES, CHIPLETS, CLUSTERS, DEFAULT_HOSTS, PACKAGE_RING, communication_round,
    coordinates, ring_round, route,
)
from model_profiles import BF16, INT32, PRECISION_BITS, Work

MODES = ("tp", "pp", "tp+cp", "tp+pp")
GB = 10**9
MS = 1000
KV_TILE = 128


@dataclass(frozen=True)
class Network:
    d2d_gbps: float = 128
    pcie_gbps: float = 128
    hop_ns: float = 0
    hosts: tuple[int, ...] = DEFAULT_HOSTS

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in (self.d2d_gbps, self.pcie_gbps)):
            raise ValueError("D2D and PCIe bandwidth must be finite and positive")
        if not math.isfinite(self.hop_ns) or self.hop_ns < 0:
            raise ValueError("D2D hop latency must be finite and nonnegative")
        if len(self.hosts) != 2 or len(set(self.hosts)) != 2 or any(h not in CHIPLETS for h in self.hosts):
            raise ValueError("Provide two distinct CASCADE host chiplets")

    @property
    def d2d_bw(self):
        return self.d2d_gbps * GB

    @property
    def startup(self):
        return self.hop_ns * 1e-9

    def point_to_point(self, source, target, size):
        # Store-and-forward across the physical links on the selected route.
        return len(route(source, target)) * (size / self.d2d_bw + self.startup)

    def ring(self, group, size, rounds):
        latency = communication_round(((edge, size) for edge in ring_round(group)),
                                      self.d2d_bw, self.startup)
        return rounds * latency

    def reduce(self, group, size):
        if len(group) == 4:
            # Figure 10's two exchanges along the two axes of the 2x2 stage.
            edges = ring_round(group)
            return sum(communication_round(
                ((edge, size) for a, b in edges[offset::2] for edge in ((a, b), (b, a))),
                self.d2d_bw, self.startup) for offset in (0, 1))
        return self.ring(group, size / len(group), 2 * (len(group) - 1))


def mode_layout(mode, model, batch):
    stages = {
        "tp": (PACKAGE_RING,),
        "pp": tuple((node,) for node in PACKAGE_RING),
        "tp+cp": (tuple(node for group in CLUSTERS for node in group),),
        "tp+pp": CLUSTERS,
    }[mode]
    if mode == "tp+cp":
        cp = len(CHIPLETS) // model.spec.kv_heads
    else:
        cp = 1
    if mode == "tp+pp":
        count = 4 if batch >= 4 else 1
    else:
        count = min(batch, len(stages))
    width, extra = divmod(batch, count)
    microbatches = tuple(width + (i < extra) for i in range(count))
    base_layers, tail = divmod(len(model.spec.layers), len(stages))
    cuts = [i * base_layers + min(i, tail) for i in range(len(stages) + 1)]
    layers = tuple(tuple(enumerate(model.spec.layers[a:b], a + 1)) for a, b in zip(cuts, cuts[1:]))
    return stages, cp, microbatches, layers


def split_width(width, tp, storage, rank=0):
    alignment = 32 if storage == "mxfp4" else 1
    units, extra = divmod(math.ceil(width / alignment), tp)
    return (units + (rank < extra)) * alignment


@dataclass(frozen=True)
class Operation:
    work: Work
    seconds: float
    tensor_s: float = 0
    vector_s: float = 0
    hbm_s: float = 0
    dq_s: float = 0
    d2d_s: float = 0
    launch_s: float = 0
    compute_calls: int = 0
    memory_calls: int = 0


def kernel(chip, work, dq_ops=0):
    cost = chip.cost(work)
    overhead = chip.launch_us * 1e-6
    compute_bound = cost.compute_s >= cost.hbm_s
    return Operation(work, cost.roofline_s + overhead, cost.tensor_s, cost.vector_s, cost.hbm_s,
                     dq_s=dq_ops / (chip.vector_tops * chip.vector_efficiency * 1e12),
                     launch_s=overhead, compute_calls=int(compute_bound), memory_calls=int(not compute_bound))


def transfer(name, seconds, chip, reduction_ops=0):
    reduction = reduction_ops / (chip.vector_tops * chip.vector_efficiency * 1e12)
    return Operation(Work(name, vector_ops=reduction_ops), seconds + reduction,
                     vector_s=reduction, d2d_s=seconds)


@dataclass(frozen=True)
class Attention:
    one: Work
    delta: Work
    tensor: float
    vector: float
    hbm: float
    tensor_delta: float
    vector_delta: float
    hbm_delta: float
    tile_ops: int
    tile_s: float
    launch_s: float

    def costs(self, slots):
        offset = slots - 1
        compute = (self.tensor + self.vector + (self.tensor_delta + self.vector_delta) * offset
                   + self.tile_s * (offset // KV_TILE))
        return compute, self.hbm + self.hbm_delta * offset

    def seconds(self, slots):
        return max(self.costs(slots)) + self.launch_s

    def aggregate(self, slots, chip):
        fixed = tuple(slots)
        offset = sum(fixed) - len(fixed)
        tiles = sum((n - 1) // KV_TILE for n in fixed)
        a, d, count = self.one, self.delta, len(fixed)
        work = Work("gqa_attention",
                    a.tensor_flops * count + d.tensor_flops * offset,
                    a.vector_ops * count + d.vector_ops * offset + self.tile_ops * tiles,
                    a.weight_bytes * count,
                    a.activation_bytes * count,
                    a.kv_read_bytes * count + d.kv_read_bytes * offset)
        cost = chip.cost(work)
        compute_calls = 0
        elapsed = self.launch_s * count
        for n in fixed:
            compute, memory = self.costs(n)
            elapsed += max(compute, memory)
            compute_calls += compute >= memory
        return Operation(work, elapsed, cost.tensor_s, cost.vector_s, cost.hbm_s,
                         launch_s=self.launch_s * count, compute_calls=compute_calls,
                         memory_calls=count - compute_calls)


class Shard:
    """Work for the slowest rank of a stage, plus rank-specific weights and KV placement."""

    def __init__(self, model, chip, net, group, cp, batch):
        self.model, self.chip, self.net, self.group, self.cp, self.batch = model, chip, net, group, cp, batch
        self.tp = len(group)
        self.q = model.q // self.tp
        self.kv_heads = model.spec.kv_heads // min(self.tp // cp, model.spec.kv_heads)
        self.kv = 2 * self.kv_heads * model.spec.head_dim
        self.kv_bytes = self.kv_heads * model.kv_cache_bytes_per_token // model.spec.kv_heads
        self.cp_group = group[:cp]

    def project(self, name, rows, inputs, outputs, component, bias=False, matrices=1):
        work = self.model.projection(name, rows, inputs, outputs, component, bias, matrices)
        storage = self.model.storage_for(component)
        compute = self.model.compute_precision
        dq = matrices * inputs * outputs * (PRECISION_BITS[storage] < PRECISION_BITS[compute])
        return kernel(self.chip, work, dq)

    def ffn(self, prefix, rows, width, component, matrices=1, bias=False):
        local = split_width(width, self.tp, self.model.storage_for(component))
        h = self.model.spec.hidden
        activation = Work(f"{prefix}_swiglu", vector_ops=self.model.spec.swiglu_ops * rows * local,
                          activation_bytes=3 * rows * local * BF16)
        return [
            self.project(f"{prefix}_gate_up_projection", rows, h, 2 * local, component, bias, matrices),
            kernel(self.chip, activation),
            self.project(f"{prefix}_down_projection", rows, local, h, component,
                         bias and self.tp == 1, matrices),
        ]

    def add_bias(self, name, rows, width, matrices=1):
        return kernel(self.chip, Work(name, vector_ops=rows * width,
                                     weight_bytes=matrices * width * BF16,
                                     activation_bytes=2 * rows * width * BF16))

    def all_reduce(self, name):
        n = self.batch * self.model.spec.hidden
        rounds = 2 if self.tp == 4 else (self.tp - 1) / self.tp
        group = self.group if self.tp != 16 else PACKAGE_RING
        return transfer(name, self.net.reduce(group, n * BF16), self.chip, n * rounds)

    def attention(self):
        m, s, chip = self.batch, self.model.spec, self.chip
        q, heads = self.q * self.cp, s.q_heads * self.cp // self.tp
        compute = self.model.kv_cache_compute_precision
        kv_conversion = self.kv * (self.model.kv_cache_stored_precision != compute)
        query_conversion = q * (compute != "bf16")
        delta = Work("gqa_attention", 4 * m * q, m * (5 * heads + kv_conversion),
                     kv_read_bytes=m * self.kv_bytes)
        one = replace(delta, vector_ops=delta.vector_ops + m * (q + query_conversion + 5 * heads * s.attention_sinks),
                      weight_bytes=heads * BF16 * s.attention_sinks, activation_bytes=2 * m * q * BF16)
        a, d = chip.cost(one), chip.cost(delta)
        tile_ops = 3 * m * q
        tile_cost = chip.cost(Work("tile_merge", vector_ops=tile_ops)).vector_s
        return Attention(one, delta, a.tensor_s, a.vector_s, a.hbm_s, d.tensor_s, d.vector_s, d.hbm_s,
                         tile_ops, tile_cost, chip.launch_us * 1e-6)

    def block(self, kind):
        m, s, chip = self.batch, self.model.spec, self.chip
        norm = kernel(chip, self.model.norm("attention_rms_norm", m))
        result = [norm, self.project("qkv_projection", m, s.hidden, self.q + self.kv,
                                     "attention", s.qkv_bias)]
        qk = self.q + self.kv // 2
        if s.qk_norm:
            result.append(kernel(chip, Work("qk_rms_norm", vector_ops=4*m*qk,
                                            weight_bytes=2*s.head_dim*BF16,
                                            activation_bytes=2*m*qk*BF16)))
        rotary = int(qk * s.rotary_fraction)
        result.append(kernel(chip, Work("rope", vector_ops=3*m*rotary,
                                        activation_bytes=2*m*rotary*BF16)))
        elements = m * self.kv
        # One context owner appends KV per group for this step. The critical rank has one append.
        result.append(kernel(chip, Work("kv_cache_write", activation_bytes=elements*BF16,
                                        kv_write_bytes=m*self.kv_bytes,
                                        vector_ops=elements*(self.model.kv_cache_stored_precision != "bf16"))))
        if self.cp > 1:
            payload = m * self.q * BF16
            states = m * (self.q * BF16 + 2 * (self.q // s.head_dim) * INT32)
            result.append(transfer("cp_query_all_gather",
                                   self.net.ring(self.cp_group, payload, self.cp-1), chip))
            result.append(transfer("cp_attention_reduce_scatter",
                                   self.net.ring(self.cp_group, states, self.cp-1), chip,
                                   4 * m * self.q * (self.cp-1)))
        result.append(self.project("o_projection", m, self.q, s.hidden, "attention", s.output_bias and self.tp == 1))
        if self.tp > 1:
            result.append(self.all_reduce("tp_attention_all_reduce"))
            if s.output_bias:
                result.append(self.add_bias("o_projection_bias", m, s.hidden))
        result.append(kernel(chip, self.model.residual("attention_residual", m)))
        dense = kind == "full_dense"
        result.append(kernel(chip, self.model.norm("ffn_rms_norm" if dense else "moe_rms_norm", m)))
        if dense:
            result.extend(self.ffn("dense_ffn", m, s.dense_width, "dense_ffn"))
            residual = self.model.residual("ffn_residual", m)
        else:
            after = {w.operation: w for w in self.model.after_attention(m)}
            result.append(self.project("moe_router_projection", m, s.hidden, s.experts,
                                       "router", s.router_bias))
            result.append(kernel(chip, after["moe_topk_and_dispatch"]))
            result.extend(self.ffn("moe", m*s.top_k, s.expert_width, "routed_experts",
                                   self.model.expected_active_experts(m), s.expert_bias))
            if s.expert_bias and self.tp > 1:
                result.append(self.add_bias("moe_down_projection_bias", m*s.top_k, s.hidden,
                                            self.model.expected_active_experts(m)))
            if s.shared_experts:
                result.extend(self.ffn("shared_expert", m*s.shared_experts, s.expert_width,
                                       "shared_experts", s.shared_experts))
            residual = after["moe_combine_and_residual"]
        if self.tp > 1:
            result.append(self.all_reduce("tp_ffn_all_reduce"))
        result.append(kernel(chip, residual))
        return tuple(result)

    def block_weights(self, kind, rank):
        m, s = self.model, self.model.spec
        common = (m.linear_bytes(s.hidden, self.q+self.kv, "attention", s.qkv_bias)
                  + m.linear_bytes(self.q, s.hidden, "attention", s.output_bias)
                  + BF16*(2*s.hidden + s.q_heads//self.tp*s.attention_sinks + 2*s.head_dim*s.qk_norm))
        if kind == "full_dense":
            width = split_width(s.dense_width, self.tp, m.storage_for("dense_ffn"), rank)
            return common + m.ffn_bytes(width, "dense_ffn")
        routed = split_width(s.expert_width, self.tp, m.storage_for("routed_experts"), rank)
        shared = split_width(s.expert_width, self.tp, m.storage_for("shared_experts"), rank)
        return (common + m.linear_bytes(s.hidden, s.experts, "router", s.router_bias)
                + s.experts*INT32*s.router_correction_bias
                + s.experts*m.ffn_bytes(routed, "routed_experts", s.expert_bias)
                + s.shared_experts*m.ffn_bytes(shared, "shared_experts"))

    def end_ops(self, first, last, ingress):
        m, s, chip, net = self.batch, self.model.spec, self.chip, self.net
        prefix = [kernel(chip, self.model.embedding(m))] if first else []
        suffix = []
        if ingress and self.tp > 1:
            size = m*s.hidden*BF16
            if self.tp == 4:
                latency = 2*(size/net.d2d_bw + net.startup)
            else:
                # Bidirectional dissemination on the package ring.
                latency = net.ring(PACKAGE_RING, size, len(PACKAGE_RING)//2)
            prefix.append(transfer("stage_input_broadcast", latency, chip))
        if last:
            suffix = [kernel(chip, self.model.norm("final_rms_norm", m)),
                      self.project("lm_head", m, s.hidden, s.vocab//self.tp, "lm_head")]
            if self.tp > 1:
                tree_depth = math.ceil(math.log2(self.tp))
                local_logits = m*(s.vocab//self.tp)*BF16
                # Use physical shortest paths to the sampling rank; serialize converging traffic.
                sampler = self.group[0]
                loads = Counter(edge for src in self.group[1:] for edge in route(src, sampler))
                hops = max((len(route(src, sampler)) for src in self.group), default=0)
                seconds = max(loads.values(), default=0)*local_logits/net.d2d_bw + max(tree_depth,hops)*net.startup
                suffix.append(transfer("lm_head_gather", seconds, chip))
            suffix.append(kernel(chip, self.model.output_head(m)[-1]))
        return tuple(prefix), tuple(suffix)


def rank_tokens(end, window, cp, rank):
    start = max(0, end-window) if window is not None else 0
    return (end + cp - 1 - rank)//cp - (start + cp - 1 - rank)//cp


def placement(model, chip, net, layout, batch, prompt, final_context):
    stages, cp, microbatches, layers = layout
    peak_by_chip, prompt_bytes = {}, {}
    for index, group in enumerate(stages):
        shard = Shard(model, chip, net, group, cp, max(microbatches))
        s = model.spec
        counts = Counter(kind for _, kind in layers[index])
        for rank, node in enumerate(group):
            weights = sum(n * shard.block_weights(kind, rank) for kind,n in counts.items())
            if index == 0 and rank == 0:
                weights += model.linear_bytes(s.hidden, s.vocab, "embedding")
            if index == len(stages)-1:
                weights += s.hidden*BF16 + model.linear_bytes(s.hidden, s.vocab//len(group), "lm_head")
            def kv(context):
                return batch * shard.kv_bytes * sum(
                    n * rank_tokens(context, s.window if kind == "sliding" else None, cp, rank % cp)
                    for kind,n in counts.items())
            prompt_bytes[node] = kv(prompt)
            peak_by_chip[node] = (weights + kv(final_context)
                                  + model.workspace_bytes(max(microbatches), max(microbatches))) / GB + chip.reserve_gb
    return peak_by_chip, prompt_bytes


def handoff(model, chip, net, prompt_targets, batch, prompt):
    source_bytes = model.cache_bytes(batch, prompt)
    loads = defaultdict(int)
    hops = 0
    for target, size in prompt_targets.items():
        path = min((route(host, target) for host in net.hosts), key=len)
        hops = max(hops, len(path))
        for edge in path:
            loads[edge] += size
    pcie_s = source_bytes / (net.pcie_gbps*GB)
    d2d_s = max(loads.values(), default=0)/net.d2d_bw + hops*net.startup
    write_s = max(prompt_targets.values(), default=0)/(chip.hbm_efficiency*chip.hbm_tbps*1e12)
    return {"latency_ms": max(pcie_s,d2d_s,write_s)*MS, "pcie_bytes": source_bytes,
            "pcie_ms": pcie_s*MS, "d2d_ms": d2d_s*MS, "hbm_write_ms": write_s*MS}


def boundaries(stages):
    if stages == CLUSTERS:
        return BRIDGES
    if len(stages) == 1:
        return ()
    return ring_round(PACKAGE_RING)


def pipeline_schedule(profiles, edges, first, end, cp, window):
    """Schedule whole-stage tasks of each autoregressive micro-batch in FIFO order."""
    if first >= end:
        return (0.0, None, None, [0.0] * len(profiles[0][0]))
    stages = len(profiles[0][0])
    busy = [0.0] * stages
    stage_free = [0.0] * stages
    link_free = [0.0] * max(0, stages-1)
    ready = [0.0] * len(profiles)
    first_done = None
    prior_done = done = 0.0
    for context in range(first, end):
        full_slots = (context+cp-1)//cp
        sliding_slots = (min(window,context)+cp-1)//cp if window else 1
        prior_done = done
        for i, ((fixed, full_count, slide_count, attn), (relay, feedback)) in enumerate(zip(profiles, edges)):
            a, b = attn.seconds(full_slots), attn.seconds(sliding_slots)
            arrival = ready[i]
            for stage in range(stages):
                duration = fixed[stage] + full_count[stage]*a + slide_count[stage]*b
                finish = max(arrival, stage_free[stage]) + duration
                stage_free[stage] = finish
                busy[stage] += duration
                if stage < stages-1:
                    arrival = max(finish, link_free[stage]) + relay[stage]
                    link_free[stage] = arrival
            ready[i] = finish + feedback
            done = finish  # FIFO last-stage order preserves micro-batch completion order.
        if first_done is None:
            first_done = done
    return done, first_done, done-prior_done, busy


def candidate(mode, model, workload, chip, net):
    stages, cp, mbs, layers = layout = mode_layout(mode, model, workload.batch_size)
    steps = workload.decode_steps
    peak, prompt_targets = placement(model, chip, net, layout, workload.batch_size,
                                     workload.input_seq_len, workload.input_seq_len+steps)
    links = boundaries(stages)
    profiles, relays, work = {}, {}, {}
    kinds = tuple(dict.fromkeys(model.spec.layers))
    for m in set(mbs):
        fixed, full, sliding, blocks = [], [], [], []
        for index, group in enumerate(stages):
            shard = Shard(model, chip, net, group, cp, m)
            local = {kind: shard.block(kind) for kind in kinds if any(k == kind for _, k in layers[index])}
            prefix, suffix = shard.end_ops(index==0, index==len(stages)-1, index > 0 or len(group) > 1)
            duration = math.fsum(op.seconds for op in (*prefix, *suffix))
            duration += math.fsum(op.seconds for _,k in layers[index] for op in local[k])
            fixed.append(duration)
            sliding.append(sum(k=="sliding" for _,k in layers[index]))
            full.append(len(layers[index])-sliding[-1])
            blocks.append((local, prefix, suffix, shard.attention()))
        # The topology for PP and TP+PP has one dedicated bridge per boundary.
        relays[m] = (tuple(net.point_to_point(a, b, m*model.spec.hidden*BF16) for a,b in links[:-1]),
                      net.point_to_point(*links[-1], m*INT32) if links else 0.0)
        profiles[m] = (fixed, full, sliding, blocks[0][-1])
        work[m] = blocks
    end, first, last, busy = pipeline_schedule([profiles[m] for m in mbs], [relays[m] for m in mbs],
                                               workload.input_seq_len+1, workload.final_seq_len,
                                               cp, model.spec.window)
    bottleneck_chip = max(peak, key=peak.get)
    peak_gb = peak[bottleneck_chip]
    status = "not_run" if not steps else ("oom" if peak_gb > chip.hbm_gb else "ok")
    stage_metrics = []
    for i, group in enumerate(stages):
        dq_s = sum(op.dq_s for m in mbs for _,k in layers[i] for op in work[m][i][0][k])
        d2d_s = sum(op.d2d_s for m in mbs for _,k in layers[i] for op in work[m][i][0][k])
        d2d_s += sum(op.d2d_s for m in mbs for ops in work[m][i][1:3] for op in ops)
        boundary_s = sum(relays[m][0][i] for m in mbs) * steps if i < len(stages)-1 else 0
        stage_metrics.append({"stage": i+1, "chiplets": [coordinates(node) for node in group],
                              "busy_ms": busy[i]*MS, "idle_ms": max(0,end-busy[i])*MS,
                              "weight_dequantization_simd_ms": dq_s*steps*MS,
                              "collective_service_ms": d2d_s*steps*MS,
                              "outgoing_pipeline_service_ms": boundary_s*MS,
                              "peak_chiplet_gb": max(peak[node] for node in group)})
    return {"parallelism": mode, "status": status, "decode_latency_ms": end*MS,
            "decode_tps": workload.batch_size*steps/end if end else None,
            "first_step_ms": first*MS if first is not None else None,
            "last_step_ms": last*MS if last is not None else None,
            "last_step_tps": workload.batch_size/last if last else None,
            "microbatch_sizes": list(mbs), "tp_degree": len(stages[0]), "cp_degree": cp,
            "pp_degree": len(stages), "peak_chiplet_gb": peak_gb, "peak_chiplet": coordinates(bottleneck_chip),
            "handoff": handoff(model,chip,net,prompt_targets,workload.batch_size,workload.input_seq_len)
            if steps else None, "stages": stage_metrics}, work, layout


def evaluate(model, workload, chip, net):
    cases = [candidate(mode, model, workload, chip, net) for mode in MODES]
    feasible = [case for case in cases if case[0]["status"] == "ok"]
    ran = [case for case in cases if case[0]["status"] != "not_run"]
    # Prefer TP+PP on an exact tie. Keep an explicitly hypothetical case if all modes are OOM.
    order = lambda case: (case[0]["decode_latency_ms"], case[0]["parallelism"] != "tp+pp")
    chosen = min(feasible or ran, key=order) if ran else None
    return [case[0] for case in cases], chosen


def operation_rows(model, chip, workload, chosen, status):
    if chosen is None:
        return []
    _, work, (_, cp, mbs, layers) = chosen
    steps = workload.decode_steps
    rows = []

    def row(layer, kind, operations_with_count):
        fields = ("tensor_flops", "vector_ops", "weight_bytes", "activation_bytes",
                  "kv_read_bytes", "kv_write_bytes", "hbm_bytes")
        name = operations_with_count[0][0].work.operation
        calls = sum(n for _, n in operations_with_count) * (steps if name == "gqa_attention" else 1)
        out = {"phase": "decode", "layer": layer, "layer_type": kind,
               "operation": name, "calls": calls}
        out.update({f: math.fsum(getattr(op.work,f)*n for op,n in operations_with_count)
                    for f in fields})
        for label, attr in (("tensor_ms","tensor_s"),("vector_ms","vector_s"),("hbm_ms","hbm_s"),
                            ("latency_ms","seconds"),("weight_dequantization_simd_ms","dq_s"),
                            ("d2d_ms","d2d_s"), ("launch_ms", "launch_s")):
            out[label] = MS * math.fsum(getattr(op,attr)*n for op,n in operations_with_count)
        out["compute_bound_calls"] = sum(op.compute_calls*n for op,n in operations_with_count)
        out["memory_bound_calls"] = sum(op.memory_calls*n for op,n in operations_with_count)
        out.update(overlap_saved_ms=0, run_status=status)
        return out

    def emit(layer, kind, grouped):
        for operations_with_count in grouped.values():
            rows.append(row(layer, kind, operations_with_count))

    # Aggregate one stage's critical-rank service work across its micro-batches.
    counts = Counter(mbs)
    ledgers = {}
    for stage, members in enumerate(layers):
        mode_kinds = tuple(dict.fromkeys(k for _,k in members))
        for label, kind in [(f"stage_{stage+1}_input","embedding"), *[(k,k) for k in mode_kinds],
                            (f"stage_{stage+1}_output","output")]:
            by_op = defaultdict(list)
            for m, count in counts.items():
                block, prefix, suffix, attention = work[m][stage]
                if label == kind:
                    ops = block[kind]
                    window = model.spec.window if kind == "sliding" else None
                    slots = ((min(context,window) if window else context) for context
                             in range(workload.input_seq_len+1, workload.final_seq_len))
                    a = attention.aggregate(((s+cp-1)//cp for s in slots),chip)
                    by_op[a.work.operation].append((a,count))
                else:
                    ops = prefix if kind=="embedding" else suffix
                for op in ops:
                    by_op[op.work.operation].append((op,steps*count))
            if label == kind:
                ledgers[stage,kind] = by_op
            elif by_op and kind == "embedding":
                emit("embedding" if stage == 0 else label, kind, by_op)
            elif by_op:
                ledgers[stage,label] = by_op
        for layer, kind in members:
            emit(layer,kind,ledgers[stage,kind])
        suffix = f"stage_{stage+1}_output"
        if (stage,suffix) in ledgers:
            emit("output_head", "output", ledgers[stage,suffix])
    return rows
