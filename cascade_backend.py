"""Analytical decode and pipeline scheduling on the CASCADE chiplet array."""

import math
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

from cascade_attention import (ATTENTION_SERVICE_FIELDS, Attention, AttentionOptions, Service,
                               PES_PER_CHIPLET, merge_work, normalization_work, vector_times)
from cascade_gemm import GemmTile, gemm_seconds, gemm_work, routed_row_counts
from cascade_topology import DEFAULT_TOPOLOGY, Topology, ring_edges
from model_profiles import BF16, INT32, Work

MODES = ("tp", "pp", "tp+cp", "tp+pp")
GB = 10**9
MS = 1000
DEFAULT_D2D_HOP_NS = 15
DEFAULT_PCIE_HOP_NS = 1500
ATTENTION_METRICS = {f"last_full_attention_{key}_us": None for key in ATTENTION_SERVICE_FIELDS}
ATTENTION_METRICS.update(last_full_attention_latency_us=None, last_full_attention_bottleneck=None,
                         last_full_attention_kv_read_bytes=None, attention_peak_sram_bytes_per_pe=None)
BOUNDARY_METRICS = dict(pp_boundary_service_ms=None, pp_boundary_exposed_ms=None,
                        decode_latency_without_pp_boundaries_ms=None)


@dataclass(frozen=True)
class Network:
    d2d_gbps: float = 128
    pcie_gbps: float = 128
    hop_ns: float = DEFAULT_D2D_HOP_NS
    hosts: tuple[int, ...] | None = None
    topology: Topology = DEFAULT_TOPOLOGY
    devices: int = 1
    pcie_hop_ns: float = DEFAULT_PCIE_HOP_NS

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in (self.d2d_gbps, self.pcie_gbps)):
            raise ValueError("D2D and PCIe bandwidth must be finite and positive")
        if any(not math.isfinite(v) or v < 0 for v in (self.hop_ns, self.pcie_hop_ns)):
            raise ValueError("D2D and PCIe hop latency must be finite and nonnegative")
        if type(self.devices) is not int or self.devices < 1:
            raise ValueError("Device count must be a positive integer")
        object.__setattr__(self, "hosts", self.topology.default_hosts if self.hosts is None else tuple(self.hosts))
        if (len(self.hosts) != 2 or len(set(self.hosts)) != 2
                or any(h not in self.topology.chiplets for h in self.hosts)):
            raise ValueError("Provide two distinct CASCADE host chiplets")

    @property
    def d2d_bw(self):
        return self.d2d_gbps * GB

    @property
    def startup(self):
        return self.hop_ns * 1e-9

    def report(self):
        hosts = [self.topology.coordinates(node) for node in self.hosts]
        return {"d2d_gbps": self.d2d_gbps, "pcie_gbps": self.pcie_gbps, "hop_ns": self.hop_ns,
                "pcie_hop_ns": self.pcie_hop_ns, "devices": self.devices, "hosts": hosts,
                "pcie_pipeline_links": [{"from_device": d, "from_chiplet": hosts[1],
                                         "to_device": d+1, "to_chiplet": hosts[0]}
                                        for d in range(1, self.devices)], **self.topology.report()}

    def device(self, node):
        return node // len(self.topology.chiplets)

    def coordinates(self, node):
        return self.topology.coordinates(node % len(self.topology.chiplets))

    def route(self, source, target):
        ranks = len(self.topology.chiplets)
        src_device, local_source = divmod(source, ranks)
        dst_device, local_target = divmod(target, ranks)
        if src_device == dst_device:
            offset = src_device * ranks
            return tuple((a + offset, b + offset) for a, b in self.topology.route(local_source, local_target))

        paths = []
        direction = 1 if dst_device > src_device else -1
        send, receive = reversed(self.hosts) if direction == 1 else self.hosts
        for device in range(src_device, dst_device, direction):
            source_port = device * ranks + send
            target_port = (device + direction) * ranks + receive
            paths.extend(self.route(source, source_port))
            paths.append((source_port, target_port))
            source = target_port
        paths.extend(self.route(source, target))
        return tuple(paths)

    def is_pcie(self, edge):
        return self.device(edge[0]) != self.device(edge[1])

    def transfer_path(self, path, size):
        return tuple((link, size / (self.pcie_gbps * GB) + self.pcie_hop_ns * 1e-9
                      if self.is_pcie(link) else size / self.d2d_bw + self.startup) for link in path)

    def ring(self, group, size, rounds):
        latency = self.topology.communication_round(((edge, size) for edge in self.topology.ring_round(group)),
                                                    self.d2d_bw, self.startup)
        return rounds * latency

    @lru_cache(maxsize=64)
    def cp_exchange(self, group, cp, size):
        paths = [self.route(a, b) for start in range(0, len(group), cp)
                 for a, b in ring_edges(group[start:start + cp])]
        load = Counter(edge for path in paths for edge in path)
        # One logical ring round, including shared traffic from every CP group.
        return (cp - 1) * (max(load.values()) * size / self.d2d_bw
                           + max(map(len, paths)) * self.startup)

    @lru_cache(maxsize=64)
    def tree_levels(self, root):
        levels = defaultdict(list)
        for path in self.topology.paths_from(root % len(self.topology.chiplets)).values():
            if path:
                levels[len(path)].append(path[-1])
        return tuple(levels[depth] for depth in sorted(levels))

    def reduce(self, group, size):
        if len(group) == 4:
            ranks = len(self.topology.chiplets)
            edges = self.topology.ring_round(tuple(node % ranks for node in group))
            duration = sum(self.topology.communication_round(
                ((edge, size) for a, b in edges[offset::2] for edge in ((a, b), (b, a))),
                self.d2d_bw, self.startup) for offset in (0, 1))
            return duration, 2
        if self.topology.package_ring:
            ranks = len(group)
            return self.ring(self.topology.package_ring, size / ranks, 2 * (ranks - 1)), (ranks - 1) / ranks
        levels = self.tree_levels(group[0])
        adds = sum(max(Counter(a for a, _ in children).values()) for children in levels)
        return 2 * len(levels) * (size / self.d2d_bw + self.startup), adds


def package_stages(mode, model, topology):
    clusters = topology.clusters
    clustered_ranks = tuple(node for group in clusters for node in group)
    package_ranks = topology.package_ring or clustered_ranks
    stages = {
        "tp": (package_ranks,),
        "pp": tuple((node,) for node in package_ranks),
        "tp+cp": (clustered_ranks,),
        "tp+pp": clusters,
    }[mode]
    tp, kv_heads = len(stages[0]), model.spec.kv_heads
    if mode == "tp+cp":
        cp = tp // kv_heads
        if cp < 2 or tp % kv_heads:
            raise ValueError(f"TP+CP needs at least two ranks per KV head and an exact partition of {kv_heads} KV heads")
    else:
        cp = 1
    if model.spec.q_heads % tp or model.spec.vocab % tp:
        raise ValueError(f"TP{tp} cannot evenly partition the query heads and vocabulary")
    if kv_heads % tp and tp % kv_heads:
        raise ValueError(f"TP{tp} cannot evenly shard or replicate {kv_heads} KV heads")
    if mode == "tp+pp" and len(stages) == 1:
        raise ValueError("TP+PP needs at least two 2x2 groups")
    return stages, cp


def split_contiguous(items, count):
    if len(items) < count:
        raise ValueError("The pipeline has more stages than Transformer layers")
    width, extra = divmod(len(items), count)
    cuts = [i * width + min(i, extra) for i in range(count + 1)]
    return tuple(items[a:b] for a, b in zip(cuts, cuts[1:]))


def split_batch(batch, count):
    width, extra = divmod(batch, count)
    return tuple(width + (i < extra) for i in range(count))


def multi_microbatches(batch, topology, devices):
    stages = devices * len(topology.clusters)
    return split_batch(batch, stages if batch >= stages else 1)


def multi_layout(modes, model, batch, topology):
    stages, degrees, layers = [], [], []
    ranks = len(topology.chiplets)
    packages = split_contiguous(tuple(enumerate(model.spec.layers, 1)), len(modes))
    for device, (mode, package_layers) in enumerate(zip(modes, packages)):
        groups, cp = package_stages(mode, model, topology)
        layers.extend(split_contiguous(package_layers, len(groups)))
        stages.extend(tuple(device * ranks + node for node in group) for group in groups)
        degrees.extend([cp] * len(groups))
    return (tuple(stages), degrees[0] if len(set(degrees)) == 1 else tuple(degrees),
            multi_microbatches(batch, topology, len(modes)), tuple(layers))


def mode_layout(mode, model, batch, topology=DEFAULT_TOPOLOGY, devices=1):
    if devices > 1:
        return multi_layout((mode,) * devices, model, batch, topology)
    stages, cp = package_stages(mode, model, topology)
    if mode == "tp+pp":
        count = len(stages) if batch >= len(stages) else 1
    else:
        count = min(batch, len(stages))
    layers = split_contiguous(tuple(enumerate(model.spec.layers, 1)), len(stages))
    return stages, cp, split_batch(batch, count), layers


def stage_context_degrees(cp, count):
    return (cp,) * count if isinstance(cp, int) else cp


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
    attention_service: Service = Service()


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


class Shard:
    """Work for the slowest rank of a stage, plus rank-specific weights and KV placement."""

    def __init__(self, model, chip, net, group, cp, batch, attention_options=AttentionOptions(), gemm_tile=GemmTile()):
        self.model, self.chip, self.net, self.group, self.cp, self.batch = model, chip, net, group, cp, batch
        self.tp = len(group)
        self.q = model.q // self.tp
        self.kv_heads = model.spec.kv_heads // min(self.tp // cp, model.spec.kv_heads)
        self.kv = 2 * self.kv_heads * model.spec.head_dim
        self.kv_bytes = self.kv_heads * model.kv_cache_bytes_per_token // model.spec.kv_heads
        self.attention_options = attention_options
        self.gemm_tile = gemm_tile

    def project(self, name, rows, inputs, outputs, component, bias=False, matrices=1, expert_rows=None):
        work = self.model.projection(name, rows, inputs, outputs, component, bias, matrices)
        work, dq = gemm_work(self.model, self.gemm_tile, work, rows, inputs, outputs,
                             component, matrices, expert_rows)
        storage = self.model.storage_for(component)
        op = kernel(self.chip, work, dq)
        duration = gemm_seconds(self.chip, self.gemm_tile, self.chip.cost(work), work,
                                rows, inputs, outputs, storage, expert_rows)
        return replace(op, seconds=duration + op.launch_s)

    def ffn(self, prefix, rows, width, component, matrices=1, bias=False):
        local = split_width(width, self.tp, self.model.storage_for(component))
        h = self.model.spec.hidden
        activation = Work(f"{prefix}_swiglu", vector_ops=self.model.spec.swiglu_ops * rows * local,
                          activation_bytes=3 * rows * local * BF16)
        spec = self.model.spec
        expert_rows = (routed_row_counts(self.batch, spec.experts, spec.top_k, self.model.expert_routing)
                       if component == "routed_experts" else None)
        return [
            self.project(f"{prefix}_gate_up_projection", rows, h, 2 * local, component, bias, matrices, expert_rows),
            kernel(self.chip, activation),
            self.project(f"{prefix}_down_projection", rows, local, h, component,
                         bias and self.tp == 1, matrices, expert_rows),
        ]

    def add_bias(self, name, rows, width, matrices=1):
        return kernel(self.chip, Work(name, vector_ops=rows * width,
                                     weight_bytes=matrices * width * BF16,
                                     activation_bytes=2 * rows * width * BF16))

    def all_reduce(self, name):
        n = self.batch * self.model.spec.hidden
        seconds, adds = self.net.reduce(self.group, n * BF16)
        return transfer(name, seconds, self.chip, n * adds)

    def attention(self):
        heads = self.model.spec.q_heads * self.cp // self.tp
        return Attention(self.model, self.chip, self.attention_options, self.batch, heads,
                         self.kv_heads, self.kv_bytes // self.kv_heads, self.cp)

    def cp_finalize(self):
        spec = self.model.spec
        rows = self.batch * self.q // spec.head_dim
        payload = rows * (spec.head_dim + 2) * INT32
        merges = rows * (self.cp - 1)
        merge = merge_work(merges, spec.head_dim)
        times = vector_times(merge, self.chip, self.attention_options)
        d2d_s = self.net.cp_exchange(self.group, self.cp, payload)
        reduce = Operation(Work("cp_attention_reduce_scatter", vector_ops=sum(merge)), d2d_s + sum(times),
                           vector_s=sum(times), d2d_s=d2d_s,
                           attention_service=Service(arithmetic=times[0], reduction=times[1], special=times[2]))
        norm = normalization_work(rows, spec.head_dim, spec.attention_sinks)
        times = vector_times(norm, self.chip, self.attention_options)
        work = Work("cp_attention_normalize", vector_ops=sum(norm), weight_bytes=rows * BF16 * spec.attention_sinks,
                    activation_bytes=rows * spec.head_dim * BF16)
        hbm = self.chip.cost(work).hbm_s
        finalize = Operation(work, sum(times) + hbm, vector_s=sum(times), hbm_s=hbm,
                             attention_service=Service(normalize=sum(times), arithmetic=times[0],
                                                       reduction=times[1], special=times[2], conversion=times[3]))
        return reduce, finalize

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
            result.append(transfer("cp_query_all_gather",
                                   self.net.cp_exchange(self.group, self.cp, payload), chip))
            result.extend(self.cp_finalize())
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
                depth = 2
            elif net.topology.package_ring:
                depth = len(net.topology.package_ring) // 2
            else:
                depth = len(net.tree_levels(self.group[0]))
            latency = depth * (size / net.d2d_bw + net.startup)
            prefix.append(transfer("stage_input_broadcast", latency, chip))
        if last:
            suffix = [kernel(chip, self.model.norm("final_rms_norm", m)),
                      self.project("lm_head", m, s.hidden, s.vocab//self.tp, "lm_head")]
            if self.tp > 1:
                tree_depth = math.ceil(math.log2(self.tp))
                local_logits = m*(s.vocab//self.tp)*BF16
                # Use physical shortest paths to the sampling rank; serialize converging traffic.
                sampler = self.group[0]
                paths = [net.route(src, sampler) for src in self.group[1:]]
                loads = Counter(edge for path in paths for edge in path)
                hops = max(map(len, paths))
                seconds = max(loads.values(), default=0)*local_logits/net.d2d_bw + max(tree_depth,hops)*net.startup
                suffix.append(transfer("lm_head_gather", seconds, chip))
            suffix.append(kernel(chip, self.model.output_head(m)[-1]))
        return tuple(prefix), tuple(suffix)


def rank_tokens(end, window, cp, rank):
    start = max(0, end-window) if window is not None else 0
    return (end + cp - 1 - rank)//cp - (start + cp - 1 - rank)//cp


def placement(model, chip, net, layout, batch, prompt, final_context, *, embedding=True, output_head=True):
    stages, cp, microbatches, layers = layout
    peak_by_chip, prompt_bytes = {}, {}
    for index, (group, degree) in enumerate(zip(stages, stage_context_degrees(cp, len(stages)))):
        shard = Shard(model, chip, net, group, degree, max(microbatches))
        s = model.spec
        counts = Counter(kind for _, kind in layers[index])
        for rank, node in enumerate(group):
            weights = sum(n * shard.block_weights(kind, rank) for kind,n in counts.items())
            if embedding and index == 0 and rank == 0:
                weights += model.linear_bytes(s.hidden, s.vocab, "embedding")
            if output_head and index == len(stages)-1:
                weights += s.hidden*BF16 + model.linear_bytes(s.hidden, s.vocab//len(group), "lm_head")
            def kv(context):
                return batch * shard.kv_bytes * sum(
                    n * rank_tokens(context, s.window if kind == "sliding" else None, degree, rank % degree)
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
        offset = net.device(target) * len(net.topology.chiplets)
        path = min((net.route(offset + host, target) for host in net.hosts), key=len)
        hops = max(hops, len(path))
        for edge in path:
            loads[edge] += size
    pcie_s = source_bytes / (net.pcie_gbps*GB) + net.pcie_hop_ns * 1e-9
    d2d_s = max(loads.values(), default=0)/net.d2d_bw + hops*net.startup
    write_s = max(prompt_targets.values(), default=0)/(chip.hbm_efficiency*chip.hbm_tbps*1e12)
    return {"latency_ms": max(pcie_s,d2d_s,write_s)*MS, "pcie_bytes": source_bytes,
            "pcie_ms": pcie_s*MS, "d2d_ms": d2d_s*MS, "hbm_write_ms": write_s*MS}


def pipeline_paths(stages, net):
    if len(stages) == 1:
        return (), ()
    pairs = zip(stages, stages[1:] + stages[:1])
    paths = [min((net.route(a, b) for a in source for b in target), key=len)
             for source, target in pairs]
    return tuple(paths[:-1]), paths[-1]


def boundary_sends(path, receivers, net):
    """Relay to the receiving chiplet, then fan out on that TP group's physical links."""
    root = path[-1][1]
    sends = [(-1, path)]
    parents = {root: 0}
    queue = [root]
    remaining = set(receivers) - {root}
    nodes = len(net.topology.chiplets)
    offset = net.device(root) * nodes
    for source in queue:
        for local in net.topology.neighbors[source % nodes]:
            target = offset + local
            if target not in remaining:
                continue
            parents[target] = len(sends)
            sends.append((parents[source], ((source, target),)))
            queue.append(target)
            remaining.remove(target)
    if remaining:
        raise ValueError("Pipeline stage broadcast requires a connected TP group")
    return tuple(sends)


@dataclass(frozen=True)
class BoundaryTransfer:
    sends: tuple

    def schedule(self, ready, link_free, shared):
        if len(self.sends) == 1:
            return schedule_transfer(ready, self.sends[0][1], link_free, shared)
        completions = []
        for parent, hops in self.sends:
            start = ready if parent == -1 else completions[parent]
            completions.append(schedule_transfer(start, hops, link_free, shared))
        return max(completions, default=ready)

    def resources(self):
        return (link for _, hops in self.sends for link, _ in hops)

    def service(self):
        shared = {link: [] for link, count in Counter(self.resources()).items() if count > 1}
        return self.schedule(0.0, {}, shared)


def boundary_transfer(sends, size, chip, net):
    # Self edges represent the explicitly scheduled endpoint DMA resource.
    endpoint_s = size * PES_PER_CHIPLET / (chip.hbm_tbps * chip.hbm_efficiency * 1e12)
    return BoundaryTransfer(tuple((parent, (((path[0][0], path[0][0]), endpoint_s),
                                           *net.transfer_path(path, size),
                                           ((path[-1][1], path[-1][1]), endpoint_s)))
                                  for parent, path in sends))


def schedule_transfer(start, hops, link_free, shared):
    for link, hop_s in hops:
        if link not in shared:
            start = max(start, link_free.get(link, 0.0)) + hop_s
            link_free[link] = start
            continue
        # A later stage can already have reserved a future slot. An earlier transfer
        # can use the idle time before that slot on the same directed link.
        slots = shared[link]
        index = bisect_right(slots, (start, math.inf))
        if index:
            start = max(start, slots[index - 1][1])
        while index < len(slots) and start + hop_s > slots[index][0]:
            start = slots[index][1]
            index += 1
        slots.insert(index, (start, start + hop_s))
        start += hop_s
    return start


def pipeline_schedule(profiles, transfers, first, end, cp, window, *, include_boundaries=True,
                      boundary_wait=None):
    """Schedule whole-stage tasks of each autoregressive micro-batch in FIFO order."""
    if first >= end:
        return (0.0, None, None, [0.0] * len(profiles[0][0]))
    stages = len(profiles[0][0])
    cp_degrees = stage_context_degrees(cp, stages)
    stage_profiles = []
    attention_indices = {}
    for fixed, full, sliding, attention in profiles:
        models = attention if isinstance(attention, tuple) else (attention,) * stages
        indices = [attention_indices.setdefault((degree, model), len(attention_indices))
                   for degree, model in zip(cp_degrees, models)]
        stage_profiles.append(tuple(zip(fixed, full, sliding, indices)))
    busy = [0.0] * stages
    stage_free = [0.0] * stages
    link_free = {}
    transfers = [(tuple(path if isinstance(path, BoundaryTransfer) else BoundaryTransfer(((-1, path),))
                        for path in relay), feedback) for relay, feedback in transfers]
    forward, feedback_path = transfers[0]
    uses = Counter(link for link, _ in feedback_path)
    if include_boundaries:
        uses.update(link for transfer_ in forward for link in transfer_.resources())
    shared = {link: [] for link, count in uses.items() if count > 1}
    ready = [0.0] * len(profiles)
    first_done = None
    prior_done = done = 0.0
    for context in range(first, end):
        if shared:
            earliest = min(ready)
            for slots in shared.values():
                keep_from = max(0, bisect_right(slots, (earliest, math.inf)) - 1)
                del slots[:keep_from]
        sliding_context = min(window, context) if window else 1
        attention_times = [(model.seconds((context + degree - 1) // degree),
                            model.seconds((sliding_context + degree - 1) // degree))
                           for degree, model in attention_indices]
        prior_done = done
        for i, (stage_costs, (relay, feedback)) in enumerate(zip(stage_profiles, transfers)):
            arrival = ready[i]
            for stage, (fixed, full, sliding, attn) in enumerate(stage_costs):
                if boundary_wait is not None and stage:
                    boundary_wait[stage] += max(0.0, arrival - max(stage_free[stage], upstream_finish))
                a, b = attention_times[attn]
                duration = fixed + full*a + sliding*b
                finish = max(arrival, stage_free[stage]) + duration
                stage_free[stage] = finish
                busy[stage] += duration
                if stage < stages-1:
                    upstream_finish = finish
                    arrival = relay[stage].schedule(finish, link_free, shared) if include_boundaries else finish
            if context + 1 < end:
                ready[i] = schedule_transfer(finish, feedback, link_free, shared)
            done = finish  # FIFO last-stage order preserves micro-batch completion order.
        if first_done is None:
            first_done = done
    return done, first_done, done-prior_done, busy


def candidate(mode, model, workload, chip, net, *, include_handoff=False, attention_options=AttentionOptions(),
              gemm_tile=GemmTile(), package_slice=None, microbatches=None):
    topology = net.topology
    package_modes = (mode if isinstance(mode, tuple) else (mode,) * net.devices)
    name = mode if isinstance(mode, str) else "mixed"
    try:
        if package_slice is not None:
            groups, degree = package_stages(mode, model, topology)
            layout = groups, degree, microbatches, split_contiguous(package_slice, len(groups))
        elif net.devices > 1:
            layout = multi_layout(package_modes, model, workload.batch_size, topology)
        else:
            layout = mode_layout(mode, model, workload.batch_size, topology)
        stages, cp, mbs, layers = layout
        cp_degrees = stage_context_degrees(cp, len(stages))
        attention = {}
        for m in set(mbs):
            for group, degree in zip(stages, cp_degrees):
                key = m, len(group), degree
                if key not in attention:
                    attention[key] = Shard(model, chip, net, group, degree, m, attention_options).attention()
    except ValueError as error:
        return {"parallelism": name, "package_modes": list(package_modes),
                "status": "unsupported", "reason": str(error), "decode_latency_ms": None,
                "decode_tps": None, "first_step_ms": None, "last_step_ms": None, "last_step_tps": None,
                "microbatch_sizes": [], "tp_degree": None, "cp_degree": None, "pp_degree": None,
                "peak_chiplet_gb": None, "peak_chiplet": None, "peak_device": None, "pipeline_hops": [],
                "feedback_hops": None, "pcie_service_ms": None, "pcie_bytes": None,
                **ATTENTION_METRICS, **BOUNDARY_METRICS, "stages": []}, None, None
    steps = workload.decode_steps
    embedding = layers[0][0][0] == 1
    output_head = layers[-1][-1][0] == len(model.spec.layers)
    peak, prompt_targets = placement(model, chip, net, layout, workload.batch_size,
                                     workload.cached_context, workload.final_cache_context,
                                     embedding=embedding, output_head=output_head)
    forward, feedback = pipeline_paths(stages, net)
    if package_slice is not None:
        # The package receives the next group from the outer PCIe pipeline.
        feedback = ()
    boundaries = tuple(boundary_sends(path, group, net) for path, group in zip(forward, stages[1:]))
    profiles, relays, work = {}, {}, {}
    kinds = tuple(dict.fromkeys(model.spec.layers))
    for m in set(mbs):
        fixed, full, sliding, blocks = [], [], [], []
        for index, (group, degree) in enumerate(zip(stages, cp_degrees)):
            shard = Shard(model, chip, net, group, degree, m, attention_options, gemm_tile)
            local = {kind: shard.block(kind) for kind in kinds if any(k == kind for _, k in layers[index])}
            first = embedding and index == 0
            prefix, suffix = shard.end_ops(first, output_head and index == len(stages)-1, first and len(group) > 1)
            duration = math.fsum(op.seconds for op in (*prefix, *suffix))
            duration += math.fsum(op.seconds for _,k in layers[index] for op in local[k])
            fixed.append(duration)
            sliding.append(sum(k=="sliding" for _,k in layers[index]))
            full.append(len(layers[index])-sliding[-1])
            blocks.append((local, prefix, suffix, attention[m, len(group), degree]))
        relays[m] = (tuple(boundary_transfer(sends, m * model.spec.hidden * BF16, chip, net)
                           for sends in boundaries),
                     net.transfer_path(feedback, m * INT32))
        profiles[m] = (fixed, full, sliding, tuple(block[-1] for block in blocks))
        work[m] = blocks
    schedule = ([profiles[m] for m in mbs], [relays[m] for m in mbs],
                workload.decode_contexts.start, workload.decode_contexts.stop, cp, model.spec.window)
    boundary_wait = [0.0] * len(stages)
    end, first, last, busy = pipeline_schedule(*schedule, boundary_wait=boundary_wait if forward else None)
    without_boundaries = (pipeline_schedule(*schedule, include_boundaries=False)[0]
                          if steps and forward and package_slice is None else end)
    bottleneck_chip = max(peak, key=peak.get)
    peak_gb = peak[bottleneck_chip]
    status = "not_run" if not steps else ("oom" if peak_gb > chip.hbm_gb else "ok")
    stage_metrics = []
    for i, group in enumerate(stages):
        dq_s = sum(op.dq_s for m in mbs for _,k in layers[i] for op in work[m][i][0][k])
        d2d_s = sum(op.d2d_s for m in mbs for _,k in layers[i] for op in work[m][i][0][k])
        d2d_s += sum(op.d2d_s for m in mbs for ops in work[m][i][1:3] for op in ops)
        outgoing = [relays[m][0][i] for m in mbs] if i < len(forward) else []
        boundary_s = sum(transfer_.service() for transfer_ in outgoing) * steps
        services = [hop for transfer_ in outgoing for _, path in transfer_.sends for hop in path]
        pcie_s = sum(seconds for edge, seconds in services if net.is_pcie(edge)) * steps
        dma_s = sum(seconds for (a, b), seconds in services if a == b) * steps
        stage_metrics.append({"stage": i+1, "device": net.device(group[0]) + 1,
                              "package_mode": package_modes[net.device(group[0])],
                              "layer_start": layers[i][0][0], "layer_end": layers[i][-1][0],
                              "tp_degree": len(group), "cp_degree": cp_degrees[i],
                              "chiplets": [net.coordinates(node) for node in group],
                              "busy_ms": busy[i]*MS, "idle_ms": max(0,end-busy[i])*MS,
                              "weight_dequantization_simd_ms": dq_s*steps*MS,
                              "collective_service_ms": d2d_s*steps*MS,
                              "outgoing_pipeline_service_ms": boundary_s*MS,
                              "outgoing_pipeline_endpoint_dma_service_ms": dma_s*MS,
                              "incoming_pipeline_boundary_wait_ms": boundary_wait[i]*MS,
                              "outgoing_pcie_service_ms": pcie_s*MS,
                              "peak_chiplet_gb": max(peak[node] for node in group)})
    pcie_forward_hops = sum(net.is_pcie(link) for path in forward for link in path)
    pcie_feedback_hops = sum(net.is_pcie(link) for link in feedback)
    pcie_bytes = workload.batch_size * (steps * pcie_forward_hops * model.spec.hidden * BF16
                                        + max(0, steps-1) * pcie_feedback_hops * INT32)
    feedback_pcie_s = sum(seconds for m in mbs for link, seconds in relays[m][1] if net.is_pcie(link))
    metrics = ATTENTION_METRICS.copy()
    if steps:
        largest = [(attn, (workload.final_cache_context + degree - 1) // degree)
                   for (m, _, degree), attn in attention.items() if m == max(mbs)]
        final_attention, slots = max(largest, key=lambda pair: pair[0].seconds(pair[1]))
        service = final_attention.service(slots)
        metrics.update({f"last_full_attention_{key}_us": value for key, value in service.report(1e6).items()})
        metrics.update(last_full_attention_latency_us=final_attention.seconds(slots) * 1e6,
                       last_full_attention_bottleneck=service.bottleneck,
                       last_full_attention_kv_read_bytes=slots * final_attention.groups * final_attention.kv_bytes,
                       attention_peak_sram_bytes_per_pe=final_attention.peak_sram_bytes_per_pe)
    tp_degrees = {len(stage) for stage in stages}
    result = {"parallelism": name, "package_modes": list(package_modes),
            "status": status, "reason": None, "decode_latency_ms": end*MS,
            "decode_tps": workload.batch_size*steps/end if end else None,
            "first_step_ms": first*MS if first is not None else None,
            "last_step_ms": last*MS if last is not None else None,
            "last_step_tps": workload.batch_size/last if last else None,
            "microbatch_sizes": list(mbs), "tp_degree": next(iter(tp_degrees)) if len(tp_degrees) == 1 else None,
            "cp_degree": cp if isinstance(cp, int) else None,
            "pp_degree": len(stages), "peak_chiplet_gb": peak_gb, "peak_chiplet": net.coordinates(bottleneck_chip),
            "peak_device": net.device(bottleneck_chip) + 1,
            "pipeline_hops": list(map(len, forward)), "feedback_hops": len(feedback),
            "pcie_bytes": pcie_bytes, "pcie_service_ms": sum(stage["outgoing_pcie_service_ms"] for stage in stage_metrics)
            + feedback_pcie_s * max(0, steps-1) * MS,
            "pp_boundary_service_ms": sum(stage["outgoing_pipeline_service_ms"] for stage in stage_metrics),
            "pp_boundary_exposed_ms": (end-without_boundaries)*MS,
            "decode_latency_without_pp_boundaries_ms": without_boundaries*MS,
            **metrics, "stages": stage_metrics}
    if include_handoff and steps:
        result["handoff"] = handoff(model, chip, net, prompt_targets, workload.batch_size, workload.cached_context)
    return result, work, layout


def choose_candidate(cases):
    feasible = [case for case in cases if case[0]["status"] == "ok"]
    ran = [case for case in cases if case[0]["status"] in ("ok", "oom")]
    # Prefer TP+PP on an exact tie. Keep a hypothetical case if every viable layout is OOM.
    order = lambda case: (case[0]["decode_latency_ms"], case[0]["parallelism"] != "tp+pp")
    return min(feasible or ran, key=order, default=None)


def evaluate_package_slices(model, workload, chip, net, attention_options, gemm_tile):
    layers = split_contiguous(tuple(enumerate(model.spec.layers, 1)), net.devices)
    local_net = replace(net, devices=1)
    mbs = multi_microbatches(workload.batch_size, net.topology, net.devices)
    reports, selected_modes = [], []
    for device, layer_slice in enumerate(layers, 1):
        cases = [candidate(mode, model, workload, chip, local_net, package_slice=layer_slice,
                           microbatches=mbs, attention_options=attention_options, gemm_tile=gemm_tile)
                 for mode in MODES]
        best = choose_candidate(cases)
        selected_modes.append(best[0]["parallelism"] if best else None)
        for trial, _, _ in cases:
            fields = ("parallelism", "status", "reason", "decode_latency_ms", "decode_tps", "peak_chiplet_gb")
            reports.append({"device": device, "layer_start": layer_slice[0][0], "layer_end": layer_slice[-1][0],
                            **{key: trial[key] for key in fields},
                            "selected_locally": best is not None and trial is best[0] and trial["status"] == "ok"})
    return reports, tuple(selected_modes)


def evaluate(model, workload, chip, net, *, include_handoff=False, attention_options=AttentionOptions(),
             gemm_tile=GemmTile(), package_trials=None):
    modes = list(MODES)
    if 1 < net.devices <= len(model.spec.layers) and workload.decode_steps:
        trials, local_choices = evaluate_package_slices(model, workload, chip, net, attention_options, gemm_tile)
        if package_trials is not None:
            package_trials.extend(trials)
        if all(local_choices) and len(set(local_choices)) > 1:
            modes.append(local_choices)
    cases = [candidate(mode, model, workload, chip, net, include_handoff=include_handoff,
                       attention_options=attention_options, gemm_tile=gemm_tile) for mode in modes]
    return [case[0] for case in cases], choose_candidate(cases)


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
        for label in ATTENTION_SERVICE_FIELDS:
            out[f"attention_{label}_ms"] = MS * math.fsum(
                getattr(op.attention_service, label) * n for op, n in operations_with_count)
        saved = (out["tensor_ms"] + out["vector_ms"] + out["hbm_ms"] + out["launch_ms"] - out["latency_ms"]
                 if name == "gqa_attention" else 0)
        out.update(overlap_saved_ms=max(0, saved), run_status=status)
        return out

    def emit(layer, kind, grouped):
        for operations_with_count in grouped.values():
            rows.append(row(layer, kind, operations_with_count))

    # Aggregate one stage's critical-rank service work across its micro-batches.
    counts = Counter(mbs)
    ledgers, attention_totals = {}, {}
    for stage, (members, degree) in enumerate(zip(layers, stage_context_degrees(cp, len(layers)))):
        mode_kinds = tuple(dict.fromkeys(k for _,k in members))
        for label, kind in [(f"stage_{stage+1}_input","embedding"), *[(k,k) for k in mode_kinds],
                            (f"stage_{stage+1}_output","output")]:
            by_op = defaultdict(list)
            for m, count in counts.items():
                block, prefix, suffix, attention = work[m][stage]
                if label == kind:
                    ops = block[kind]
                    window = model.spec.window if kind == "sliding" else None
                    key = (attention, degree, window)
                    if key not in attention_totals:
                        slots = tuple(((min(context, window) if window else context) + degree - 1) // degree
                                      for context in workload.decode_contexts)
                        service, elapsed, memory_calls = attention.aggregate(slots)
                        width = attention.rows * attention.width
                        work_spec = Work("gqa_attention", 4 * width * sum(slots), service.vector_ops,
                                         weight_bytes=attention.rows * BF16 * attention.sinks * steps,
                                         activation_bytes=width * BF16 * (1 + attention.finalize) * steps,
                                         kv_read_bytes=attention.groups * attention.kv_bytes * sum(slots))
                        attention_totals[key] = Operation(
                            work_spec, elapsed, service.tensor, service.vector, service.hbm,
                            launch_s=attention.launch_s * steps, compute_calls=steps - memory_calls,
                            memory_calls=memory_calls, attention_service=service)
                    a = attention_totals[key]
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
