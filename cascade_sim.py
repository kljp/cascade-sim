"""GPU and CASCADE analytical latency and energy model. Run with --help for options."""

import argparse
import csv
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from cascade_backend import Network, evaluate, operation_rows
from cascade_topology import DEFAULT_CHIPLET_COUNT, package_topology
from model_profiles import COMPUTE_PRECISIONS, DEFAULT_MODEL, MODEL_PROFILES, STORED_PRECISIONS, Model
from run_reporting import comparison_rows, create_run_directory, format_comparison, format_report, run_name

GB = 10**9
TERA = 10**12
MS = 1000
MAX_CONTEXT = max(profile.max_context for profile in MODEL_PROFILES.values())


class UnsupportedPrecisionError(ValueError):
    pass


@dataclass(frozen=True)
class Workload:
    input_seq_len: int
    final_seq_len: int
    batch_size: int

    def __post_init__(self):
        if not 1 <= self.input_seq_len <= self.final_seq_len <= MAX_CONTEXT:
            raise ValueError(f"Require 1 <= input length <= final length <= {MAX_CONTEXT}")
        if self.batch_size < 1:
            raise ValueError("Batch size must be positive")

    @property
    def generated_per_request(self):
        return self.final_seq_len - self.input_seq_len

    @property
    def decode_steps(self):
        return max(0, self.generated_per_request - 1)


@dataclass(frozen=True)
class GPU:
    tensor_tflops: float = 4000
    vector_tops: float = 130
    hbm_tbps: float = 22
    hbm_gb: float = 288
    prefill_power_w: float = 2300
    decode_power_w: float = 2300
    tensor_efficiency: float = 1
    vector_efficiency: float = 1
    hbm_efficiency: float = 1
    launch_us: float = 0
    reserve_gb: float = 2
    kv_cache_tensor_tflops: float | None = None

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "kv_cache_tensor_tflops" and value is None:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if value == 0 and name not in ("launch_us", "reserve_gb"):
                raise ValueError(f"{name} must be positive")
            if name.endswith("_efficiency") and value > 1:
                raise ValueError(f"{name} must be at most 1")

    def cost(self, work):
        rate = self.tensor_tflops
        if work.operation == "gqa_attention" and self.kv_cache_tensor_tflops is not None:
            rate = self.kv_cache_tensor_tflops
        tensor = work.tensor_flops / (rate * self.tensor_efficiency * TERA)
        vector = work.vector_ops / (self.vector_tops * self.vector_efficiency * TERA)
        memory = work.hbm_bytes / (self.hbm_tbps * self.hbm_efficiency * TERA)
        return Cost(tensor, vector, memory)


@dataclass(frozen=True)
class GPUProfile:
    name: str
    bf16_tflops: float
    fp8_tflops: float
    fp4_tflops: float | None
    vector_tops: float
    hbm_tbps: float
    hbm_gb: float
    power_w: float

    def tensor_rate(self, precision):
        rates = {"bf16": self.bf16_tflops, "fp16": self.bf16_tflops,
                 "fp8": self.fp8_tflops, "fp4": self.fp4_tflops}
        rate = rates[precision]
        if rate is None:
            raise UnsupportedPrecisionError(f"{self.name} does not support {precision.upper()} compute")
        return rate

    def configure(self, precision):
        rate = self.tensor_rate(precision)
        return GPU(rate, self.vector_tops, self.hbm_tbps, self.hbm_gb, self.power_w, self.power_w)


GPU_PROFILES = {
    "rubin": GPUProfile("Rubin", 4000, 17_500, 35_000, 130, 22, 288, 2300),
    "blackwell": GPUProfile("Blackwell B200 SXM", 2250, 4500, 9000, 75, 8, 180, 1000),
    "h100": GPUProfile("H100 SXM 80 GB", 989.5, 1979, None, 67, 3.35, 80, 700),
}
DEFAULT_ACCELERATOR = "cascade"
CASCADE_PROFILE = GPUProfile("CASCADE", 22, 44, 88, .256, 2.75, 24, 1052)


@dataclass(frozen=True)
class Options:
    prefill_chunk_size: int = 2048
    prefill_query_tile: int = 64
    overlap_prefill_kv_write: bool = False

    def __post_init__(self):
        if min(self.prefill_chunk_size, self.prefill_query_tile) < 1:
            raise ValueError("Prefill chunk size and query tile must be positive")


@dataclass(frozen=True)
class Cost:
    tensor_s: float
    vector_s: float
    hbm_s: float

    @property
    def compute_s(self):
        return self.tensor_s + self.vector_s

    @property
    def roofline_s(self):
        return max(self.compute_s, self.hbm_s)


@dataclass
class Totals:
    calls: int = 0
    tensor_flops: float = 0
    vector_ops: float = 0
    weight_bytes: float = 0
    activation_bytes: float = 0
    kv_read_bytes: float = 0
    kv_write_bytes: float = 0
    tensor_ms: float = 0
    vector_ms: float = 0
    hbm_ms: float = 0
    launch_ms: float = 0
    compute_bound_calls: int = 0
    memory_bound_calls: int = 0
    overlap_saved_ms: float = 0
    latency_ms: float = 0

    def add(self, work, cost, gpu, calls=1, saved_s=0):
        """Accumulate a repeated, identical invocation."""
        compute_calls = calls if cost.compute_s >= cost.hbm_s else 0
        self.add_aggregate(
            work, cost, gpu, calls, cost.roofline_s * calls, compute_calls,
            saved_s=saved_s, work_multiplier=calls,
        )

    def add_aggregate(self, work, cost, gpu, calls, latency_s, compute_calls,
                      saved_s=0, work_multiplier=1):
        self.calls += calls
        self.tensor_flops += work.tensor_flops * work_multiplier
        self.vector_ops += work.vector_ops * work_multiplier
        self.weight_bytes += work.weight_bytes * work_multiplier
        self.activation_bytes += work.activation_bytes * work_multiplier
        self.kv_read_bytes += work.kv_read_bytes * work_multiplier
        self.kv_write_bytes += work.kv_write_bytes * work_multiplier
        self.tensor_ms += cost.tensor_s * work_multiplier * MS
        self.vector_ms += cost.vector_s * work_multiplier * MS
        self.hbm_ms += cost.hbm_s * work_multiplier * MS
        launch_s = calls * gpu.launch_us * 1e-6
        self.launch_ms += launch_s * MS
        self.compute_bound_calls += compute_calls
        self.memory_bound_calls += calls - compute_calls
        self.overlap_saved_ms += saved_s * MS
        self.latency_ms += (latency_s + launch_s - saved_s) * MS

    def row(self):
        return {
            **asdict(self),
            "hbm_bytes": (
                self.weight_bytes + self.activation_bytes + self.kv_read_bytes + self.kv_write_bytes
            ),
        }


def record(table, group, works, gpu, calls=1):
    for work in works:
        tally = table.setdefault((group, work.operation), Totals())
        tally.add(work, gpu.cost(work), gpu, calls=calls)


def prefill_chunks(workload, options):
    for past in range(0, workload.input_seq_len, options.prefill_chunk_size):
        yield past, min(past + options.prefill_chunk_size, workload.input_seq_len)


def capacity(workload, gpu, options, model=DEFAULT_MODEL):
    batch = workload.batch_size
    weights = model.weight_bytes()
    reserve = gpu.reserve_gb * GB
    prefill_peak = max(
        model.cache_bytes(batch, end) + model.workspace_bytes(batch * (end - past), batch)
        for past, end in prefill_chunks(workload, options)
    )
    context = workload.input_seq_len + workload.decode_steps
    final_kv = model.cache_bytes(batch, context)
    decode_peak = final_kv + model.workspace_bytes(batch, batch) if workload.decode_steps else None
    prefill_peak += weights + reserve
    if decode_peak is not None:
        decode_peak += weights + reserve
    total = max(prefill_peak, decode_peak or 0)
    capacity_bytes = gpu.hbm_gb * GB
    oom_phases = [phase for phase, peak in (("prefill", prefill_peak), ("decode", decode_peak))
                  if peak is not None and peak > capacity_bytes]
    return {
        "capacity_gb": gpu.hbm_gb,
        "resident_weights_gb": weights / GB,
        "prefill_end_kv_cache_gb": model.cache_bytes(batch, workload.input_seq_len) / GB,
        "final_kv_cache_gb": final_kv / GB,
        "prefill_peak_estimate_gb": prefill_peak / GB,
        "decode_peak_estimate_gb": decode_peak / GB if decode_peak is not None else None,
        "peak_estimate_gb": total / GB,
        "reserve_gb": gpu.reserve_gb,
        "oom_phases": oom_phases,
        "shortfall_gb": max(0, total - capacity_bytes) / GB,
    }


def simulate_prefill(workload, gpu, options, model=DEFAULT_MODEL):
    table = {}
    batch = workload.batch_size
    for past, end in prefill_chunks(workload, options):
        rows = batch * (end - past)
        record(table, "embedding", [model.embedding(rows)], gpu)
        before = model.before_attention(rows)
        for kind in dict.fromkeys(model.spec.layers):
            stored = min(end - past, model.spec.window) if kind == "sliding" else end - past
            write = model.kv_cache_write(batch * stored)
            attention = model.prefill_attention(batch, past, end, kind, options.prefill_query_tile)

            record(table, kind, before, gpu)
            if kind == "sliding":
                # Attention uses the old window and current staged KV before evicting old entries.
                record(table, kind, [attention, write], gpu)
            else:
                write_cost = gpu.cost(write)
                saved = 0
                if options.overlap_prefill_kv_write:
                    attn_cost = gpu.cost(attention)
                    joint = max(
                        attn_cost.compute_s,
                        attn_cost.vector_s + write_cost.vector_s,
                        attn_cost.hbm_s + write_cost.hbm_s,
                    )
                    saved = max(0.0, attn_cost.roofline_s + write_cost.roofline_s - joint)
                tally = table.setdefault((kind, write.operation), Totals())
                tally.add(write, write_cost, gpu, saved_s=min(saved, write_cost.roofline_s))
                record(table, kind, [attention], gpu)
            record(table, kind, model.after_attention(rows, kind), gpu)
    if workload.generated_per_request:
        record(table, "output", model.output_head(batch), gpu)
    return table


def decode_attention(batch, first_context, steps, kind, gpu, model=DEFAULT_MODEL):
    first_slots = min(first_context, model.spec.window) if kind == "sliding" else first_context
    last_context = first_context + steps - 1
    last_slots = min(last_context, model.spec.window) if kind == "sliding" else last_context
    changing_steps = last_slots - first_slots + 1
    slot_sum = (first_slots + last_slots) * changing_steps // 2
    slot_sum += (steps - changing_steps) * last_slots
    staged_slots = batch if kind == "sliding" else 0
    one = model.attention(batch, batch * first_slots, batch * first_slots, staged_slots)
    start = gpu.cost(one)
    next_count = batch * (first_slots + 1)
    next_slot = gpu.cost(model.attention(batch, next_count, next_count, staged_slots))
    compute_delta = next_slot.compute_s - start.compute_s
    hbm_delta = next_slot.hbm_s - start.hbm_s

    # Sum the roofline max per context so a binding-resource change is preserved.
    latency_s = 0.0
    compute_calls = 0
    for step in range(changing_steps):
        compute_s = start.compute_s + step * compute_delta
        hbm_s = start.hbm_s + step * hbm_delta
        latency_s += max(compute_s, hbm_s)
        compute_calls += compute_s >= hbm_s

    end_compute = start.compute_s + (changing_steps - 1) * compute_delta
    end_hbm = start.hbm_s + (changing_steps - 1) * hbm_delta
    saturated_steps = steps - changing_steps
    latency_s += saturated_steps * max(end_compute, end_hbm)
    compute_calls += saturated_steps * (end_compute >= end_hbm)

    work = model.attention(batch * steps, batch * slot_sum, batch * slot_sum, staged_slots * steps)
    work = replace(work, weight_bytes=one.weight_bytes * steps)
    tally = Totals()
    tally.add_aggregate(work, gpu.cost(work), gpu, steps, latency_s, compute_calls)
    return tally, start.roofline_s, max(end_compute, end_hbm)


def simulate_decode(workload, gpu, model=DEFAULT_MODEL):
    table = {}
    batch, steps = workload.batch_size, workload.decode_steps
    if not steps:
        return table, None, None
    record(table, "embedding", [model.embedding(batch)], gpu, steps)
    before = model.before_attention(batch)
    write = model.kv_cache_write(batch)
    first_attention_s = last_attention_s = 0
    for kind in dict.fromkeys(model.spec.layers):
        record(table, kind, before, gpu, steps)
        if kind != "sliding":
            record(table, kind, [write], gpu, steps)
        attn, first_s, last_s = decode_attention(batch, workload.input_seq_len + 1, steps, kind, gpu, model)
        table[kind, "gqa_attention"] = attn
        if kind == "sliding":
            record(table, kind, [write], gpu, steps)
        record(table, kind, model.after_attention(batch, kind), gpu, steps)
        count = model.spec.layers.count(kind)
        first_attention_s += count * first_s
        last_attention_s += count * last_s
    record(table, "output", model.output_head(batch), gpu, steps)

    constant_ms = math.fsum(
        (tally.launch_ms if operation == "gqa_attention" else tally.latency_ms)
        * (model.spec.layers.count(kind) or 1)
        for (kind, operation), tally in table.items()
    ) / steps
    return table, constant_ms + first_attention_s * MS, constant_ms + last_attention_s * MS


def breakdown(phase, table, model=DEFAULT_MODEL):
    by_group = {}
    for (group, operation), tally in table.items():
        by_group.setdefault(group, []).append((operation, tally))
    layers = [("embedding", "embedding")]
    layers += list(enumerate(model.spec.layers, start=1))
    layers.append(("output_head", "output"))
    return [
        {"phase": phase, "layer": layer, "layer_type": kind, "operation": operation, **tally.row()}
        for layer, kind in layers
        for operation, tally in by_group.get(kind, [])
    ]


def phase_metrics(tokens, latency_ms, watts):
    duration_s = latency_ms / MS
    energy = duration_s * watts
    return {
        "tokens": tokens,
        "latency_ms": latency_ms,
        "tokens_per_second": tokens / duration_s if duration_s else None,
        "power_w": watts,
        "energy_j": energy,
        "tokens_per_joule": tokens / energy if energy else None,
    }


PRECISION_PRESETS = ("bf16", "original")
CASCADE_CHIPLET = replace(CASCADE_PROFILE.configure("bf16"),
                          prefill_power_w=GPU_PROFILES["rubin"].power_w, reserve_gb=.125)


def cascade_profile(precision, chiplet_count):
    return replace(CASCADE_CHIPLET, tensor_tflops=CASCADE_PROFILE.tensor_rate(precision),
                   decode_power_w=CASCADE_CHIPLET.decode_power_w * chiplet_count / DEFAULT_CHIPLET_COUNT)


def resolve_model(model_name, precision=None, stored_precision=None, compute_precision=None,
                  kv_cache_stored_precision=None, kv_cache_compute_precision=None,
                  expert_routing="expected"):
    if precision is not None and precision not in PRECISION_PRESETS:
        raise ValueError(f"Unsupported precision preset: {precision}")
    if precision is not None:
        stored_precision = None if precision == "original" else "bf16"
        compute_precision = kv_cache_stored_precision = kv_cache_compute_precision = None
    else:
        stored_precision = stored_precision or "bf16"
    return Model(MODEL_PROFILES[model_name], stored_precision, compute_precision,
                 kv_cache_stored_precision or "bf16", kv_cache_compute_precision, expert_routing)


def cascade_memory(prefill_memory, chip, best, chiplet_count):
    peak = best["peak_chiplet_gb"] if best else None
    phases = [phase for phase in prefill_memory["oom_phases"] if phase == "prefill"]
    if best and best["status"] == "oom":
        phases.append("decode")
    return {
        "capacity_gb": chip.hbm_gb,
        "peak_estimate_gb": peak,
        "peak_chiplet": best["peak_chiplet"] if best else None,
        "package_capacity_gb": chip.hbm_gb * chiplet_count,
        "prefill_peak_estimate_gb": prefill_memory["prefill_peak_estimate_gb"],
        "prefill_capacity_gb": prefill_memory["capacity_gb"],
        "oom_phases": phases,
        "shortfall_gb": max(0, (peak or 0) - chip.hbm_gb,
                            prefill_memory["prefill_peak_estimate_gb"] - prefill_memory["capacity_gb"]),
    }


def simulate(workload, gpu=None, options=Options(), *, model_name="gpt-oss-120b",
             accelerator=DEFAULT_ACCELERATOR, stored_precision=None, compute_precision=None,
             kv_cache_stored_precision=None, kv_cache_compute_precision=None, gpu_overrides=None,
             precision=None, expert_routing="expected", cascade_network=Network()):
    model = resolve_model(model_name, precision, stored_precision, compute_precision,
                          kv_cache_stored_precision, kv_cache_compute_precision, expert_routing)
    if workload.final_seq_len > model.spec.max_context:
        raise ValueError(f"{model.spec.name} supports up to {model.spec.max_context:,} context tokens")
    cascade = accelerator == "cascade"
    chiplet_count = len(cascade_network.topology.chiplets) if cascade else 0
    profile = CASCADE_PROFILE if cascade else GPU_PROFILES[accelerator]
    preset = (cascade_profile(model.compute_precision, chiplet_count)
              if cascade else profile.configure(model.compute_precision))
    gpu = preset if gpu is None else gpu
    if gpu_overrides:
        gpu = replace(gpu, **gpu_overrides)
    kv_rate = profile.tensor_rate(model.kv_cache_compute_precision)
    if model.kv_cache_compute_precision == model.compute_precision:
        kv_rate = gpu.tensor_tflops
    if gpu.kv_cache_tensor_tflops is None:
        gpu = replace(gpu, kv_cache_tensor_tflops=kv_rate)
    prefill_gpu = gpu
    if cascade:
        rubin = GPU_PROFILES["rubin"]
        prefill_gpu = replace(rubin.configure(model.compute_precision), prefill_power_w=gpu.prefill_power_w,
                              kv_cache_tensor_tflops=rubin.tensor_rate(model.kv_cache_compute_precision))
    memory = capacity(workload, prefill_gpu, options, model)
    prefill = breakdown("prefill", simulate_prefill(workload, prefill_gpu, options, model), model)
    prefill_ms = math.fsum(row["latency_ms"] for row in prefill)
    steps = workload.decode_steps
    batch = workload.batch_size
    generated = batch * workload.generated_per_request
    cascade_report = {}
    handoff_ms = handoff_j = 0.0
    unsupported = False
    if cascade:
        candidates, chosen = evaluate(model, workload, gpu, cascade_network)
        best = chosen[0] if chosen else None
        memory = cascade_memory(memory, gpu, best, chiplet_count)
        unsupported = bool(steps and best is None)
        feasible = best and not memory["oom_phases"]
        decode_ms, first_ms, last_ms = ((best["decode_latency_ms"], best["first_step_ms"], best["last_step_ms"])
                                       if best else (0.0, None, None))
        status = "oom" if memory["oom_phases"] else "unsupported" if unsupported else "ok"
        decode = operation_rows(model, gpu, workload, chosen, status)
        path = best["handoff"] if best else None
        if path:
            handoff_ms = path["latency_ms"]
            handoff_j = handoff_ms / MS * (gpu.prefill_power_w + gpu.decode_power_w)
            path = {**path, "energy_j": handoff_j}
        cascade_report = {
            "parallelism": best["parallelism"] if feasible else None,
            "estimated_parallelism": best["parallelism"] if best else None,
            "parallelism_candidates": candidates,
            "kv_handoff": path,
            "cascade_network": cascade_network.report(),
            "package_parameters": {
                "chiplets": chiplet_count, "tensor_tflops": gpu.tensor_tflops * chiplet_count,
                "kv_cache_tensor_tflops": gpu.kv_cache_tensor_tflops * chiplet_count,
                "vector_tops": gpu.vector_tops * chiplet_count, "hbm_tbps": gpu.hbm_tbps * chiplet_count,
                "hbm_gb": gpu.hbm_gb * chiplet_count, "decode_power_w": gpu.decode_power_w,
                "decode_power_per_chiplet_w": gpu.decode_power_w / chiplet_count,
            },
            "breakdown_accounting": "critical-rank service time; decode latency is pipeline makespan",
        }
        for row in prefill:
            row.update(weight_dequantization_simd_ms=0, d2d_ms=0)
    else:
        decode_table, first_ms, last_ms = simulate_decode(workload, gpu, model)
        decode = breakdown("decode", decode_table, model)
        decode_ms = math.fsum(row["latency_ms"] for row in decode)
    status = "oom" if memory["oom_phases"] else "unsupported" if unsupported else "ok"
    prefill_metrics = phase_metrics(batch * workload.input_seq_len, prefill_ms, gpu.prefill_power_w)
    decode_metrics = phase_metrics(batch * steps, decode_ms, gpu.decode_power_w)
    total_s = (prefill_ms + handoff_ms + decode_ms) / MS
    total_j = prefill_metrics["energy_j"] + handoff_j + decode_metrics["energy_j"]
    rows = prefill + decode
    for row in rows:
        row["run_status"] = status
    return {
        "model": model.spec.name,
        "accelerator": accelerator,
        "gpu_profile": f"CASCADE ({chiplet_count} chiplets, Rubin prefill)" if cascade else profile.name,
        **cascade_report,
        "status": status,
        "precision": {"preset": precision or ("custom" if any(x is not None for x in (
            stored_precision, compute_precision, kv_cache_stored_precision, kv_cache_compute_precision))
            else "bf16"), **model.precision_report()},
        "expert_routing": expert_routing,
        "workload": asdict(workload),
        "gpu_parameters": asdict(gpu) if not cascade else {
            **asdict(gpu), "chiplets": chiplet_count, "parameter_scope": "per chiplet except phase power",
            "prefill_gpu": "rubin",
        },
        "model_options": asdict(options),
        "memory": memory,
        "prefill": {
            **prefill_metrics,
            "ttft_ms": prefill_ms if generated else None,
            "chunks": (workload.input_seq_len + options.prefill_chunk_size - 1)
            // options.prefill_chunk_size,
            "overlap_saved_ms": math.fsum(row["overlap_saved_ms"] for row in prefill),
        },
        "decode": {
            **decode_metrics,
            **({"latency_ms": None, "energy_j": None, "tokens": 0} if unsupported else {}),
            "steps": steps,
            "mean_tpot_ms": decode_ms / steps if steps and not unsupported else None,
            "first_step_ms": first_ms,
            "last_step_ms": last_ms,
        },
        "end_to_end": {
            "latency_ms": None if unsupported else total_s * MS,
            "energy_j": None if unsupported else total_j,
            "generated_tokens": batch if unsupported else generated,
            "generated_tokens_per_second": None if unsupported else generated / total_s,
            "generated_tokens_per_joule": None if unsupported else generated / total_j,
        },
    }, rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(directory, summary_json, rows):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(summary_json + "\n", encoding="utf-8")
    write_csv(directory / "operation_breakdown.csv", rows)
    summary = json.loads(summary_json)
    if "parallelism_candidates" in summary:
        candidates = summary["parallelism_candidates"]
        write_csv(directory / "parallelism_candidates.csv", [
            {**{k: v for k, v in candidate.items() if k not in ("stages", "handoff")},
             "selected": candidate["parallelism"] == summary["parallelism"]}
            for candidate in candidates
        ])
        stages = [
            {"parallelism": candidate["parallelism"], **stage}
            for candidate in candidates for stage in candidate["stages"]
        ]
        if stages:
            write_csv(directory / "cascade_stages.csv", stages)
    layers = layer_breakdown(rows)
    write_csv(directory / "layer_breakdown.csv", layers)
    return layers


def layer_breakdown(rows):
    layers = {}
    for row in rows:
        key = (row["phase"], row["layer"], row["layer_type"])
        layers.setdefault(key, []).append(row)
    fields = tuple(name for name in rows[0]
                   if name not in ("phase", "layer", "layer_type", "operation", "run_status"))
    return [
        {
            "phase": phase,
            "layer": layer,
            "layer_type": kind,
            **{field: math.fsum(row[field] for row in group) for field in fields},
            "run_status": group[0].get("run_status", "ok"),
        }
        for (phase, layer, kind), group in layers.items()
    ]


def chiplet_coordinate(value):
    try:
        row, col = (int(part) for part in value.split(","))
        if row > 0 and col > 0:
            return row, col
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a one-indexed chiplet coordinate ROW,COL")


def add_network_arguments(parser):
    network = parser.add_argument_group("CASCADE package and links")
    network.add_argument("--chiplets", type=int, default=DEFAULT_CHIPLET_COUNT,
                         help="Chiplets in one CASCADE package, a multiple of 4 (default: 16)")
    network.add_argument("--d2d-gbps", type=float, default=128)
    network.add_argument("--pcie-gbps", type=float, default=128)
    network.add_argument("--d2d-hop-ns", type=float, default=0)
    network.add_argument("--host-chiplets", nargs=2, type=chiplet_coordinate,
                         metavar="ROW,COL", help="PCIe ingress chiplets (default: middle of west edge)")


def network_from_arguments(args):
    topology = package_topology(args.chiplets)
    hosts = tuple(topology.chiplet(*position) for position in args.host_chiplets) if args.host_chiplets else None
    return Network(args.d2d_gbps, args.pcie_gbps, args.d2d_hop_ns, hosts, topology)


def save_run(directory, metadata, results, plotters):
    compare = len(results) > 1
    reports = {}
    for accelerator, (summary, rows) in results.items():
        target = directory / accelerator if compare else directory
        summary["run"] = {**metadata, "output_directory": str(target)}
        serialized = json.dumps(summary, indent=2, allow_nan=False)
        if rows:
            layers = write_reports(target, serialized, rows)
            if plotters:
                plotters[0](target, summary, rows, layers)
        else:
            target.mkdir(parents=True, exist_ok=True)
            (target / "summary.json").write_text(serialized + "\n", encoding="utf-8")
        reports[accelerator] = summary
    if compare:
        comparison = comparison_rows(reports)
        report = {"run": metadata, "comparison": comparison, "accelerators": reports}
        serialized = json.dumps(report, indent=2, allow_nan=False)
        (directory / "comparison.json").write_text(serialized + "\n", encoding="utf-8")
        write_csv(directory / "comparison.csv", comparison)
        if plotters:
            plotters[1](directory, comparison)
        return report, serialized
    return next(iter(reports.values())), serialized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str.lower, choices=MODEL_PROFILES, default="gpt-oss-120b")
    parser.add_argument("--accelerator", "--gpu", type=str.lower, choices=("cascade", *GPU_PROFILES),
                        nargs="+", action="extend", help="One or more independent profiles (default: cascade)")
    parser.add_argument("--precision", choices=PRECISION_PRESETS,
                        help="Explicit preset takes priority over all individual precision flags (default: BF16)")
    parser.add_argument("--expert-routing", choices=("expected", "max-distinct"), default="expected",
                        help="Distinct experts per token group (default: expected under uniform routing)")
    parser.add_argument("--stored-precision", type=str.lower, choices=STORED_PRECISIONS,
                        help="Override the model's matrix weight storage")
    parser.add_argument("--compute-precision", type=str.lower, choices=COMPUTE_PRECISIONS,
                        help="Override tensor compute precision (default: bf16)")
    parser.add_argument("--kv-cache-stored-precision", type=str.lower, choices=STORED_PRECISIONS,
                        help="Weight-independent KV cache storage format (default: bf16)")
    parser.add_argument("--kv-cache-compute-precision", type=str.lower, choices=COMPUTE_PRECISIONS,
                        help="Tensor precision for QK and AV matmuls (defaults to --compute-precision)")
    parser.add_argument("--input-seq-len", required=True, type=int, help="Prompt tokens per request")
    parser.add_argument("--final-seq-len", required=True, type=int, help="Prompt plus generated tokens")
    parser.add_argument("--batch-size", required=True, type=int, help="Same-length requests in one batch")
    output = parser.add_argument_group("run reports")
    location = output.add_mutually_exclusive_group()
    location.add_argument("--runs-dir", type=Path, default=Path("results"),
                          help="Parent directory for timestamped runs (default: results)")
    location.add_argument("--out-dir", type=Path, help="Use an exact new output directory")
    output.add_argument("--run-name", type=run_name, help="Run label using letters, digits, - or _")
    output.add_argument("--output-format", choices=("json", "text"), default="json",
                        help="CLI summary format (default: json)")
    output.add_argument("--plots", action="store_true", help="Save SVG charts (requires matplotlib)")
    settings = parser.add_argument_group("analytical model")
    settings.add_argument("--prefill-chunk-size", type=int, default=Options.prefill_chunk_size)
    settings.add_argument("--prefill-query-tile", type=int, default=Options.prefill_query_tile)
    settings.add_argument("--overlap-prefill-kv-write", action="store_true")
    add_network_arguments(parser)
    hardware = parser.add_argument_group("accelerator profile overrides")
    for field in asdict(GPU()):
        hardware.add_argument("--" + field.replace("_", "-"), type=float)
    args = parser.parse_args()
    started_at = datetime.now(timezone.utc)
    try:
        plotters = None
        if args.plots:
            try:
                from run_plots import write_comparison_plot, write_plots
                plotters = (write_plots, write_comparison_plot)
            except ModuleNotFoundError as error:
                if error.name == "matplotlib":
                    raise ValueError(
                        "--plots requires Matplotlib. Install dependencies with python3 -m pip install -r requirements.txt."
                    ) from error
                raise
        workload = Workload(args.input_seq_len, args.final_seq_len, args.batch_size)
        gpu_overrides = {field: getattr(args, field) for field in asdict(GPU())
                         if getattr(args, field) is not None}
        options = Options(args.prefill_chunk_size, args.prefill_query_tile, args.overlap_prefill_kv_write)
        accelerators = tuple(dict.fromkeys(args.accelerator or (DEFAULT_ACCELERATOR,)))
        network = network_from_arguments(args)
        results = {}
        for accelerator in accelerators:
            try:
                results[accelerator] = simulate(
                    workload, options=options, model_name=args.model, accelerator=accelerator,
                    stored_precision=args.stored_precision, compute_precision=args.compute_precision,
                    kv_cache_stored_precision=args.kv_cache_stored_precision,
                    kv_cache_compute_precision=args.kv_cache_compute_precision, gpu_overrides=gpu_overrides,
                    precision=args.precision, expert_routing=args.expert_routing, cascade_network=network)
            except UnsupportedPrecisionError as error:
                if len(accelerators) == 1:
                    raise
                results[accelerator] = ({"accelerator": accelerator, "model": MODEL_PROFILES[args.model].name,
                                         "workload": asdict(workload), "status": "unsupported",
                                         "reason": str(error)}, [])
        directory = create_run_directory(started_at, args.run_name, args.runs_dir, args.out_dir)
        try:
            metadata = {
                "id": directory.name,
                "name": args.run_name,
                "started_at_utc": started_at.isoformat(timespec="microseconds"),
                "output_directory": str(directory),
                "plots": args.plots,
            }
            summary, summary_json = save_run(directory, metadata, results, plotters)
        except Exception:
            shutil.rmtree(directory)
            raise
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    formatter = format_comparison if len(results) > 1 else format_report
    print(formatter(summary) if args.output_format == "text" else summary_json)


if __name__ == "__main__":
    sys.exit(main())
