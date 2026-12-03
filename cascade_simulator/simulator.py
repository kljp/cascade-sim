"""Analytical latency and energy model for GPU, CASCADE, and AMMA+Rubin inference."""

import argparse
import csv
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import cascade_simulator.backends.amma_backend as amma
from cascade_simulator.cascade_attention import (ATTENTION_OPTIONS, ATTENTION_SERVICE_FIELDS, AttentionOptions,
                               add_attention_arguments, attention_from_arguments)
from cascade_simulator.backends.cascade_backend import DEFAULT_D2D_HOP_NS, DEFAULT_PCIE_HOP_NS, Network, evaluate, operation_rows
from cascade_simulator.cascade_gemm import GEMM_OPTIONS, GemmTile, add_gemm_arguments, gemm_from_arguments
from cascade_simulator.backends.cascade_topology import DEFAULT_CHIPLET_COUNT, package_topology
from cascade_simulator.model_profiles import (COMPUTE_PRECISIONS, DEFAULT_EXPERT_ROUTING, DEFAULT_MODEL, EXPERT_ROUTING_MODES,
                            MODEL_PROFILES, STORED_PRECISIONS, Model)
from cascade_simulator.backends.rubin_backend import DEFAULT_NVLINK_GBPS, DEFAULT_NVLINK_HOP_NS, RubinTP, UnsupportedPartitionError
from cascade_simulator.run_reporting import create_run_directory, format_report, run_name

GB = 10**9
TERA = 10**12
MS = 1000
MAX_CONTEXT = max(profile.max_context for profile in MODEL_PROFILES.values())
FIXED_CONTEXT_REPEATS = 2
UNSUPPORTED_CONFIGURATION_EXIT = 3
CASCADE_NETWORK_OPTIONS = ("chiplets", "host-chiplets", "d2d-gbps", "d2d-hop-ns")
RUBIN_NETWORK_OPTIONS = ("nvlink-gbps", "nvlink-hop-ns")


class UnsupportedPrecisionError(ValueError):
    pass


@dataclass(frozen=True)
class Workload:
    input_seq_len: int | None
    final_seq_len: int | None
    batch_size: int
    context_length: int | None = None
    context_repeats: int | None = None
    allow_context_extrapolation: bool = False

    def __post_init__(self):
        if self.batch_size < 1:
            raise ValueError("Batch size must be positive")
        if self.context_repeats is None:
            repeats = FIXED_CONTEXT_REPEATS if self.context_length is not None else 1
            object.__setattr__(self, "context_repeats", repeats)
        if type(self.context_repeats) is not int or self.context_repeats < 1:
            raise ValueError("Context repeats must be a positive integer")
        if self.context_length is None and (self.context_repeats != 1 or self.allow_context_extrapolation):
            raise ValueError("Context replay and extrapolation require a fixed context")
        if self.context_length is not None:
            if type(self.context_length) is not int or self.context_length < 0:
                raise ValueError("Context length must be a nonnegative integer")
            if self.context_length >= MAX_CONTEXT and not self.allow_context_extrapolation:
                raise ValueError(f"Require context length < {MAX_CONTEXT} for fixed-context decode")
            object.__setattr__(self, "input_seq_len", None)
            object.__setattr__(self, "final_seq_len", None)
        elif (self.input_seq_len is None or self.final_seq_len is None
              or not 1 <= self.input_seq_len <= self.final_seq_len <= MAX_CONTEXT):
            raise ValueError(f"Require 1 <= input length <= final length <= {MAX_CONTEXT}")

    @property
    def generated_per_request(self):
        return self.context_repeats if self.context_length is not None else self.final_seq_len - self.input_seq_len

    @property
    def decode_steps(self):
        return self.context_repeats if self.context_length is not None else max(0, self.generated_per_request - 1)

    @property
    def cached_context(self):
        return self.input_seq_len if self.context_length is None else self.context_length

    @property
    def decode_contexts(self):
        start = self.cached_context + 1
        if self.context_repeats > 1:
            return (start,) * self.context_repeats
        return range(start, start + self.decode_steps)

    @property
    def final_cache_context(self):
        return self.cached_context + (1 if self.context_length is not None else self.decode_steps)

    def report(self):
        if self.context_length is not None:
            report = {"context_length": self.context_length, "batch_size": self.batch_size}
            if self.context_repeats > 1:
                report["context_repeats"] = self.context_repeats
            return report
        return {"input_seq_len": self.input_seq_len, "final_seq_len": self.final_seq_len,
                "batch_size": self.batch_size}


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
AMMA_CHIPLET_PROFILE = GPUProfile("AMMA", 48, 96, 192, .256, 2.75, 36, 1440)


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


@dataclass
class NVLinkTotals(Totals):
    nvlink_bytes: float = 0


def record_nvlink(table, group, operation, transfer, calls):
    size, seconds = transfer
    tally = table.setdefault((group, operation), NVLinkTotals())
    tally.calls += calls
    tally.nvlink_bytes += size * calls
    tally.latency_ms += seconds * calls * MS


def record_embedding(table, rows, gpu, model, tp, calls=1):
    record(table, "embedding", [model.embedding(rows)], gpu, calls)
    if tp:
        record_nvlink(table, "embedding", "nvlink_embedding_all_reduce", tp.all_reduce(rows, model.spec.hidden), calls)


def record_output(table, batch, gpu, model, tp, calls=1):
    record(table, "output", model.output_head(batch), gpu, calls)
    if tp:
        record_nvlink(table, "output", "nvlink_token_all_gather", tp.gather_token_candidates(batch), calls)


def record_tail(table, kind, rows, gpu, model, tp, calls=1):
    operations = model.after_attention(rows, kind)
    if tp is None:
        record(table, kind, operations, gpu, calls)
        return
    first, *middle, last = operations
    transfer = tp.all_reduce(rows, model.spec.hidden)
    record(table, kind, [first], gpu, calls)
    record_nvlink(table, kind, "nvlink_attention_all_reduce", transfer, calls)
    record(table, kind, middle, gpu, calls)
    if kind == "full_dense":
        record_nvlink(table, kind, "nvlink_ffn_all_reduce", transfer, calls)
        record(table, kind, [last], gpu, calls)
    else:
        # Use the existing aggregate accounting for local MoE combination and residual.
        record(table, kind, [last], gpu, calls)
        record_nvlink(table, kind, "nvlink_ffn_all_reduce", transfer, calls)


def prefill_chunks(workload, options):
    for past in range(0, workload.input_seq_len, options.prefill_chunk_size):
        yield past, min(past + options.prefill_chunk_size, workload.input_seq_len)


def decode_capacity(workload, gpu, model):
    batch = workload.batch_size
    weights = model.weight_bytes()
    reserve = gpu.reserve_gb * GB
    context = workload.final_cache_context
    final_kv = model.cache_bytes(batch, context)
    decode_peak = (final_kv + model.workspace_bytes(batch, batch) + weights + reserve) / GB if workload.decode_steps else None
    shortfall = max(0, (decode_peak or 0) - gpu.hbm_gb)
    return {
        "capacity_gb": gpu.hbm_gb,
        "resident_weights_gb": weights / GB,
        "final_kv_cache_gb": final_kv / GB,
        "decode_peak_estimate_gb": decode_peak,
        "peak_estimate_gb": decode_peak,
        "reserve_gb": gpu.reserve_gb,
        "oom_phases": ["decode"] if shortfall else [],
        "shortfall_gb": shortfall,
    }


def add_prefill_capacity(memory, workload, gpu, options, model):
    batch = workload.batch_size
    peak = max(model.cache_bytes(batch, end) + model.workspace_bytes(batch * (end - past), batch)
               for past, end in prefill_chunks(workload, options))
    peak = (peak + model.weight_bytes()) / GB + gpu.reserve_gb
    memory.update(prefill_peak_estimate_gb=peak, prefill_capacity_gb=gpu.hbm_gb,
                  prefill_end_kv_cache_gb=model.cache_bytes(batch, workload.input_seq_len) / GB)
    if peak > gpu.hbm_gb:
        memory["oom_phases"].insert(0, "prefill")
        memory["shortfall_gb"] = max(memory["shortfall_gb"], peak - gpu.hbm_gb)


def simulate_prefill(workload, gpu, options, model=DEFAULT_MODEL):
    table = {}
    batch = workload.batch_size
    for past, end in prefill_chunks(workload, options):
        rows = batch * (end - past)
        record_embedding(table, rows, gpu, model, None)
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
            record_tail(table, kind, rows, gpu, model, None)
    if workload.generated_per_request:
        record_output(table, batch, gpu, model, None)
    return table


def decode_attention(batch, first_context, steps, kind, gpu, model=DEFAULT_MODEL, *, fixed_context=False):
    first_slots = min(first_context, model.spec.window) if kind == "sliding" else first_context
    last_context = first_context if fixed_context else first_context + steps - 1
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


def simulate_decode(workload, gpu, model=DEFAULT_MODEL, tp=None):
    table = {}
    batch, steps = workload.batch_size, workload.decode_steps
    if not steps:
        return table, None, None
    record_embedding(table, batch, gpu, model, tp, steps)
    before = model.before_attention(batch)
    write = model.kv_cache_write(batch)
    first_attention_s = last_attention_s = 0
    for kind in dict.fromkeys(model.spec.layers):
        record(table, kind, before, gpu, steps)
        if kind != "sliding":
            record(table, kind, [write], gpu, steps)
        attn, first_s, last_s = decode_attention(batch, workload.decode_contexts[0], steps, kind, gpu, model,
                                               fixed_context=workload.context_length is not None)
        table[kind, "gqa_attention"] = attn
        if kind == "sliding":
            record(table, kind, [write], gpu, steps)
        record_tail(table, kind, batch, gpu, model, tp, steps)
        count = model.spec.layers.count(kind)
        first_attention_s += count * first_s
        last_attention_s += count * last_s
    record_output(table, batch, gpu, model, tp, steps)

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
                  expert_routing=DEFAULT_EXPERT_ROUTING):
    if precision is not None and precision not in PRECISION_PRESETS:
        raise ValueError(f"Unsupported precision preset: {precision}")
    if precision is not None:
        stored_precision = None if precision == "original" else "bf16"
        compute_precision = kv_cache_stored_precision = kv_cache_compute_precision = None
    else:
        stored_precision = stored_precision or "bf16"
    return Model(MODEL_PROFILES[model_name], stored_precision, compute_precision,
                 kv_cache_stored_precision or "bf16", kv_cache_compute_precision, expert_routing)


def cascade_memory(chip, best, chiplet_count, devices):
    peak = best["peak_chiplet_gb"] if best else None
    shortfall = max(0, (peak or 0) - chip.hbm_gb)
    return {
        "capacity_gb": chip.hbm_gb,
        "peak_estimate_gb": peak,
        "peak_chiplet": best["peak_chiplet"] if best else None,
        "peak_device": best["peak_device"] if best else None,
        "package_capacity_gb": chip.hbm_gb * chiplet_count,
        "decode_system_capacity_gb": chip.hbm_gb * chiplet_count * devices,
        "oom_phases": ["decode"] if shortfall else [],
        "shortfall_gb": shortfall,
    }


def gpu_kv_handoff(workload, rank_model, gpu, devices, network):
    rank_bytes = rank_model.cache_bytes(workload.batch_size, workload.input_seq_len)
    # A single source link sends each destination's shard, including any replicated KV heads.
    size = rank_bytes * devices
    pcie_s = size / (network.pcie_gbps * GB) + network.pcie_hop_ns * 1e-9
    write_s = rank_bytes / (gpu.hbm_tbps * gpu.hbm_efficiency * TERA)
    return {"latency_ms": max(pcie_s, write_s) * MS, "pcie_bytes": size,
            "pcie_ms": pcie_s * MS, "hbm_write_ms": write_s * MS}


def simulate(workload, gpu=None, options=Options(), *, model_name="gpt-oss-120b",
             accelerator=DEFAULT_ACCELERATOR, stored_precision=None, compute_precision=None,
             kv_cache_stored_precision=None, kv_cache_compute_precision=None, gpu_overrides=None,
             precision=None, expert_routing=DEFAULT_EXPERT_ROUTING, cascade_network=Network(), devices=1,
             nvlink_gbps=DEFAULT_NVLINK_GBPS, nvlink_hop_ns=DEFAULT_NVLINK_HOP_NS, prefill=False,
             attention_options=AttentionOptions(), gemm_tile=GemmTile(), amma_d2d=amma.D2DLink()):
    counts = amma.device_counts(devices, accelerator)
    hybrid = accelerator == amma.ACCELERATOR
    devices = sum(counts) if hybrid else counts
    if devices > 1 and not hybrid and accelerator not in ("rubin", "cascade"):
        raise ValueError("Multi-device simulation supports Rubin, CASCADE, and AMMA+Rubin")
    model = resolve_model(model_name, precision, stored_precision, compute_precision,
                          kv_cache_stored_precision, kv_cache_compute_precision, expert_routing)
    prefill = prefill and workload.context_length is None
    limit = workload.final_seq_len if workload.context_length is None else workload.final_cache_context
    if limit > model.spec.max_context and not workload.allow_context_extrapolation:
        raise ValueError(f"{model.spec.name} supports up to {model.spec.max_context:,} context tokens")
    cascade = accelerator == "cascade"
    if cascade:
        cascade_network = replace(cascade_network, devices=devices)
    tp = RubinTP(devices, nvlink_gbps, nvlink_hop_ns) if accelerator == "rubin" and devices > 1 else None
    rank_model = tp.shard(model) if tp else model
    chiplet_count = len(cascade_network.topology.chiplets) if cascade else 0
    profile = CASCADE_PROFILE if cascade else GPU_PROFILES["rubin" if hybrid else accelerator]
    rubin = GPU_PROFILES["rubin"]
    preset = (cascade_profile(model.compute_precision, chiplet_count)
              if cascade else replace(profile.configure(model.compute_precision), prefill_power_w=rubin.power_w))
    gpu = preset if gpu is None else gpu
    if gpu_overrides:
        gpu = replace(gpu, **gpu_overrides)
    kv_rate = profile.tensor_rate(model.kv_cache_compute_precision)
    if model.kv_cache_compute_precision == model.compute_precision:
        kv_rate = gpu.tensor_tflops
    if gpu.kv_cache_tensor_tflops is None:
        gpu = replace(gpu, kv_cache_tensor_tflops=kv_rate)
    steps = workload.decode_steps
    batch = workload.batch_size
    generated = batch * workload.generated_per_request
    accelerator_report = {}
    path = None
    unsupported = False
    decode_power = gpu.decode_power_w * devices
    if cascade:
        candidates, chosen = evaluate(model, workload, gpu, cascade_network, include_handoff=prefill,
                                      attention_options=attention_options, gemm_tile=gemm_tile)
        best = chosen[0] if chosen else None
        memory = cascade_memory(gpu, best, chiplet_count, devices)
        unsupported = bool(steps and best is None)
        feasible = best and not memory["oom_phases"]
        decode_ms, first_ms, last_ms = ((best["decode_latency_ms"], best["first_step_ms"], best["last_step_ms"])
                                       if best else (0.0, None, None))
        status = "oom" if memory["oom_phases"] else "unsupported" if unsupported else "ok"
        decode = operation_rows(model, gpu, workload, chosen, status)
        path = best.get("handoff") if best else None
        accelerator_report = {
            "parallelism": best["parallelism"] if feasible else None,
            "estimated_parallelism": best["parallelism"] if best else None,
            "parallelism_candidates": candidates,
            "cascade_network": cascade_network.report(),
            "cascade_attention": attention_options.report(gpu),
            "cascade_gemm_tile": gemm_tile.report(),
            "package_parameters": {
                "chiplets": chiplet_count, "tensor_tflops": gpu.tensor_tflops * chiplet_count,
                "kv_cache_tensor_tflops": gpu.kv_cache_tensor_tflops * chiplet_count,
                "vector_tops": gpu.vector_tops * chiplet_count, "hbm_tbps": gpu.hbm_tbps * chiplet_count,
                "hbm_gb": gpu.hbm_gb * chiplet_count, "decode_power_w": gpu.decode_power_w,
                "decode_power_per_chiplet_w": gpu.decode_power_w / chiplet_count,
            },
            "breakdown_accounting": "critical-rank service time; decode latency is pipeline makespan",
        }
    elif hybrid:
        mapping = amma.Mapping.build(model, counts)
        nvlink = RubinTP(mapping.rubin_devices, nvlink_gbps, nvlink_hop_ns) if mapping.rubin_devices > 1 else None
        chip = replace(AMMA_CHIPLET_PROFILE.configure(model.compute_precision),
                       reserve_gb=.125,
                       kv_cache_tensor_tflops=AMMA_CHIPLET_PROFILE.tensor_rate(model.kv_cache_compute_precision))
        decode, memory, settings, first_ms, last_ms, path = amma.simulate_decode(
            model, workload, chip, gpu, mapping, cascade_network, nvlink, d2d_link=amma_d2d, prefill=prefill)
        decode_ms = math.fsum(row["latency_ms"] for row in decode)
        decode_power = chip.decode_power_w * mapping.amma_devices + gpu.decode_power_w * mapping.rubin_devices
        accelerator_report = {
            "amma_parameters": settings,
            "breakdown_accounting": "critical-rank operations and exposed transfers; one batch at a time",
        }
    else:
        memory = decode_capacity(workload, gpu, rank_model)
        decode_table, first_ms, last_ms = simulate_decode(workload, gpu, rank_model, tp)
        decode = breakdown("decode", decode_table, rank_model)
        decode_ms = math.fsum(row["latency_ms"] for row in decode)
        if prefill and steps:
            path = gpu_kv_handoff(workload, rank_model, gpu, devices, cascade_network)
    system = {"devices": devices, "prefill_devices": int(prefill),
              "decode_devices": devices, "parallelism": None, "interconnect": None}
    if tp:
        memory.update(scope="per_gpu", system_capacity_gb=gpu.hbm_gb * devices,
                      kv_head_replication=max(1, devices // model.spec.kv_heads))
        for row in decode:
            row["nvlink_ms"] = row["latency_ms"] if "nvlink_bytes" in row else 0
            row.setdefault("nvlink_bytes", 0)
        system.update(parallelism="tp", tp_degree=devices, interconnect="nvlink",
                      bandwidth_gbps_per_direction=tp.nvlink_gbps, hop_ns=tp.hop_ns,
                      nvlink_decode_ms=math.fsum(row["nvlink_ms"] for row in decode))
    if cascade and devices > 1:
        system.update(parallelism="pp", pp_degree=devices, interconnect="pcie",
                      package_modes=best["package_modes"] if feasible else None,
                      estimated_package_modes=best["package_modes"] if best else None,
                      bandwidth_gbps_per_direction=cascade_network.pcie_gbps, hop_ns=cascade_network.pcie_hop_ns,
                      pcie_decode_service_ms=best["pcie_service_ms"] if best else None,
                      pcie_decode_bytes=best["pcie_bytes"] if best else None)
    if hybrid:
        system.update(parallelism="afd", interconnect="host-staged-pcie",
                      amma_devices=mapping.amma_devices, rubin_devices=mapping.rubin_devices,
                      amma_master_package=1, rubin_master_gpu=1,
                      amma_package_tp_degree=mapping.amma_devices, amma_chiplet_tp_degree=mapping.tp,
                      amma_chiplet_cp_degree=mapping.cp, rubin_ffn_tp_degree=mapping.rubin_devices,
                      amma_inter_package_link="pcie-p2p" if mapping.amma_devices > 1 else None,
                      rubin_inter_gpu_link="nvlink" if nvlink else None,
                      pcie_gbps_per_direction=cascade_network.pcie_gbps, pcie_leg_ns=cascade_network.pcie_hop_ns,
                      d2d_gbps_per_direction=amma_d2d.gbps, d2d_hop_ns=amma_d2d.hop_ns,
                      nvlink_gbps_per_direction=nvlink.nvlink_gbps if nvlink else None,
                      nvlink_round_ns=nvlink.hop_ns if nvlink else None,
                      communication={link: {"ms": math.fsum(row[f"{link}_ms"] for row in decode),
                                            "bytes": sum(row[f"{link}_bytes"] for row in decode)}
                                     for link in amma.LINKS})
    replay = workload.context_repeats > 1
    decode_metrics = phase_metrics(batch * steps, decode_ms, decode_power)
    replay_metrics = {}
    if replay and not unsupported:
        replay_metrics = {"replay": decode_metrics}
        interval_ms = (decode_ms - first_ms) / (steps - 1)
        decode_metrics = phase_metrics(batch, interval_ms, decode_power)
    phase_report = {}
    prefill_rows = []
    if prefill:
        system["prefill_accelerator"] = "rubin"
        prefill_gpu = replace(rubin.configure(model.compute_precision), prefill_power_w=gpu.prefill_power_w,
                              kv_cache_tensor_tflops=rubin.tensor_rate(model.kv_cache_compute_precision))
        add_prefill_capacity(memory, workload, prefill_gpu, options, model)
        prefill_rows = breakdown("prefill", simulate_prefill(workload, prefill_gpu, options, model), model)
        if cascade:
            for row in prefill_rows:
                row.update(weight_dequantization_simd_ms=0, d2d_ms=0)
                row.update({f"attention_{name}_ms": 0 for name in ATTENTION_SERVICE_FIELDS})
        if tp:
            for row in prefill_rows:
                row.update(nvlink_ms=0, nvlink_bytes=0)
        if hybrid:
            for row in prefill_rows:
                row.update(executor="prefill_rubin", pcie_dma_legs=0)
                row.update({f"{link}_{unit}": 0 for link in amma.LINKS for unit in ("ms", "bytes")})
                row.update({f"attention_{name}_ms": 0 for name in ATTENTION_SERVICE_FIELDS})
        prefill_ms = math.fsum(row["latency_ms"] for row in prefill_rows)
        prefill_metrics = phase_metrics(batch * workload.input_seq_len, prefill_ms, prefill_gpu.prefill_power_w)
        if path:
            path = {**path, "pcie_gbps": cascade_network.pcie_gbps, "pcie_hop_ns": cascade_network.pcie_hop_ns,
                    "energy_j": path["latency_ms"] / MS * (prefill_gpu.prefill_power_w + decode_power)}
        handoff_ms = path["latency_ms"] if path else 0
        handoff_j = path["energy_j"] if path else 0
        total_s = (prefill_ms + handoff_ms + decode_ms) / MS
        total_j = prefill_metrics["energy_j"] + handoff_j + decode_metrics["energy_j"]
        phase_report = {
            "kv_handoff": path,
            "prefill": {
                **prefill_metrics,
                "ttft_ms": prefill_ms if generated else None,
                "chunks": (workload.input_seq_len + options.prefill_chunk_size - 1) // options.prefill_chunk_size,
                "overlap_saved_ms": math.fsum(row["overlap_saved_ms"] for row in prefill_rows),
            },
            "end_to_end": {
                "latency_ms": None if unsupported else total_s * MS,
                "energy_j": None if unsupported else total_j,
                "generated_tokens": batch if unsupported else generated,
                "generated_tokens_per_second": None if unsupported else generated / total_s,
                "generated_tokens_per_joule": None if unsupported else generated / total_j,
            },
        }
    status = "oom" if memory["oom_phases"] else "unsupported" if unsupported else "ok"
    rows = prefill_rows + decode
    for row in rows:
        row["run_status"] = status
    gpu_parameters = asdict(gpu)
    if not prefill:
        del gpu_parameters["prefill_power_w"]
    if cascade:
        gpu_parameters.update(chiplets=chiplet_count, parameter_scope="per chiplet except phase power")
    if hybrid:
        gpu_parameters["parameter_scope"] = "per Rubin GPU"
    return {
        "model": model.spec.name,
        "accelerator": accelerator,
        "gpu_profile": (f"CASCADE ({devices} x {chiplet_count} chiplets)" if cascade and devices > 1
                        else f"CASCADE ({chiplet_count} chiplets)" if cascade
                        else f"AMMA+Rubin ({mapping.amma_devices} AMMA, {mapping.rubin_devices} Rubin)" if hybrid
                        else f"{profile.name} TP{devices}" if tp else profile.name),
        "system": system,
        **accelerator_report,
        "status": status,
        "precision": {"preset": precision or ("custom" if any(x is not None for x in (
            stored_precision, compute_precision, kv_cache_stored_precision, kv_cache_compute_precision))
            else "bf16"), **model.precision_report()},
        "expert_routing": expert_routing,
        "workload": workload.report(),
        **({"timing_mode": "fixed_context_replay" if workload.context_repeats > 1 else "isolated_decode_step",
            **({"context_extrapolated": True} if limit > model.spec.max_context else {})}
           if workload.context_length is not None else {}),
        "gpu_parameters": gpu_parameters,
        "model_options": asdict(options),
        "memory": memory,
        **phase_report,
        "decode": {
            **decode_metrics,
            **replay_metrics,
            **({"latency_ms": None, "energy_j": None, "tokens": 0} if unsupported else {}),
            "steps": steps,
            "mean_tpot_ms": (decode_metrics["latency_ms"] if replay else decode_ms / steps)
                            if steps and not unsupported else None,
            "first_step_ms": first_ms,
            "last_step_ms": last_ms,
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
    if rows:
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
    if layers:
        write_csv(directory / "layer_breakdown.csv", layers)
    return layers


def layer_breakdown(rows):
    if not rows:
        return []
    layers = {}
    for row in rows:
        key = (row["phase"], row["layer"], row["layer_type"])
        layers.setdefault(key, []).append(row)
    fields = tuple(name for name in rows[0]
                   if name not in ("phase", "layer", "layer_type", "operation", "executor", "run_status"))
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
    network.add_argument("--chiplets", type=int,
                         help="Chiplets in one CASCADE package, a multiple of 4 (default: 16)")
    network.add_argument("--d2d-gbps", type=float, help="GB/s per link direction (default: 128)")
    network.add_argument("--d2d-hop-ns", type=float, help=f"Latency per D2D hop or round (default: {DEFAULT_D2D_HOP_NS} ns)")
    network.add_argument("--host-chiplets", nargs=2, type=chiplet_coordinate,
                         metavar="ROW,COL", help="PCIe ingress chiplets (default: middle of west edge)")
    pcie = parser.add_argument_group("PCIe handoff and package links")
    pcie.add_argument("--pcie-gbps", type=float, help="Bandwidth per direction (default: 128 GB/s)")
    pcie.add_argument("--pcie-hop-ns", type=float, help=f"Latency per PCIe hop (default: {DEFAULT_PCIE_HOP_NS} ns)")


def network_from_arguments(args):
    topology = package_topology(DEFAULT_CHIPLET_COUNT if args.chiplets is None else args.chiplets)
    hosts = tuple(topology.chiplet(*position) for position in args.host_chiplets) if args.host_chiplets else None
    overrides = {key: value for key, value in (("d2d_gbps", args.d2d_gbps), ("pcie_gbps", args.pcie_gbps),
                                                ("hop_ns", args.d2d_hop_ns), ("pcie_hop_ns", args.pcie_hop_ns))
                 if value is not None}
    return Network(hosts=hosts, topology=topology, **overrides)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", type=str.lower, choices=MODEL_PROFILES, default="gpt-oss-120b")
    parser.add_argument("--accelerator", "--gpu", type=str.lower, choices=("cascade", amma.ACCELERATOR, *GPU_PROFILES),
                        action="append", help="One accelerator profile (default: cascade)")
    parser.add_argument("--devices", default=1, metavar="N|AMMA,RUBIN",
                        help="Decode device count (default: 1), or AMMA and Rubin counts for AMMA+Rubin")
    parser.add_argument("--prefill", choices=("on", "off"), default="off",
                        help="Include prefill on a dedicated Rubin GPU and KV handoff (default: off)")
    parser.add_argument("--precision", choices=PRECISION_PRESETS,
                        help="Explicit preset takes priority over all individual precision flags (default: BF16)")
    parser.add_argument("--expert-routing", choices=EXPERT_ROUTING_MODES, default=DEFAULT_EXPERT_ROUTING,
                        help="Distinct experts per token group (default: %(default)s under uniform routing)")
    parser.add_argument("--stored-precision", type=str.lower, choices=STORED_PRECISIONS,
                        help="Override the model's matrix weight storage")
    parser.add_argument("--compute-precision", type=str.lower, choices=COMPUTE_PRECISIONS,
                        help="Override tensor compute precision (default: bf16)")
    parser.add_argument("--kv-cache-stored-precision", type=str.lower, choices=STORED_PRECISIONS,
                        help="Weight-independent KV cache storage format (default: bf16)")
    parser.add_argument("--kv-cache-compute-precision", type=str.lower, choices=COMPUTE_PRECISIONS,
                        help="Tensor precision for QK and AV matmuls (defaults to --compute-precision)")
    parser.add_argument("--input-seq-len", type=int, help="Prompt tokens per request for a generation run")
    parser.add_argument("--final-seq-len", type=int, help="Prompt plus generated tokens for a generation run")
    parser.add_argument("--context-length", type=int,
                        help="Cached tokens per request for consecutive decode steps; disables prefill")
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
    amma_links = parser.add_argument_group("AMMA package links")
    amma_links.add_argument("--amma-d2d-gbps", type=float,
                            help=f"GB/s per AMMA mesh link direction (default: {amma.D2D_GBPS})")
    amma_links.add_argument("--amma-d2d-hop-ns", type=float,
                            help=f"Latency per AMMA mesh hop (default: {amma.D2D_HOP_NS} ns)")
    add_attention_arguments(parser)
    add_gemm_arguments(parser)
    nvlink = parser.add_argument_group("Rubin NVLink")
    nvlink.add_argument("--nvlink-gbps", type=float, help="GB/s per GPU per direction (default: 1800)")
    nvlink.add_argument("--nvlink-hop-ns", type=float,
                        help=f"Latency per collective round (default: {DEFAULT_NVLINK_HOP_NS} ns)")
    hardware = parser.add_argument_group("accelerator profile overrides")
    for field in asdict(GPU()):
        hardware.add_argument("--" + field.replace("_", "-"), type=float)
    args = parser.parse_args()
    accelerators = args.accelerator or [DEFAULT_ACCELERATOR]
    if len(accelerators) != 1:
        parser.error("Specify one --accelerator. Use compare.py to evaluate multiple configurations.")
    accelerator = accelerators[0]
    try:
        devices = amma.device_counts(args.devices, accelerator)
    except ValueError as error:
        parser.error(str(error))
    if accelerator != "cascade":
        cascade_options = [f"--{key}" for key in (*CASCADE_NETWORK_OPTIONS, *ATTENTION_OPTIONS, *GEMM_OPTIONS)
                           if getattr(args, key.replace("-", "_")) is not None]
        if cascade_options:
            parser.error(f"CASCADE-only options: {', '.join(cascade_options)}")
    if accelerator != amma.ACCELERATOR and any(
        getattr(args, key.replace("-", "_")) is not None for key in amma.D2D_OPTIONS
    ):
        parser.error("AMMA D2D options require --accelerator amma+rubin")
    rubin_count = devices[1] if accelerator == amma.ACCELERATOR else devices if accelerator == "rubin" else 0
    if rubin_count < 2 and any(
        getattr(args, key.replace("-", "_")) is not None for key in RUBIN_NETWORK_OPTIONS
    ):
        parser.error("NVLink options require multiple Rubin GPUs")
    started_at = datetime.now(timezone.utc)
    try:
        if args.plots:
            try:
                from cascade_simulator.run_plots import write_plots
            except ModuleNotFoundError as error:
                if error.name == "matplotlib":
                    raise ValueError(
                        "--plots requires Matplotlib. Install dependencies with python3 -m pip install -r requirements.txt."
                    ) from error
                raise
        workload = Workload(args.input_seq_len, args.final_seq_len, args.batch_size, args.context_length)
        gpu_overrides = {field: getattr(args, field) for field in asdict(GPU())
                         if getattr(args, field) is not None}
        options = Options(args.prefill_chunk_size, args.prefill_query_tile, args.overlap_prefill_kv_write)
        amma_d2d = amma.D2DLink(
            gbps=amma.D2D_GBPS if args.amma_d2d_gbps is None else args.amma_d2d_gbps,
            hop_ns=amma.D2D_HOP_NS if args.amma_d2d_hop_ns is None else args.amma_d2d_hop_ns,
        )
        summary, rows = simulate(
            workload, options=options, model_name=args.model, accelerator=accelerator,
            stored_precision=args.stored_precision, compute_precision=args.compute_precision,
            kv_cache_stored_precision=args.kv_cache_stored_precision,
            kv_cache_compute_precision=args.kv_cache_compute_precision, gpu_overrides=gpu_overrides,
            precision=args.precision, expert_routing=args.expert_routing, cascade_network=network_from_arguments(args),
            devices=devices, nvlink_gbps=DEFAULT_NVLINK_GBPS if args.nvlink_gbps is None else args.nvlink_gbps,
            nvlink_hop_ns=DEFAULT_NVLINK_HOP_NS if args.nvlink_hop_ns is None else args.nvlink_hop_ns,
            prefill=args.prefill == "on", attention_options=attention_from_arguments(args),
            gemm_tile=gemm_from_arguments(args), amma_d2d=amma_d2d)
        directory = create_run_directory(started_at, args.run_name, args.runs_dir, args.out_dir)
        try:
            summary["run"] = {
                "id": directory.name,
                "name": args.run_name,
                "started_at_utc": started_at.isoformat(timespec="microseconds"),
                "output_directory": str(directory),
                "plots": args.plots,
            }
            summary_json = json.dumps(summary, indent=2, allow_nan=False)
            layers = write_reports(directory, summary_json, rows)
            if args.plots:
                write_plots(directory, summary, rows, layers)
        except Exception:
            shutil.rmtree(directory)
            raise
    except (UnsupportedPrecisionError, UnsupportedPartitionError) as error:
        parser.exit(UNSUPPORTED_CONFIGURATION_EXIT, f"{error}\n")
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    print(format_report(summary) if args.output_format == "text" else summary_json)


if __name__ == "__main__":
    sys.exit(main())
