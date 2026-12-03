"""Compare decode performance and per-layer service time across accelerators."""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from cascade_dse import BATCH_SIZES, FINAL_SEQUENCE_LENGTHS
from cascade_simulator.simulator import (PRECISION_PRESETS, Workload, simulate, write_csv, write_reports)
from cascade_simulator.model_profiles import EXPERT_ROUTING_MODES, MODEL_PROFILES
from cascade_simulator.backends.rubin_backend import UnsupportedPartitionError
from cascade_simulator.run_reporting import create_run_directory, display_number, run_name

REPEATS = 2
DEVICES = (1, 2, 4, 8)
REFERENCE_CONTEXT = 100_000
REFERENCE_BATCH = {"gpt-oss-120b": 32, "qwen3-30b-a3b": 32, "glm-4.5-air": 8}
BATCH_SWEEP_CONTEXT = {"gpt-oss-120b": 100_000, "qwen3-30b-a3b": 100_000, "glm-4.5-air": 25_000}
ACCELERATORS = {"single": ("cascade", "rubin"), "multi": ("cascade", "amma+rubin", "rubin")}
SWEEPS = {"single": ("batch", "context"), "multi": ("strong", "weak")}
CATEGORIES = ("Norm and residual", "QKV and KV update", "Attention", "Output projection",
              "Communication", "Router", "Experts", "Other")
BREAKDOWN_FIELDS = ("case_id", "model", "accelerator", "batch_size", "context_tokens",
                    "devices", "status", "mapping", "context_extrapolated", "layer", "layer_type",
                    "category", "service_ms_per_step", "share_of_layer_pct")


def study_points(suite, models):
    for model in models:
        batch = REFERENCE_BATCH[model]
        if suite == "single":
            for size in BATCH_SIZES:
                yield "batch", model, size, BATCH_SWEEP_CONTEXT[model], 1
            for context in FINAL_SEQUENCE_LENGTHS:
                yield "context", model, batch, context, 1
        else:
            for devices in DEVICES:
                yield "strong", model, batch, REFERENCE_CONTEXT, devices
                yield "weak", model, batch, REFERENCE_CONTEXT * devices, devices


def operation_category(name):
    if name.startswith(("cp_query_", "cp_attention_reduce", "amma_cp_", "amma_d2d_", "amma_pcie_",
                        "nvlink_", "tp_", "rubin_to_amma_", "amma_to_rubin_", "rubin_attention_broadcast")):
        return "Communication"
    if name in ("qkv_projection", "qk_rms_norm", "rope", "kv_cache_write"):
        return "QKV and KV update"
    if name in ("gqa_attention", "cp_attention_normalize", "amma_attention_normalize"):
        return "Attention"
    if name.startswith("o_projection"):
        return "Output projection"
    if name in ("moe_router_projection", "moe_topk_and_dispatch"):
        return "Router"
    if name.startswith(("dense_ffn_", "shared_expert_", "moe_gate_", "moe_down_", "moe_swiglu", "moe_combine")):
        return "Experts"
    if name.endswith(("_rms_norm", "_residual")):
        return "Norm and residual"
    return "Other"


def layer_services(rows, candidate, steps):
    """Collect per-layer service time for a representative completion interval."""
    kinds = {}
    services = defaultdict(Counter)
    for row in rows:
        layer = row["layer"]
        if type(layer) is not int or row["phase"] != "decode":
            continue
        kinds[layer] = row["layer_type"]
        services[layer][operation_category(row["operation"])] += row["latency_ms"] / steps
    if candidate and kinds:
        for stage in candidate["stages"]:
            services[stage["layer_end"]]["Communication"] += stage["outgoing_pipeline_service_ms"] / steps
        # Feedback occurs between completions. The last iteration has no trailing feedback.
        services[max(kinds)]["Communication"] += candidate["pp_feedback_service_ms"] / (steps - 1)
    return kinds, services


def result_row(model, batch, context, accelerator, devices, summary=None, reason=None):
    extrapolated = context > MODEL_PROFILES[model].max_context
    hybrid = accelerator == "amma+rubin"
    result = {
        "case_id": None, "model": model, "accelerator": accelerator, "batch_size": batch,
        "context_tokens": context, "devices": devices, "status": "not_applicable",
        "mapping": None, "context_extrapolated": extrapolated,
        "amma_devices": devices // 2 if hybrid else 0,
        "rubin_devices": devices // 2 if hybrid else devices if accelerator == "rubin" else 0,
        "decode_step_ms": None, "decode_tps": None, "decode_tokens_per_joule": None,
        "decode_power_w": None, "first_step_ms": None, "last_step_ms": None,
        "pp_boundary_service_ms_per_step": None, "pp_boundary_exposed_ms_per_step": None,
        "pp_feedback_service_ms_per_step": None, "layer_service_ms_per_step": None, "reason": reason,
    }
    if summary is not None:
        decode = summary["decode"]
        system = summary["system"]
        mapping = summary.get("parallelism") or summary.get("estimated_parallelism")
        if hybrid:
            mapping = (f"AMMA{system['amma_devices']} TP{system['amma_chiplet_tp_degree']}"
                       f"+CP{system['amma_chiplet_cp_degree']}; Rubin TP{system['rubin_ffn_tp_degree']}")
        elif accelerator == "rubin":
            mapping = f"TP{devices}"
        result.update(status=summary["status"], mapping=mapping, decode_power_w=decode["power_w"],
                      first_step_ms=decode["first_step_ms"], last_step_ms=decode["last_step_ms"])
        step_ms = decode["last_step_ms"]
        if step_ms is not None:
            tps = batch * 1000 / step_ms
            result.update(decode_step_ms=step_ms, decode_tps=tps, decode_tokens_per_joule=tps / decode["power_w"])
    return result


def run_case(directory, writer, model, batch, context, accelerator, devices, precision, routing):
    if accelerator == "amma+rubin" and devices == 1:
        return result_row(model, batch, context, accelerator, devices,
                          reason="AMMA+Rubin requires at least one device of each type."), {}
    configuration = (devices // 2, devices // 2) if accelerator == "amma+rubin" else devices
    workload = Workload(None, None, batch, context - 1, REPEATS, allow_context_extrapolation=True)
    try:
        summary, rows = simulate(workload, model_name=model, accelerator=accelerator, devices=configuration,
                                 precision=precision, expert_routing=routing)
    except UnsupportedPartitionError as error:
        result = result_row(model, batch, context, accelerator, devices, reason=str(error))
        result["status"] = "unsupported"
        return result, {}
    result = result_row(model, batch, context, accelerator, devices, summary=summary)
    case_id = f"{model}_{accelerator.replace('+', '-')}_b{batch}_c{context}_d{devices}"
    expected = summary.get("parallelism") or summary.get("estimated_parallelism")
    candidate = next((item for item in summary.get("parallelism_candidates", [])
                      if item["parallelism"] == expected), None)
    if candidate:
        result.update(pp_boundary_service_ms_per_step=candidate["pp_boundary_service_ms"] / REPEATS,
                      pp_boundary_exposed_ms_per_step=candidate["pp_boundary_exposed_last_step_ms"],
                      pp_feedback_service_ms_per_step=candidate["pp_feedback_service_ms"] / (REPEATS - 1))
    result["case_id"] = case_id
    case_info = {key: result[key] for key in BREAKDOWN_FIELDS[:9]}
    kinds, services = layer_services(rows, candidate, REPEATS)
    totals = Counter()
    for layer, seconds in services.items():
        layer_total = math.fsum(seconds.values())
        for category in CATEGORIES:
            value = seconds[category]
            if value:
                totals[category] += value
                writer.writerow({**case_info, "layer": layer, "layer_type": kinds[layer], "category": category,
                                 "service_ms_per_step": value,
                                 "share_of_layer_pct": 100 * value / layer_total})
    if totals:
        result["layer_service_ms_per_step"] = math.fsum(totals.values())
    summary["study_measurement"] = result
    write_reports(directory / "runs" / case_id, json.dumps(summary, indent=2, allow_nan=False), rows)
    return result, totals


def run_study(directory, suite, models, precision, routing):
    cases, results, breakdown = {}, [], {}
    with (directory / "latency_breakdown.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=BREAKDOWN_FIELDS)
        writer.writeheader()
        for sweep, model, batch, context, devices in study_points(suite, models):
            for accelerator in ACCELERATORS[suite]:
                key = model, batch, context, accelerator, devices
                if key not in cases:
                    result, totals = run_case(directory, writer, *key, precision, routing)
                    cases[key] = result
                    if result["case_id"]:
                        breakdown[result["case_id"]] = totals
                results.append({"sweep": sweep, **cases[key]})
    return results, breakdown


def format_results(suite, directory, results, precision, routing):
    lines = [
        f"{suite.capitalize()}-device decode study | {precision} | expert routing {routing}",
        f"Results: {directory}",
        "",
        f"{'Sweep':<9} {'Model':<17} {'Accelerator':<11} {'Devices':>7} {'Batch':>5} {'Context':>10}"
        f" {'Status':>14} {'Step (ms)':>11} {'Tokens/s':>12} {'Tokens/J':>10}",
    ]
    for row in results:
        show = row["status"] == "ok"
        values = [display_number(row[name] if show else None)
                  for name in ("decode_step_ms", "decode_tps", "decode_tokens_per_joule")]
        lines.append(f"{row['sweep']:<9} {row['model']:<17} {row['accelerator']:<11} {row['devices']:>7} "
                     f"{row['batch_size']:>5} {row['context_tokens']:>10,} {row['status']:>14} "
                     f"{values[0]:>11} {values[1]:>12} {values[2]:>10}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("suite", choices=tuple(SWEEPS))
    parser.add_argument("--model", choices=MODEL_PROFILES, help="Limit the study to one model")
    parser.add_argument("--precision", choices=PRECISION_PRESETS, default="bf16")
    parser.add_argument("--expert-routing", choices=EXPERT_ROUTING_MODES, default="max-distinct")
    parser.add_argument("--run-name", type=run_name)
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--runs-dir", type=Path, default=Path("results"))
    location.add_argument("--out-dir", type=Path)
    parser.add_argument("--output-format", choices=("text", "json"), default="text")
    args = parser.parse_args()
    try:
        from cascade_simulator.study_plots import write_study_plots
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.exit(2, "Install dependencies with python3 -m pip install -r requirements.txt.\n")
    try:
        started = datetime.now(timezone.utc)
        models = (args.model,) if args.model else tuple(MODEL_PROFILES)
        directory = create_run_directory(started, args.run_name or f"{args.suite}-device", args.runs_dir, args.out_dir)
        results, breakdown = run_study(directory, args.suite, models, args.precision, args.expert_routing)
        summary = {
            "suite": args.suite, "started_at_utc": started.isoformat(), "output_directory": str(directory),
            "precision_preset": args.precision, "expert_routing": args.expert_routing, "prefill": "off",
            "measurement": {"context_replays": REPEATS, "warmup_steps": 1,
                            "context_tokens_include_current_token": True,
                            "throughput": "batch size divided by the interval between the two step completions",
                            "latency_breakdown": "Transformer layer service time per step"},
            "results": results,
        }
        serialized = json.dumps(summary, indent=2, allow_nan=False)
        (directory / "summary.json").write_text(serialized + "\n", encoding="utf-8")
        write_csv(directory / "results.csv", results)
        write_study_plots(directory, models, SWEEPS[args.suite], ACCELERATORS[args.suite], CATEGORIES,
                          results, breakdown)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    print(serialized if args.output_format == "json" else
          format_results(args.suite, directory, results, args.precision, args.expert_routing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
