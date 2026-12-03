"""Sweep CASCADE parallelism across models, batch sizes, and routing policies."""

import argparse
import json
import shutil
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from cascade_simulator.cascade_attention import AttentionOptions, add_attention_arguments, attention_from_arguments
from cascade_simulator.backends.cascade_backend import MODES, Network, evaluate
from cascade_simulator.cascade_gemm import GemmTile, add_gemm_arguments, gemm_from_arguments
from cascade_simulator.simulator import (PRECISION_PRESETS, Workload, add_network_arguments, cascade_profile,
                         network_from_arguments, resolve_model, write_csv)
from cascade_simulator.model_profiles import EXPERT_ROUTING_MODES, MODEL_PROFILES
from cascade_simulator.run_reporting import create_run_directory, display_number

BATCH_SIZES = (1, 2, 4, 8, 16, 32)
FINAL_SEQUENCE_LENGTHS = (12_500, 25_000, 50_000, 100_000)
INPUT_SEQUENCE_LENGTH = 1024
CONTEXT_REPEATS = 2


def sweep(models, precision, expert_routing="both", *, batch_sizes=BATCH_SIZES,
          fixed_context=True, network=Network(),
          attention_options=AttentionOptions(), gemm_tile=GemmTile()):
    results = []
    chiplet_count = len(network.topology.chiplets)
    policies = EXPERT_ROUTING_MODES if expert_routing == "both" else (expert_routing,)
    latency_key = "last_step_ms" if fixed_context else "decode_latency_ms"
    throughput_key = "last_step_tps" if fixed_context else "decode_tps"
    for key in models:
        model_by_policy = {policy: resolve_model(key, precision=precision, expert_routing=policy)
                           for policy in policies}
        spec = MODEL_PROFILES[key]
        chip = cascade_profile(model_by_policy[policies[0]].compute_precision, chiplet_count)
        for length in FINAL_SEQUENCE_LENGTHS:
            for batch in batch_sizes:
                workload = (Workload(None, None, batch, context_length=length, context_repeats=CONTEXT_REPEATS)
                            if fixed_context else
                            Workload(INPUT_SEQUENCE_LENGTH, length, batch))
                if (workload.final_cache_context if fixed_context else length) > spec.max_context:
                    raise ValueError(f"{spec.name} supports up to {spec.max_context:,} context tokens")
                for policy, model in model_by_policy.items():
                    candidates, best = evaluate(model, workload, chip, network, attention_options=attention_options,
                                                gemm_tile=gemm_tile)
                    winner = best[0] if best and best[0]["status"] == "ok" else None
                    results.append({
                        "model": spec.name, "model_id": key,
                        "precision_preset": precision, "expert_routing": policy,
                        "chiplets": chiplet_count, **workload.report(),
                        "precision": model.precision_report(),
                        "status": "ok" if winner else "oom" if best else "unsupported",
                        "selected_parallelism": winner["parallelism"] if winner else None,
                        "decode_tps": winner[throughput_key] if winner else None,
                        "decode_latency_ms": winner[latency_key] if winner else None,
                        "first_step_ms": winner["first_step_ms"] if winner else None,
                        "candidates": [{k: v for k, v in row.items() if k not in ("stages", "handoff")}
                                       for row in candidates],
                    })
    return results


def candidate_rows(results):
    for point in results:
        context = {k: v for k, v in point.items() if k in
                   ("model", "model_id", "precision_preset", "expert_routing", "input_seq_len",
                    "final_seq_len", "context_length", "context_repeats", "batch_size", "chiplets")}
        for candidate in point["candidates"]:
            yield {**context, **candidate,
                   "selected": candidate["parallelism"] == point["selected_parallelism"]}


def format_sweep(results, directory, precision, routing, attention_options=AttentionOptions(), gemm_tile=GemmTile()):
    policies = tuple(dict.fromkeys(row["expert_routing"] for row in results))
    length_key = "context_length" if "context_length" in results[0] else "final_seq_len"
    fixed = length_key == "context_length"
    groups = defaultdict(list)
    for row in results:
        groups[row["model"], row[length_key], row["batch_size"]].append(row)
    length_label = "Cached context" if fixed else "Final length"
    header = f"{'Model':<22} {length_label:>14} {'Batch':>5}"
    timing_columns = f"{'Interval ms':>11} {'First ms':>10}" if fixed else f"{'Total ms':>11}"
    columns = "".join(f" | {name:<13} {'TPS':>10} {timing_columns}" for name in policies)
    lines = [
        f"CASCADE parallelism DSE — {len(results)} workloads, {len(MODES)} candidates each",
        f"Chiplets: {results[0]['chiplets']} | Precision: {precision} | Expert routing: {routing}",
        "Timing: completion interval between two steps at the same context" if fixed
        else f"Prompt: {INPUT_SEQUENCE_LENGTH:,}",
        f"Attention: {attention_options.tile_size} KV tokens per tile | "
        f"Array softmax: {attention_options.softmax_tops:g} TOPS/chiplet | "
        f"Tile overlap: {'on' if attention_options.overlap else 'off'}",
        f"GEMM tile M x N x K: {gemm_tile.m} x {gemm_tile.n} x {gemm_tile.k}",
        f"Results: {directory}", "", header + columns,
    ]
    for (model, length, batch), points in groups.items():
        choices = "".join(
            f" | {r['selected_parallelism'] or r['status'].upper():<13} "
            f"{display_number(r['decode_tps']):>10} {display_number(r['decode_latency_ms']):>11}"
            + (f" {display_number(r['first_step_ms']):>10}" if fixed else "") for r in points)
        lines.append(f"{model:<22} {length:>14,} {batch:>5}" + choices)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PROFILES, help="Run one model (default: all three)")
    parser.add_argument("--precision", choices=PRECISION_PRESETS, default="bf16")
    parser.add_argument("--expert-routing", choices=("both", *EXPERT_ROUTING_MODES), default="both",
                        help="Expert routing policies to sweep (default: both)")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--context-length", dest="fixed_context", action="store_true",
                        help="Measure the interval between two steps at each preset cached context (default)")
    timing.add_argument("--final-seq-len", dest="fixed_context", action="store_false",
                        help="Measure all decode steps up to each preset final sequence length")
    parser.set_defaults(fixed_context=True)
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--runs-dir", type=Path, default=Path("results"))
    location.add_argument("--out-dir", type=Path)
    parser.add_argument("--output-format", choices=("text", "json"), default="text")
    add_network_arguments(parser)
    add_attention_arguments(parser)
    add_gemm_arguments(parser)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    try:
        from cascade_simulator.run_plots import write_dse_plot
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.exit(2, "Install dependencies with python3 -m pip install -r requirements.txt.\n")
    try:
        models = (args.model,) if args.model else tuple(MODEL_PROFILES)
        network = network_from_arguments(args)
        chiplet_count = len(network.topology.chiplets)
        attention_options = attention_from_arguments(args)
        gemm_tile = gemm_from_arguments(args)
        points = sweep(models, args.precision, args.expert_routing, network=network,
                       attention_options=attention_options, gemm_tile=gemm_tile, fixed_context=args.fixed_context)
        directory = create_run_directory(started, "cascade-dse", args.runs_dir, args.out_dir)
        try:
            report = {
                "started_at_utc": started.isoformat(),
                "output_directory": str(directory),
                "precision_preset": args.precision,
                "expert_routing": args.expert_routing,
                "expert_routing_modes": tuple(dict.fromkeys(r["expert_routing"] for r in points)),
                **({"context_lengths": FINAL_SEQUENCE_LENGTHS, "context_repeats": CONTEXT_REPEATS, "prefill": "off"}
                   if args.fixed_context else {"input_seq_len": INPUT_SEQUENCE_LENGTH,
                                               "final_sequence_lengths": FINAL_SEQUENCE_LENGTHS}),
                "batch_sizes": BATCH_SIZES, "modes": MODES,
                "chiplets": chiplet_count, "network": network.report(),
                "chiplet": asdict(cascade_profile("bf16", chiplet_count)),
                "cascade_attention": attention_options.report(cascade_profile("bf16", chiplet_count)),
                "cascade_gemm_tile": gemm_tile.report(),
                "selection_metric": ("minimum fixed-context completion interval among feasible candidates"
                                     if args.fixed_context else
                                     "minimum full decode latency among feasible candidates"),
                "results": points,
            }
            data = json.dumps(report, indent=2, allow_nan=False)
            (directory / "dse_summary.json").write_text(data + "\n", encoding="utf-8")
            attention_config = {f"attention_{key}": value for key, value in asdict(attention_options).items()}
            gemm_config = {f"gemm_tile_{key}": value for key, value in asdict(gemm_tile).items()}
            write_csv(directory / "dse_results.csv", [
                {**attention_config, **gemm_config, **row} for row in candidate_rows(points)
            ])
            write_dse_plot(directory, points, MODES)
        except Exception:
            shutil.rmtree(directory)
            raise
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    print(data if args.output_format == "json" else
          format_sweep(points, directory, args.precision, args.expert_routing, attention_options, gemm_tile))


if __name__ == "__main__":
    main()
