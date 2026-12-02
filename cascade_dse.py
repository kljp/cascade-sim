"""Sweep CASCADE parallelism across models, batch sizes, and final sequence lengths."""

import argparse
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from cascade_attention import AttentionOptions, add_attention_arguments, attention_from_arguments
from cascade_backend import MODES, Network, evaluate
from cascade_sim import (PRECISION_PRESETS, Workload, add_network_arguments, cascade_profile,
                         network_from_arguments, resolve_model, write_csv)
from model_profiles import DEFAULT_EXPERT_ROUTING, EXPERT_ROUTING_MODES, MODEL_PROFILES
from run_reporting import create_run_directory, display_number

BATCH_SIZES = (1, 2, 4, 8, 16, 32)
FINAL_SEQUENCE_LENGTHS = (12_500, 25_000, 50_000, 100_000)
INPUT_SEQUENCE_LENGTH = 1024


def sweep(models, precision, expert_routing=DEFAULT_EXPERT_ROUTING, *, batch_sizes=BATCH_SIZES,
          final_lengths=FINAL_SEQUENCE_LENGTHS, network=Network(), attention_options=AttentionOptions()):
    results = []
    chiplet_count = len(network.topology.chiplets)
    for key in models:
        model = resolve_model(key, precision=precision, expert_routing=expert_routing)
        chip = cascade_profile(model.compute_precision, chiplet_count)
        for final in final_lengths:
            for batch in batch_sizes:
                workload = Workload(INPUT_SEQUENCE_LENGTH, final, batch)
                candidates, best = evaluate(model, workload, chip, network, attention_options=attention_options)
                selected = (best[0]["parallelism"] if best and best[0]["status"] == "ok" else None)
                results.append({
                    "model": model.spec.name, "model_id": key,
                    "precision_preset": precision, "expert_routing": expert_routing,
                    "chiplets": chiplet_count, **asdict(workload),
                    "precision": model.precision_report(),
                    "status": "ok" if selected else "oom" if best else "unsupported",
                    "selected_parallelism": selected,
                    "decode_tps": best[0]["decode_tps"] if selected else None,
                    "decode_latency_ms": best[0]["decode_latency_ms"] if selected else None,
                    "candidates": [{k: v for k, v in row.items() if k not in ("stages", "handoff")}
                                   for row in candidates],
                })
    return results


def candidate_rows(results):
    for point in results:
        context = {k: v for k, v in point.items() if k in
                   ("model", "model_id", "precision_preset", "expert_routing", "input_seq_len",
                    "final_seq_len", "batch_size", "chiplets")}
        for candidate in point["candidates"]:
            yield {**context, **candidate,
                   "selected": candidate["parallelism"] == point["selected_parallelism"]}


def format_sweep(results, directory, precision, routing, attention_options=AttentionOptions()):
    headings = ("Model                  Final length Batch Selected       Decode TPS   Decode ms")
    lines = [
        f"CASCADE parallelism DSE — {len(results)} workloads, {len(MODES)} candidates each",
        f"Chiplets: {results[0]['chiplets']} | Precision: {precision} | Expert routing: {routing} "
        f"| Prompt: {INPUT_SEQUENCE_LENGTH:,}",
        f"Attention: {attention_options.tile_size} KV tokens per tile | "
        f"Array softmax: {attention_options.softmax_tops:g} TOPS/chiplet | "
        f"Tile overlap: {'on' if attention_options.overlap else 'off'}",
        f"Results: {directory}", "", headings,
    ]
    for r in results:
        winner = r["selected_parallelism"] or r["status"].upper()
        lines.append(f"{r['model']:<22} {r['final_seq_len']:>12,} {r['batch_size']:>5} "
                     f"{winner:<12} {display_number(r['decode_tps']):>12} "
                     f"{display_number(r['decode_latency_ms']):>11}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PROFILES, help="Run one model (default: all three)")
    parser.add_argument("--precision", choices=PRECISION_PRESETS, default="bf16")
    parser.add_argument("--expert-routing", choices=EXPERT_ROUTING_MODES, default=DEFAULT_EXPERT_ROUTING,
                        help="Distinct experts per token group (default: %(default)s under uniform routing)")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--runs-dir", type=Path, default=Path("results"))
    location.add_argument("--out-dir", type=Path)
    parser.add_argument("--output-format", choices=("text", "json"), default="text")
    add_network_arguments(parser)
    add_attention_arguments(parser)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    try:
        from run_plots import write_dse_plot
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.exit(2, "Install dependencies with python3 -m pip install -r requirements.txt.\n")
    try:
        models = (args.model,) if args.model else tuple(MODEL_PROFILES)
        network = network_from_arguments(args)
        chiplet_count = len(network.topology.chiplets)
        attention_options = attention_from_arguments(args)
        points = sweep(models, args.precision, args.expert_routing, network=network,
                       attention_options=attention_options)
        directory = create_run_directory(started, "cascade-dse", args.runs_dir, args.out_dir)
        try:
            report = {
                "started_at_utc": started.isoformat(),
                "output_directory": str(directory),
                "precision_preset": args.precision,
                "expert_routing": args.expert_routing,
                "input_seq_len": INPUT_SEQUENCE_LENGTH,
                "final_sequence_lengths": FINAL_SEQUENCE_LENGTHS,
                "batch_sizes": BATCH_SIZES, "modes": MODES,
                "chiplets": chiplet_count, "network": network.report(),
                "chiplet": asdict(cascade_profile("bf16", chiplet_count)),
                "cascade_attention": attention_options.report(cascade_profile("bf16", chiplet_count)),
                "selection_metric": "minimum full decode latency among feasible candidates",
                "results": points,
            }
            data = json.dumps(report, indent=2, allow_nan=False)
            (directory / "dse_summary.json").write_text(data + "\n", encoding="utf-8")
            attention_config = {f"attention_{key}": value for key, value in asdict(attention_options).items()}
            write_csv(directory / "dse_results.csv", [
                {**attention_config, **row} for row in candidate_rows(points)
            ])
            write_dse_plot(directory, points, MODES)
        except Exception:
            shutil.rmtree(directory)
            raise
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    print(data if args.output_format == "json" else
          format_sweep(points, directory, args.precision, args.expert_routing, attention_options))


if __name__ == "__main__":
    main()
