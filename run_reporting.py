"""Run directory naming and terminal reports."""

import argparse
import re
from itertools import count


def run_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError(
            "Use 1–64 letters, digits, hyphens or underscores, starting with a letter or digit"
        )
    return value


def create_run_directory(started_at, name, parent, exact_directory=None):
    if exact_directory is not None:
        try:
            exact_directory.mkdir(parents=True)
        except FileExistsError as error:
            raise ValueError(f"Output directory already exists: {exact_directory}. "
                             "Use --runs-dir for multiple runs in the same parent.") from error
        return exact_directory

    parent.mkdir(parents=True, exist_ok=True)
    timestamp = started_at.strftime("%Y%m%dT%H%M%S.%fZ")
    base = f"{timestamp}_{name}" if name else timestamp
    for index in count(1):
        directory = parent / (base if index == 1 else f"{base}_{index}")
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory


def display_number(value):
    return "N/A" if value is None else f"{value:,.3f}"


def format_report(summary):
    run = summary["run"]
    lines = [
        f"{summary['model']} | {summary['gpu_profile']}",
        f"Run: {run['id']}",
        f"Started (UTC): {run['started_at_utc']}",
        f"Output directory: {run['output_directory']}",
        f"SVG plots: {'yes' if run['plots'] else 'no'}",
        f"Status: {summary['status'].upper()}",
    ]
    if run["name"]:
        lines.insert(2, f"Name: {run['name']}")

    precision = summary["precision"]
    lines.extend((
        "",
        "Precision",
        f"  preset: {precision.get('preset', 'custom')}",
        f"  stored_precision: {precision['stored_precision']}",
        f"  compute_precision: {precision['compute_precision']}",
        f"  activation_precision: {precision['activation_precision']}",
        f"  kv_cache_stored_precision: {precision['kv_cache_stored_precision']}",
        f"  kv_cache_compute_precision: {precision['kv_cache_compute_precision']}",
    ))
    for component, storage in precision["stored_precision_by_component"].items():
        lines.append(f"  {component}: {storage}")

    for section, heading in (
        ("workload", "Workload"),
        ("gpu_parameters", "GPU parameters"),
        ("model_options", "Model options"),
    ):
        lines.extend(("", heading))
        for key, value in summary[section].items():
            lines.append(f"  {key}: {value}")

    if "parallelism_candidates" in summary:
        selected = summary["parallelism"] or "none"
        lines.extend(("", f"Selected CASCADE parallelism: {selected.upper()}"))
        for candidate in summary["parallelism_candidates"]:
            o = candidate
            lines.append(f"  {o['parallelism'].upper():<6} {o['status'].upper():<8} "
                         f"{display_number(o['decode_tps'])} tokens/s, "
                         f"peak {display_number(o['peak_chiplet_gb'])} GB/chiplet")
        if summary["kv_handoff"]:
            lines.append(f"  PCIe KV handoff (ms): {display_number(summary['kv_handoff']['latency_ms'])}")
    lines.extend((
        "",
        f"{'Phase':<12}{'Tokens':>12}{'Latency (ms)':>16}{'Tokens/s':>16}"
        f"{'Energy (J)':>16}{'Tokens/J':>14}",
    ))
    for key, label, prefix in (
        ("prefill", "Prefill", ""),
        ("decode", "Decode", ""),
        ("end_to_end", "End-to-end", "generated_"),
    ):
        phase = summary[key]
        lines.append(
            f"{label:<12}{phase[prefix + 'tokens']:>12,}"
            f"{display_number(phase['latency_ms']):>16}"
            f"{display_number(phase[prefix + 'tokens_per_second']):>16}"
            f"{display_number(phase['energy_j']):>16}"
            f"{display_number(phase[prefix + 'tokens_per_joule']):>14}"
        )
    lines.extend((
        "",
        f"TTFT (ms): {display_number(summary['prefill']['ttft_ms'])}",
        f"Mean TPOT (ms): {display_number(summary['decode']['mean_tpot_ms'])}",
        f"Peak HBM ({'GB/chiplet' if 'parallelism' in summary else 'GB'}): "
        f"{display_number(summary['memory']['peak_estimate_gb'])}"
        f" / {summary['memory']['capacity_gb']:g}",
    ))
    if summary["status"] == "oom":
        phases = ", ".join(summary["memory"]["oom_phases"])
        lines.append(f"OOM in {phases}. HBM shortfall (GB): {display_number(summary['memory']['shortfall_gb'])}")
        lines.append("Reported performance assumes sufficient HBM capacity.")
    return "\n".join(lines)
