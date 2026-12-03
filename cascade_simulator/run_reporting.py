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


COMPARISON_PHASES = (("prefill", "Prefill", ""), ("decode", "Decode", ""),
                     ("end_to_end", "End-to-end", "generated_"))
COMPARISON_METRICS = ("latency_ms", "tokens_per_second", "tokens_per_joule", "energy_j")


def comparison_rows(reports):
    rows = []
    phases = tuple(spec for spec in COMPARISON_PHASES if spec[0] == "decode"
                   or any(spec[0] in report for report in reports.values()))
    fixed_context = any(report.get("timing_mode") == "fixed_context_replay" for report in reports.values())
    for configuration, report in reports.items():
        row = {"configuration": configuration, "accelerator": report["accelerator"], "status": report["status"],
               "parallelism": report.get("parallelism"), "chiplets": report.get("package_parameters", {}).get("chiplets"),
               "reason": report.get("reason"), "output_directory": report["run"]["output_directory"]}
        system = report.get("system", {})
        row.update(devices=system.get("devices"), interconnect=system.get("interconnect"),
                   device_parallelism=system.get("parallelism"), package_modes=system.get("package_modes"),
                   amma_devices=system.get("amma_devices"), rubin_devices=system.get("rubin_devices"))
        precision = report.get("precision", {})
        for field in ("stored_precision", "compute_precision", "kv_cache_stored_precision", "kv_cache_compute_precision"):
            row[field] = precision.get(field)
        for phase, _, prefix in phases:
            values = report.get(phase, {})
            for metric in COMPARISON_METRICS:
                key = prefix + metric if metric.startswith("tokens_") else metric
                row[f"{phase}_{metric}"] = values.get(key)
        if fixed_context:
            row["decode_first_step_ms"] = report.get("decode", {}).get("first_step_ms")
        rows.append(row)
    return rows


def comparison_phases(rows):
    return tuple(spec for spec in COMPARISON_PHASES if f"{spec[0]}_latency_ms" in rows[0])


def format_comparison(report):
    rows = report["comparison"]
    model = next((case["model"] for case in report["cases"].values() if "model" in case),
                 report["config"]["common"].get("model", "gpt-oss-120b"))
    workload = report["workload"]
    width = max(15, max(len(row["configuration"]) for row in rows) + 2)
    fixed_context = "decode_first_step_ms" in rows[0]
    lengths = (f"Cached context: {workload['context_length']:,}"
               if "context_length" in workload else
               f"Prompt: {workload['input_seq_len']:,} | Final length: {workload['final_seq_len']:,}")
    lines = [f"{model} | Configuration comparison",
             f"Run: {report['run']['id']} | Results: {report['run']['output_directory']}",
             f"{lengths} | Batch: {workload['batch_size']:,}"]
    for phase, label, _ in comparison_phases(rows):
        if fixed_context and phase == "decode":
            label = "Decode completion interval"
        first_step_header = f"{'First (ms)':>14}" if fixed_context and phase == "decode" else ""
        lines.extend(("", label,
                      f"{'Configuration':<{width}}{'Status':<14}{'Latency (ms)':>16}{'Tokens/s':>16}"
                      f"{'Tokens/J':>14}{first_step_header}"))
        for row in rows:
            values = [display_number(row[f"{phase}_{metric}"]) for metric in COMPARISON_METRICS[:3]]
            first_step = f"{display_number(row['decode_first_step_ms']):>14}" if first_step_header else ""
            lines.append(f"{row['configuration']:<{width}}{row['status'].upper():<14}"
                         f"{values[0]:>16}{values[1]:>16}{values[2]:>14}{first_step}")
    lines.append("")
    for row in rows:
        name = row["configuration"]
        if row["chiplets"]:
            mode = (row["parallelism"] or "none").upper()
            lines.append(f"{name}: {row['devices'] or 1} package(s), {row['chiplets']} chiplets per package | "
                         f"Selected parallelism: {mode}")
            if row.get("package_modes"):
                lines.append(f"{name}: Package modes: {', '.join(mode.upper() for mode in row['package_modes'])}")
        if row["interconnect"]:
            lines.append(f"{name}: {row['device_parallelism'].upper()} across {row['devices']} devices | "
                         f"Interconnect: {row['interconnect'].upper()}")
        if row["amma_devices"]:
            lines.append(f"{name}: {row['amma_devices']} AMMA package(s), {row['rubin_devices']} Rubin GPU(s)")
        if row["compute_precision"]:
            lines.append(f"{name}: Stored / compute: {row['stored_precision']} / {row['compute_precision']} | "
                         f"KV stored / compute: {row['kv_cache_stored_precision']} / {row['kv_cache_compute_precision']}")
        if row["reason"]:
            lines.append(f"{name}: {row['reason']}")
    if any(row["status"] == "oom" for row in rows):
        lines.append("OOM estimates assume sufficient HBM capacity.")
    return "\n".join(lines)


def format_report(summary):
    run = summary["run"]
    lines = [
        f"{summary['model']} | {summary['gpu_profile']}",
        f"Run: {run['id']}",
        f"Started (UTC): {run['started_at_utc']}",
        f"Output directory: {run['output_directory']}",
        f"SVG plots: {'yes' if run['plots'] else 'no'}",
        f"Status: {summary['status'].upper()}",
        f"Expert routing: {summary['expert_routing']}",
    ]
    if run["name"]:
        lines.insert(2, f"Name: {run['name']}")
    replay = summary.get("timing_mode") == "fixed_context_replay"
    if replay:
        lines.append("Timing: fixed-context decode completion interval with prefill off")
    elif summary.get("timing_mode") == "isolated_decode_step":
        lines.append("Timing: one isolated decode step with prefill off")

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
        ("system", "System"),
        ("gpu_parameters", "GPU parameters"),
        ("model_options", "Model options"),
    ):
        lines.extend(("", heading))
        for key, value in summary[section].items():
            if key == "communication":
                for link, stats in value.items():
                    lines.append(f"  {link}: {display_number(stats['ms'])} ms, {stats['bytes']:,.0f} bytes")
                continue
            lines.append(f"  {key}: {value}")

    if "amma_parameters" in summary:
        lines.extend(("", "AMMA package parameters"))
        for key, value in summary["amma_parameters"].items():
            if key not in ("package_topology", "last_step_attention"):
                lines.append(f"  {key}: {value}")
        for kind, attention in summary["amma_parameters"].get("last_step_attention", {}).items():
            lines.append(f"  Last {kind} attention: {display_number(attention['latency_us'])} us, "
                         f"HBM bound {display_number(attention['hbm_bound_us'])} us, {attention['bottleneck']}-bound")

    if "cascade_attention" in summary:
        lines.extend(("", "CASCADE decode attention"))
        for key, value in summary["cascade_attention"].items():
            lines.append(f"  {key}: {value}")

    if "cascade_gemm_tile" in summary:
        tile = summary["cascade_gemm_tile"]
        lines.extend(("", f"CASCADE GEMM tile M x N x K: {tile['m']} x {tile['n']} x {tile['k']}"))

    if "parallelism_candidates" in summary:
        selected = summary["parallelism"] or "none"
        label = ("Common CASCADE intra-package parallelism" if summary["system"]["decode_devices"] > 1
                 else "Selected CASCADE parallelism")
        lines.extend(("", f"{label}: {selected.upper()}"))
        latency_key = "last_step_ms" if replay else "decode_latency_ms"
        throughput_key = "last_step_tps" if replay else "decode_tps"
        interval_label = "interval" if replay else "decode"
        for candidate in summary["parallelism_candidates"]:
            mode = candidate["parallelism"].upper()
            if candidate.get("reason"):
                lines.append(f"  {mode:<6} UNSUPPORTED: {candidate['reason']}")
            else:
                lines.append(f"  {mode:<6} {candidate['status'].upper():<8} "
                             f"{display_number(candidate[latency_key])} ms {interval_label}, "
                             f"{display_number(candidate[throughput_key])} tokens/s, "
                             f"peak {display_number(candidate['peak_chiplet_gb'])} GB/chiplet")
                if replay:
                    lines.append(f"    First batch: {display_number(candidate['first_step_ms'])} ms")
                if candidate.get("last_full_attention_latency_us") is not None:
                    lines.append(f"    Last full attention: {display_number(candidate['last_full_attention_latency_us'])}"
                                 f" us, leading resource: {candidate['last_full_attention_bottleneck']}")
                if candidate.get("pp_boundary_service_ms"):
                    lines.append(f"    PP boundary: {display_number(candidate['pp_boundary_service_ms'])} ms service, "
                                 f"{display_number(candidate['pp_boundary_exposed_ms'])} ms exposed")
    if summary.get("kv_handoff"):
        lines.append(f"PCIe KV handoff (ms): {display_number(summary['kv_handoff']['latency_ms'])}")
    lines.extend((
        "",
        f"{'Phase':<12}{'Tokens':>12}{'Latency (ms)':>16}{'Tokens/s':>16}"
        f"{'Energy (J)':>16}{'Tokens/J':>14}",
    ))
    for key, label, prefix in COMPARISON_PHASES:
        if key not in summary:
            continue
        phase = summary[key]
        lines.append(
            f"{label:<12}{phase[prefix + 'tokens']:>12,}"
            f"{display_number(phase['latency_ms']):>16}"
            f"{display_number(phase[prefix + 'tokens_per_second']):>16}"
            f"{display_number(phase['energy_j']):>16}"
            f"{display_number(phase[prefix + 'tokens_per_joule']):>14}"
        )
    lines.append("")
    if "prefill" in summary:
        lines.append(f"TTFT (ms): {display_number(summary['prefill']['ttft_ms'])}")
    if replay:
        lines.append(f"First batch latency (ms): {display_number(summary['decode']['first_step_ms'])}")
    lines.append(f"Mean TPOT (ms): {display_number(summary['decode']['mean_tpot_ms'])}")
    memory = summary["memory"]
    if "amma_parameters" in summary:
        for device, label in (("decode_amma", "AMMA GB/chiplet"), ("decode_rubin", "Rubin GB/GPU")):
            capacity = memory[device]
            lines.append(f"Decode peak HBM ({label}): {display_number(capacity['peak_estimate_gb'])}"
                         f" / {capacity['capacity_gb']:g}")
    else:
        units = "GB/chiplet" if "parallelism" in summary else "GB/GPU"
        lines.append(f"Decode peak HBM ({units}): {display_number(memory['peak_estimate_gb'])}"
                     f" / {memory['capacity_gb']:g}")
    if "prefill" in summary:
        memory = summary["memory"]
        lines.append(f"Prefill peak HBM (GB/GPU): {display_number(memory['prefill_peak_estimate_gb'])}"
                     f" / {memory['prefill_capacity_gb']:g}")
    if summary["status"] == "oom":
        phases = ", ".join(summary["memory"]["oom_phases"])
        lines.append(f"OOM in {phases}. HBM shortfall (GB): {display_number(summary['memory']['shortfall_gb'])}")
        lines.append("Reported performance assumes sufficient HBM capacity.")
    return "\n".join(lines)
