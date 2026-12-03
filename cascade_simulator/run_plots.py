"""Headless SVG charts for a completed simulation run."""

from collections import defaultdict

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from cascade_simulator.run_reporting import COMPARISON_PHASES, comparison_phases

PHASE_COLORS = {"prefill": "#2563eb", "decode": "#c16612", "end_to_end": "#087e78"}
LAYER_COLORS = {"full": "#2563eb", "full_dense": "#2563eb", "sliding": "#087e78",
                "embedding": "#64748b", "output": "#64748b"}


def bar_label(value):
    if value is None:
        return "N/A"
    if 0 < value < 0.001:
        return f"{value:.3g}"
    return f"{value:,.3f}".rstrip("0").rstrip(".")


def phase_metrics_figure(summary):
    phases = [(key, label, prefix) for key, label, prefix in COMPARISON_PHASES if key in summary]
    figure = Figure(figsize=(11, 3.8), layout="constrained")
    replay = summary.get("timing_mode") == "fixed_context_replay"
    figure.suptitle("Decode completion interval" if replay else "Phase metrics")
    for axis, metric, title in zip(
        figure.subplots(1, 3),
        ("latency_ms", "tokens_per_second", "tokens_per_joule"),
        ("Latency (ms)", "Throughput (tokens/s)", "Energy efficiency (tokens/J)"),
    ):
        values = [summary[key][prefix + metric if metric.startswith("tokens_") else metric]
                  for key, _, prefix in phases]
        tick_labels = ["Prefill\n(prompt)" if key == "prefill" and metric.startswith("tokens_") else label
                       for key, label, _ in phases]
        if metric == "latency_ms" and max(value or 0 for value in values) >= 1000:
            values = [value / 1000 if value is not None else None for value in values]
            title = "Latency (s)"
        bars = axis.bar(tick_labels, [value or 0 for value in values],
                        color=[PHASE_COLORS[key] for key, _, _ in phases], width=0.62)
        axis.bar_label(bars, labels=[bar_label(value) for value in values], padding=4, fontsize=9)
        axis.set_title(title)
        axis.margins(y=0.20)
        axis.ticklabel_format(axis="y", style="plain")
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    return figure


def breakdown_figure(title, phases, aspect, draw):
    figure = Figure(figsize=(aspect[0], aspect[1] * len(phases)), layout="constrained")
    figure.suptitle(title)
    for axis, phase in zip(figure.subplots(len(phases), 1, squeeze=False).flat, phases):
        draw(axis, phase)
    return figure


def operation_figure(rows, phases):
    by_phase = defaultdict(lambda: defaultdict(float))
    for row in rows:
        by_phase[row["phase"]][row["operation"]] += row["latency_ms"]

    def draw(axis, phase):
        operations = sorted(by_phase[phase].items(), key=lambda entry: entry[1], reverse=True)
        total = sum(latency for _, latency in operations)
        shown = operations[:8]
        if len(operations) > 8:
            shown.append(("other", sum(latency for _, latency in operations[8:])))
        labels = [operation.replace("_", " ") for operation, _ in shown]
        shares = [100 * latency / total for _, latency in shown]
        bars = axis.barh(labels, shares, color=PHASE_COLORS[phase])
        axis.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
        axis.invert_yaxis()
        axis.set_title(f"{phase.capitalize()} — {total:,.2f} ms")
        axis.set_xlabel("Share of modeled operation time (%)")
        axis.margins(x=0.15)
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)

    return breakdown_figure("Operation latency breakdown", phases, (9.5, 3.7), draw)


def layer_figure(layers, phases):
    def draw(axis, phase):
        group = [row for row in layers if row["phase"] == phase]
        positions = [index + (row["layer"] == "output_head") for index, row in enumerate(group)]
        axis.bar(positions, [row["latency_ms"] for row in group],
                 color=[LAYER_COLORS[row["layer_type"]] for row in group], width=0.80)
        names = {"embedding": "Embed", "output_head": "Head"}
        ticks = [(position, names.get(row["layer"], str(row["layer"])))
                 for position, row in zip(positions, group)
                 if isinstance(row["layer"], str) or row["layer"] % 4 == 0]
        axis.set_xticks(*zip(*ticks))
        axis.set_title(phase.capitalize())
        axis.set_xlabel("Layer")
        axis.set_ylabel("Latency (ms)")
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        if phase == phases[-1]:
            axis.legend(handles=[
                Patch(color=LAYER_COLORS["full"], label="Full attention"),
                Patch(color=LAYER_COLORS["sliding"], label="Sliding-window attention"),
                Patch(color=LAYER_COLORS["embedding"], label="Embedding / output head"),
            ], loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, fontsize=9)

    return breakdown_figure("Layer latency breakdown", phases, (10.5, 3.1), draw)


def write_plots(directory, summary, rows, layers):
    phases = tuple(dict.fromkeys(row["phase"] for row in rows))
    charts = {"phase_metrics.svg": phase_metrics_figure(summary)}
    if phases:
        charts["operation_breakdown.svg"] = operation_figure(rows, phases)
        charts["layer_breakdown.svg"] = layer_figure(layers, phases)
    if "parallelism_candidates" in summary:
        charts["parallelism_dse.svg"] = parallelism_figure(
            summary["parallelism_candidates"], summary["parallelism"],
            fixed_context=summary.get("timing_mode") == "fixed_context_replay")
    if "amma_parameters" in summary and "decode" in phases:
        charts["amma_rubin_breakdown.svg"] = amma_rubin_figure(rows)
    with rc_context({"svg.fonttype": "none"}):
        for filename, figure in charts.items():
            if summary["status"] == "oom":
                figure.suptitle(f"{figure.get_suptitle()}\nOOM — estimates assume sufficient HBM")
            figure.savefig(directory / filename)


def amma_rubin_figure(rows):
    labels = {
        "amma": "AMMA operations", "rubin": "Rubin operations", "d2d": "AMMA D2D",
        "pcie_p2p": "AMMA PCIe P2P", "pcie_host": "Host-staged PCIe", "nvlink": "Rubin NVLink",
    }
    totals = dict.fromkeys(labels, 0.0)
    for row in rows:
        if row["phase"] != "decode":
            continue
        link_time = 0.0
        for link in ("d2d", "pcie_p2p", "pcie_host", "nvlink"):
            value = row[f"{link}_ms"]
            totals[link] += value
            link_time += value
        if row["executor"] in ("amma", "rubin"):
            totals[row["executor"]] += max(0, row["latency_ms"] - link_time)
    figure = Figure(figsize=(8, 3.4), layout="constrained")
    figure.suptitle("AMMA+Rubin decode latency breakdown")
    axis = figure.subplots()
    bars = axis.barh(list(labels.values()), list(totals.values()), color=PHASE_COLORS["decode"])
    axis.bar_label(bars, fmt="%.3f", padding=4)
    axis.invert_yaxis()
    axis.set_xlabel("Latency (ms)")
    axis.margins(x=.15)
    return figure


def write_comparison_plot(directory, rows):
    phases = comparison_phases(rows)
    figure = Figure(figsize=(11, 2.7 * len(phases)), layout="constrained")
    figure.suptitle("Configuration comparison")
    metrics = (("latency_ms", "Latency (ms)"), ("tokens_per_second", "Tokens/s"),
               ("tokens_per_joule", "Tokens/J"))
    labels = [row.get("configuration") or row["accelerator"] for row in rows]
    for (phase, name, _), axes in zip(phases, figure.subplots(len(phases), 3, squeeze=False)):
        if phase == "decode" and "decode_first_step_ms" in rows[0]:
            name = "Decode completion interval"
        for (metric, title), axis in zip(metrics, axes):
            values = [row[f"{phase}_{metric}"] if row["status"] == "ok" else None for row in rows]
            bars = axis.bar(labels, [value or 0 for value in values], color=PHASE_COLORS[phase])
            axis.bar_label(bars, labels=[bar_label(value) if row["status"] == "ok" else row["status"].upper()
                                         for row, value in zip(rows, values)], fontsize=7, padding=3)
            axis.set_title(f"{name} | {title}", fontsize=9)
            axis.tick_params(axis="x", labelsize=8)
            if len(labels) > 3 or max(map(len, labels)) > 15:
                axis.tick_params(axis="x", labelrotation=30)
            axis.margins(y=.26)
            axis.grid(axis="y", alpha=.22)
            axis.set_axisbelow(True)
    with rc_context({"svg.fonttype": "none"}):
        figure.savefig(directory / "comparison.svg")


DSE_COLORS = {"tp": "#2563eb", "pp": "#c16612", "tp+cp": "#087e78", "tp+pp": "#8561c5"}


def write_dse_plot(directory, results, modes):
    groups = tuple(dict.fromkeys((row["model"], row["expert_routing"]) for row in results))
    length_key = "context_length" if "context_length" in results[0] else "final_seq_len"
    lengths = tuple(dict.fromkeys(row[length_key] for row in results))
    fixed = length_key == "context_length"
    figure = Figure(figsize=(max(5, 3.6 * len(lengths)), 3.0 * len(groups) + .8), layout="constrained")
    measure = "Fixed-context completion interval" if fixed else "Final sequence length"
    throughput_key = "last_step_tps" if fixed else "decode_tps"
    figure.suptitle(f"CASCADE parallelism DSE | {measure}")
    axes = figure.subplots(len(groups), len(lengths), squeeze=False, sharey="row")
    for r, (model, policy) in enumerate(groups):
        for c, length in enumerate(lengths):
            axis = axes[r, c]
            points = [row for row in results if row["model"] == model and row[length_key] == length
                      and row["expert_routing"] == policy]
            batches = [row["batch_size"] for row in points]
            for mode in modes:
                candidates = [next(k for k in row["candidates"] if k["parallelism"] == mode) for row in points]
                values = [k[throughput_key] if k["status"] == "ok" else float("nan") for k in candidates]
                axis.plot(batches, values, marker="o", markersize=4, color=DSE_COLORS[mode], label=mode.upper())
            axis.scatter(batches, [row["decode_tps"] if row["status"] == "ok" else float("nan")
                                   for row in points], marker="*", s=75, color="#111827",
                         zorder=4, label="DSE selected")
            for row in points:
                if row["status"] != "ok":
                    axis.annotate(row["status"].upper(), (row["batch_size"], 0), xytext=(0, 5), textcoords="offset points",
                                  ha="center", fontsize=7, color="#991b1b")
            axis.set_xscale("log", base=2)
            axis.set_xticks(batches, labels=batches)
            axis.set_ylim(bottom=0)
            axis.grid(alpha=.22)
            if r == 0:
                axis.set_title(f"{length:,} cached tokens" if fixed else f"{length:,} tokens")
            if c == 0:
                axis.set_ylabel(f"{model} ({policy})\nDecode tokens/s")
            if r == len(groups)-1:
                axis.set_xlabel("Batch size")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[-1, -1].legend(handles, labels, loc="upper right", fontsize=7, framealpha=.88)
    with rc_context({"svg.fonttype": "none"}):
        figure.savefig(directory / "parallelism_dse.svg")


def parallelism_figure(candidates, selected, *, fixed_context=False):
    figure = Figure(figsize=(7.8, 3.8), layout="constrained")
    axis = figure.subplots()
    figure.suptitle("CASCADE parallelism candidates")
    throughput_key = "last_step_tps" if fixed_context else "decode_tps"
    colors = [DSE_COLORS.get(c["parallelism"], "#256c4c") if c["status"] == "ok" else "#d4d4d4"
              for c in candidates]
    bars = axis.bar([c["parallelism"].upper() for c in candidates],
                    [c[throughput_key] if c["status"] == "ok" else 0 for c in candidates], color=colors)
    labels = [f"{c[throughput_key]:,.1f}" + (" selected" if c["parallelism"] == selected else "")
              if c["status"] == "ok" else c["status"].upper() for c in candidates]
    axis.bar_label(bars, labels=labels, padding=4)
    axis.set_ylabel("Decode tokens/s")
    axis.margins(y=.2)
    return figure
