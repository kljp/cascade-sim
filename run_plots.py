"""Headless SVG charts for a completed simulation run."""

from collections import defaultdict

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Patch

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
    groups = ("prefill", "decode", "end_to_end")
    labels = ("Prefill", "Decode", "End-to-end")
    figure = Figure(figsize=(11, 3.8), layout="constrained")
    figure.suptitle("Phase metrics")
    for axis, metric, title in zip(
        figure.subplots(1, 3),
        ("latency_ms", "tokens_per_second", "tokens_per_joule"),
        ("Latency (ms)", "Throughput (tokens/s)", "Energy efficiency (tokens/J)"),
    ):
        end_to_end_metric = "generated_" + metric if metric.startswith("tokens_") else metric
        values = [summary["prefill"][metric], summary["decode"][metric],
                  summary["end_to_end"][end_to_end_metric]]
        tick_labels = labels
        if metric == "latency_ms" and values[-1] >= 1000:
            values = [value / 1000 for value in values]
            title = "Latency (s)"
        if metric.startswith("tokens_"):
            tick_labels = ("Prefill\n(prompt)", "Decode", "End-to-end")
        bars = axis.bar(tick_labels, [value or 0 for value in values],
                        color=[PHASE_COLORS[phase] for phase in groups], width=0.62)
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
        axis.set_xlabel("Share of phase latency (%)")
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
    phases = ("prefill", "decode") if summary["decode"]["steps"] else ("prefill",)
    charts = {
        "phase_metrics.svg": phase_metrics_figure(summary),
        "operation_breakdown.svg": operation_figure(rows, phases),
        "layer_breakdown.svg": layer_figure(layers, phases),
    }
    with rc_context({"svg.fonttype": "none"}):
        for filename, figure in charts.items():
            if summary["status"] == "oom":
                figure.suptitle(f"{figure.get_suptitle()}\nOOM — estimates assume sufficient HBM")
            figure.savefig(directory / filename)
