"""Draw the decode study's performance and normalized service-time charts."""

import math
from collections import defaultdict

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter

from cascade_simulator.model_profiles import MODEL_PROFILES

LABELS = {"cascade": "CASCADE", "rubin": "Rubin", "amma+rubin": "AMMA+Rubin"}
COLORS = {"cascade": "#196ca3", "rubin": "#ae5628", "amma+rubin": "#28796b"}
MARKERS = {"cascade": "o", "rubin": "s", "amma+rubin": "^"}
HATCHES = {"cascade": "", "rubin": "//", "amma+rubin": ".."}
STACK_COLORS = ("#d4dce6", "#5a9ab4", "#3459a1", "#8a63a7", "#ae5632", "#e6b052", "#4b967d", "#949494")
SWEEP_LABELS = {
    "batch": ("Batch-size sensitivity", "Batch size"),
    "context": ("Context-length sensitivity", "Context tokens"),
    "strong": ("Strong scaling", "Decode devices"),
    "weak": ("Weak scaling", "Decode devices and context"),
}
STATUS = {"oom": "OOM", "unsupported": "N/S", "not_applicable": "N/A"}


def tick_label(sweep, row):
    if sweep == "batch":
        return str(row["batch_size"])
    context = f"{row['context_tokens'] / 1000:g}K"
    if sweep == "context":
        return context
    devices = str(row["devices"])
    return f"{devices}\n{context}" if sweep == "weak" else devices


def study_axes(models, sweeps, title, ylabel, height):
    figure = Figure(figsize=(4.25 * len(models), height), layout="constrained")
    figure.suptitle(title, fontsize=15, fontweight="bold")
    axes = figure.subplots(len(sweeps), len(models), squeeze=False)
    for col, model in enumerate(models):
        for index, sweep in enumerate(sweeps):
            axis = axes[index, col]
            label, units = SWEEP_LABELS[sweep]
            axis.set_title(f"{MODEL_PROFILES[model].name}\n{label}", fontsize=10)
            axis.set_xlabel(units)
            if col == 0:
                axis.set_ylabel(ylabel)
            axis.tick_params(axis="x", labelsize=8)
            axis.yaxis.grid(alpha=.22)
            axis.set_axisbelow(True)
            axis.spines[["right", "top"]].set_visible(False)
    return figure, axes


def status_label(axis, x, index, status, color):
    axis.annotate(STATUS.get(status, status.upper()), (x, 0), xytext=(0, 5 + index * 10),
                  textcoords="offset points", ha="center", va="bottom", fontsize=7, color=color)


def performance_figure(groups, models, sweeps, accelerators, metric, title, units):
    figure, axes = study_axes(models, sweeps, title, units, 6.2)
    for col, model in enumerate(models):
        for row, sweep in enumerate(sweeps):
            axis = axes[row, col]
            points = groups[sweep, model]
            labels = [tick_label(sweep, point) for point in points[accelerators[0]]]
            xs = range(len(labels))
            for index, accelerator in enumerate(accelerators):
                values = points[accelerator]
                axis.plot(xs, [point[metric] if point["status"] == "ok" else math.nan for point in values],
                          color=COLORS[accelerator], marker=MARKERS[accelerator], lw=1.7, markersize=4)
                for x, point in zip(xs, values):
                    if point["status"] != "ok":
                        status_label(axis, x, index, point["status"], COLORS[accelerator])
            axis.set_xticks(list(xs), labels)
            axis.set_ylim(bottom=0)
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,g}"))
    figure.legend(handles=[Line2D([], [], color=COLORS[key], marker=MARKERS[key], label=LABELS[key])
                           for key in accelerators], loc="lower center", ncol=len(accelerators),
                  frameon=False, fontsize=9)
    figure.get_layout_engine().set(rect=(0, .055, 1, .945))
    return figure


def breakdown_figure(groups, models, sweeps, accelerators, categories, breakdown):
    title = "Decode layer service time by operation"
    figure, axes = study_axes(models, sweeps, title, "Share of layer service time (%)", 6.4)
    colors = dict(zip(categories, STACK_COLORS))
    width = .8 / len(accelerators)
    for col, model in enumerate(models):
        for row, sweep in enumerate(sweeps):
            axis = axes[row, col]
            points = groups[sweep, model]
            labels = [tick_label(sweep, point) for point in points[accelerators[0]]]
            for index, accelerator in enumerate(accelerators):
                offset = (index - (len(accelerators) - 1) / 2) * width
                for x, item in enumerate(points[accelerator]):
                    if item["status"] != "ok":
                        status_label(axis, x + offset, 0, item["status"], COLORS[accelerator])
                        continue
                    totals = breakdown[item["case_id"]]
                    total = math.fsum(totals.values())
                    bottom = 0.0
                    for category in categories:
                        share = 100 * totals[category] / total
                        if share:
                            axis.bar(x + offset, share, width=width, bottom=bottom, color=colors[category],
                                     hatch=HATCHES[accelerator], edgecolor="#303244", linewidth=.25)
                            bottom += share
            axis.set_xticks(range(len(labels)), labels)
            axis.set_ylim(0, 100)
            axis.set_yticks([0, 25, 50, 75, 100])
    keys = [Patch(facecolor=colors[name], label=name) for name in categories]
    keys += [Patch(facecolor="white", edgecolor="#303244", hatch=HATCHES[key], label=LABELS[key])
             for key in accelerators]
    figure.legend(handles=keys, loc="lower center", ncol=3 if len(models) == 1 else 6,
                  frameon=False, fontsize=8)
    bottom = .145 if len(models) == 1 else .095
    figure.get_layout_engine().set(rect=(0, bottom, 1, 1-bottom))
    return figure


def write_study_plots(directory, models, sweeps, accelerators, categories, results, breakdown):
    groups = defaultdict(lambda: defaultdict(list))
    for row in results:
        groups[row["sweep"], row["model"]][row["accelerator"]].append(row)
    charts = {
        "throughput.svg": performance_figure(groups, models, sweeps, accelerators,
                                             "decode_tps", "Decode throughput", "Tokens/s"),
        "energy_efficiency.svg": performance_figure(groups, models, sweeps, accelerators,
                                                    "decode_tokens_per_joule", "Decode energy efficiency", "Tokens/J"),
        "latency_breakdown.svg": breakdown_figure(groups, models, sweeps, accelerators, categories, breakdown),
    }
    with rc_context({"svg.fonttype": "none"}):
        for name, figure in charts.items():
            figure.savefig(directory / name)
