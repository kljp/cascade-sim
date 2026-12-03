"""Run and plot a comparison of named simulator configurations."""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from cascade_simulator.backends.amma_backend import ACCELERATOR as AMMA_RUBIN, D2D_OPTIONS, device_counts
from cascade_simulator.cascade_attention import ATTENTION_OPTIONS
from cascade_simulator.cascade_gemm import GEMM_OPTIONS
from cascade_simulator.simulator import (CASCADE_NETWORK_OPTIONS, RUBIN_NETWORK_OPTIONS, UNSUPPORTED_CONFIGURATION_EXIT,
                         Workload, write_csv)
from cascade_simulator.run_reporting import comparison_rows, create_run_directory, format_comparison, run_name

SIMULATOR = Path(__file__).with_name("cascade_sim.py").resolve()
WORKLOAD_OPTIONS = ("input-seq-len", "final-seq-len", "batch-size", "context-length")
RESERVED_OPTIONS = {"out-dir", "runs-dir", "run-name", "output-format", "help", "gpu"}


def cli_arguments(options):
    arguments = []
    for key, value in options.items():
        if not re.fullmatch(r"[a-z][a-z0-9-]*", key) or key in RESERVED_OPTIONS:
            raise ValueError(f"Invalid or reserved simulator option: {key}")
        if value is None or value is False:
            continue
        arguments.append(f"--{key}")
        if value is True:
            continue
        values = value if isinstance(value, list) else [value]
        if not values or any(type(item) not in (str, int, float) or str(item).startswith("--")
                             for item in values):
            raise ValueError(f"Invalid value for simulator option {key}")
        arguments.extend(map(str, values))
    return arguments


def load_cases(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"common", "cases"}:
        raise ValueError("Comparison configuration must contain common and cases objects")
    common, cases = config["common"], config["cases"]
    if not isinstance(common, dict):
        raise ValueError("common must be an object")
    comparison_workload(common)
    if "accelerator" in common:
        raise ValueError("Set accelerator in each named case")
    if not isinstance(cases, dict) or len(cases) < 2:
        raise ValueError("Provide at least two named cases")
    if len({name.casefold() for name in cases}) != len(cases):
        raise ValueError("Case names must be distinct, ignoring case")

    commands = {}
    for name, options in cases.items():
        run_name(name)
        if not isinstance(options, dict) or not isinstance(options.get("accelerator"), str):
            raise ValueError(f"Case {name} must specify one accelerator")
        if options.keys() & {"model", *WORKLOAD_OPTIONS}:
            raise ValueError(f"Set the model and workload only in common (case {name})")
        accelerator = options["accelerator"].lower()
        effective_devices = options.get("devices", common.get("devices"))
        multi_rubin = accelerator == "rubin" and effective_devices not in (None, 1, "1")
        if accelerator == AMMA_RUBIN and effective_devices is not None:
            try:
                multi_rubin = device_counts(effective_devices, accelerator)[1] > 1
            except ValueError:
                pass  # Let the case report its own invalid device counts.
        inherited = {key: value for key, value in common.items()
                     if (accelerator == "cascade" or key not in (*CASCADE_NETWORK_OPTIONS, *ATTENTION_OPTIONS,
                                                                 *GEMM_OPTIONS))
                     and (accelerator == AMMA_RUBIN or key not in D2D_OPTIONS)
                     and (multi_rubin or key not in RUBIN_NETWORK_OPTIONS)}
        commands[name] = (accelerator, cli_arguments({**inherited, **options}))
    return config, commands


def comparison_workload(common):
    fixed = common.get("context-length") is not None
    required = ("context-length", "batch-size") if fixed else WORKLOAD_OPTIONS[:3]
    if any(type(common.get(key)) is not int for key in required):
        raise ValueError(f"common must specify integer {', '.join(required)}")
    return Workload(*(common.get(key) for key in WORKLOAD_OPTIONS))


def run_case(name, accelerator, arguments, directory):
    target = directory / name
    summary_file = target / "summary.json"
    command = [sys.executable, str(SIMULATOR), *arguments, "--run-name", name, "--out-dir", str(target)]
    try:
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace")
        if result.returncode == 0:
            return json.loads(summary_file.read_text(encoding="utf-8"))
        status = "unsupported" if result.returncode == UNSUPPORTED_CONFIGURATION_EXIT else "error"
        reason = result.stderr.strip() or f"Simulator exited with code {result.returncode}"
    except (OSError, ValueError) as error:
        status, reason = "error", str(error)
    summary = {"accelerator": accelerator, "status": status, "reason": reason,
               "run": {"id": name, "name": name, "output_directory": str(target)}}
    target.mkdir(exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="JSON file with common flags and named cases")
    source.add_argument("--replot", type=Path, metavar="RUN_DIR", help="Redraw comparison.svg from saved results")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--runs-dir", type=Path, default=Path("results"))
    location.add_argument("--out-dir", type=Path, help="Use an exact new comparison directory")
    parser.add_argument("--run-name", type=run_name, default="comparison")
    parser.add_argument("--output-format", choices=("json", "text"), default="text")
    args = parser.parse_args()

    try:
        from cascade_simulator.run_plots import write_comparison_plot
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.exit(2, "Install dependencies with python3 -m pip install -r requirements.txt.\n")

    try:
        if args.replot is not None:
            saved = json.loads((args.replot / "comparison.json").read_text(encoding="utf-8"))
            write_comparison_plot(args.replot, saved["comparison"])
            print(args.replot / "comparison.svg")
            return 0

        config, commands = load_cases(args.config)
        started = datetime.now(timezone.utc)
        directory = create_run_directory(started, args.run_name, args.runs_dir, args.out_dir)
        reports = {name: run_case(name, accelerator, arguments, directory)
                   for name, (accelerator, arguments) in commands.items()}
        rows = comparison_rows(reports)
        common = config["common"]
        report = {
            "run": {"id": directory.name, "name": args.run_name, "started_at_utc": started.isoformat(),
                    "output_directory": str(directory), "plots": True},
            "workload": comparison_workload(common).report(),
            "comparison": rows, "cases": reports, "config": config,
        }
        serialized = json.dumps(report, indent=2, allow_nan=False)
        (directory / "comparison.json").write_text(serialized + "\n", encoding="utf-8")
        write_csv(directory / "comparison.csv", rows)
        write_comparison_plot(directory, rows)
    except (OSError, ValueError, KeyError, argparse.ArgumentTypeError) as error:
        parser.exit(2, f"{error}\n")

    print(format_comparison(report) if args.output_format == "text" else serialized)
    return 1 if any(row["status"] == "error" for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
