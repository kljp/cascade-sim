"""Verify fixed-context studies, extrapolation, and service-time accounting."""

import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cascade_simulator.simulator import Workload, simulate
from decode_study import REPEATS, run_study, study_points


class DecodeStudyTests(unittest.TestCase):
    def test_fixed_context_replay_preserves_kv_length(self):
        isolated = Workload(None, None, 8, 4095, context_repeats=1)
        replay = Workload(None, None, 8, 4095, context_repeats=4)
        self.assertEqual(replay.final_cache_context, isolated.final_cache_context)
        for accelerator in ("cascade", "rubin", "amma+rubin"):
            with self.subTest(accelerator=accelerator):
                devices = (1, 1) if accelerator == "amma+rubin" else 1
                once, once_rows = simulate(isolated, accelerator=accelerator, devices=devices)
                many, many_rows = simulate(replay, accelerator=accelerator, devices=devices)
                self.assertEqual(many["timing_mode"], "fixed_context_replay")
                self.assertEqual(many["decode"]["steps"], 4)
                self.assertAlmostEqual(many["decode"]["first_step_ms"], many["decode"]["last_step_ms"])
                self.assertAlmostEqual(many["decode"]["replay"]["latency_ms"], once["decode"]["latency_ms"] * 4)
                self.assertAlmostEqual(many["decode"]["latency_ms"], once["decode"]["latency_ms"])
                self.assertEqual(sum(row["kv_read_bytes"] for row in many_rows),
                                 4 * sum(row["kv_read_bytes"] for row in once_rows))

    def test_extrapolation_keeps_the_standard_model_limit(self):
        with self.assertRaises(ValueError):
            Workload(None, None, 1, 799_999)
        replay = Workload(None, None, 1, 799_999, context_repeats=4, allow_context_extrapolation=True)
        summary, _ = simulate(replay, accelerator="rubin")
        self.assertTrue(summary["context_extrapolated"])
        self.assertEqual(replay.final_cache_context, 800_000)
        self.assertEqual(replay.decode_contexts, (800_000,) * 4)

    def test_sweep_grid_and_raw_case_cross_references(self):
        models = ("gpt-oss-120b",)
        rows = list(study_points("multi", models))
        self.assertEqual([(devices, context) for sweep, _, _, context, devices in rows if sweep == "weak"],
                         [(1, 100_000), (2, 200_000), (4, 400_000), (8, 800_000)])
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            results, breakdown = run_study(directory, "multi", models, "bf16", "max-distinct")
            self.assertEqual(len(results), 24)
            self.assertEqual(len([r for r in results if r["status"] == "not_applicable"]), 2)
            self.assertTrue(all(r["context_extrapolated"] for r in results if r["context_tokens"] >= 200_000))
            case = next(r for r in results if r["accelerator"] == "cascade" and r["devices"] == 8
                        and r["sweep"] == "strong")
            self.assertGreater(case["pp_feedback_service_ms_per_step"], 0)
            self.assertEqual(case["layer_service_ms_per_step"],
                             math.fsum(breakdown[case["case_id"]].values()))
            raw = directory / "runs" / case["case_id"] / "operation_breakdown.csv"
            self.assertTrue(raw.is_file())
            raw_summary = json.loads(raw.with_name("summary.json").read_text())
            decode = raw_summary["decode"]
            self.assertEqual(decode["steps"], 2)
            self.assertEqual(decode["steps"], REPEATS)
            self.assertAlmostEqual(case["decode_step_ms"], decode["replay"]["latency_ms"] - decode["first_step_ms"])
            self.assertAlmostEqual(case["decode_tps"], 1000 * case["batch_size"] / case["decode_step_ms"])
            selected = next(item for item in raw_summary["parallelism_candidates"]
                            if item["parallelism"] == case["mapping"])
            self.assertEqual(case["pp_feedback_service_ms_per_step"], selected["pp_feedback_service_ms"])
            with (directory / "latency_breakdown.csv").open() as stream:
                categories = [r for r in csv.DictReader(stream)
                              if r["case_id"] == case["case_id"] and r["layer"] == "1"]
            self.assertAlmostEqual(sum(float(r["share_of_layer_pct"]) for r in categories), 100)
