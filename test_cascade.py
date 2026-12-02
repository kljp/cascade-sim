import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cascade_backend import MODES, Network, mode_layout, pipeline_schedule, placement
from cascade_dse import candidate_rows, sweep
from cascade_sim import CASCADE_CHIPLET, Workload, resolve_model, simulate
from cascade_topology import BRIDGES, CHIPLETS, EDGES, NEIGHBORS, PACKAGE_RING, ring_round, route


class CascadeTests(unittest.TestCase):
    def test_physical_links_and_package_ring(self):
        self.assertEqual(len(EDGES), 20)
        self.assertEqual(sorted(map(len, NEIGHBORS.values())), [2]*8 + [3]*8)
        self.assertEqual(set(PACKAGE_RING), set(CHIPLETS))
        self.assertEqual(BRIDGES, ((5, 6), (7, 11), (10, 9), (8, 4)))
        self.assertEqual(len(ring_round(PACKAGE_RING)), 16)
        self.assertGreater(len(route(1, 2)), 1)  # Physically adjacent across an unwired boundary.
        self.assertEqual(route(5, 6), ((5, 6),))

    def test_pipeline_fills_drains_and_interleaves_iterations(self):
        class ZeroAttention:
            def seconds(self, _slots):
                return 0

        profile = ([1]*4, [0]*4, [0]*4, ZeroAttention())
        schedule = [profile]*4
        edges = [((0, 0, 0), 0)]*4
        total, first, last, busy = pipeline_schedule(schedule, edges, 2, 4, 1, None)
        self.assertEqual((total, first, last), (11, 7, 4))
        self.assertEqual(busy, [8]*4)

    def test_precision_presets_take_priority(self):
        args = dict(stored_precision="fp8", compute_precision="fp8", kv_cache_stored_precision="fp8",
                    kv_cache_compute_precision="fp8")
        bf16 = resolve_model("gpt-oss-120b", "bf16", **args).precision_report()
        original = resolve_model("gpt-oss-120b", "original", **args).precision_report()
        implicit = resolve_model("gpt-oss-120b").precision_report()
        self.assertEqual(bf16, implicit)
        self.assertEqual(bf16["stored_precision"], "bf16")
        self.assertEqual(original["stored_precision_by_component"]["routed_experts"], "mxfp4")
        for config in (bf16, original):
            for key in ("compute_precision", "kv_cache_stored_precision", "kv_cache_compute_precision"):
                self.assertEqual(config[key], "bf16")
        self.assertEqual(resolve_model("gpt-oss-120b", **args).compute_precision, "fp8")

    def test_tp_kv_replication_and_pp_microbatches(self):
        for model_id, factor in (("gpt-oss-120b", 2), ("qwen3-30b-a3b", 4), ("glm-4.5-air", 2)):
            model = resolve_model(model_id)
            for mode in MODES:
                layout = mode_layout(mode, model, 8)
                if mode == "tp+pp":
                    self.assertEqual(layout[2], (2, 2, 2, 2))
                _, prompt = placement(model, CASCADE_CHIPLET, Network(), layout, 8, 131, 133)
                self.assertEqual(sum(prompt.values()),
                                 model.cache_bytes(8, 131) * (factor if mode == "tp" else 1))

    def test_dse_only_selects_fastest_feasible_candidate(self):
        points = sweep(("glm-4.5-air",), "bf16", "max-distinct",
                       batch_sizes=(1, 32), final_lengths=(12_500, 100_000))
        rows = list(candidate_rows(points))
        self.assertEqual(len(rows), 16)
        for point in points:
            feasible = [c for c in point["candidates"] if c["status"] == "ok"]
            self.assertEqual(set(c["parallelism"] for c in point["candidates"]), set(MODES))
            if feasible:
                self.assertAlmostEqual(point["decode_latency_ms"],
                                       min(c["decode_latency_ms"] for c in feasible))
            else:
                self.assertIsNone(point["selected_parallelism"])
        self.assertEqual(points[-1]["status"], "oom")

    def test_original_precision_accounts_for_dequantization(self):
        work = Workload(1024, 1030, 8)
        bf16, _ = simulate(work, accelerator="cascade")
        packed, rows = simulate(work, accelerator="cascade", precision="original")
        self.assertEqual(len(packed["parallelism_candidates"]), 4)
        self.assertGreater(packed["decode"]["latency_ms"], bf16["decode"]["latency_ms"])
        self.assertTrue(all(stage["weight_dequantization_simd_ms"] == 0
                            for c in bf16["parallelism_candidates"] for stage in c["stages"]))
        self.assertTrue(any(r["weight_dequantization_simd_ms"] > 0 for r in rows))
        self.assertGreater(packed["kv_handoff"]["pcie_ms"], 0)
        winner = min([c for c in packed["parallelism_candidates"] if c["status"] == "ok"],
                     key=lambda c: c["decode_latency_ms"])
        self.assertEqual(packed["parallelism"], winner["parallelism"])

    def test_tensor_rates_follow_projection_and_kv_compute_precision(self):
        workload = Workload(128, 134, 8)
        for compute, kv, decode_rate, decode_kv_rate, prefill_rate, prefill_kv_rate in (
            ("fp8", "fp4", 44, 88, 17_500, 35_000),
            ("fp4", "fp8", 88, 44, 35_000, 17_500),
        ):
            with self.subTest(compute=compute, kv=kv):
                result, rows = simulate(workload, stored_precision="fp8", compute_precision=compute,
                                        kv_cache_stored_precision="fp8", kv_cache_compute_precision=kv)
                self.assertEqual(result["accelerator"], "cascade")
                self.assertEqual(result["gpu_parameters"]["tensor_tflops"], decode_rate)
                self.assertEqual(result["gpu_parameters"]["kv_cache_tensor_tflops"], decode_kv_rate)
                for phase, projection_rate, attention_rate in (
                    ("prefill", prefill_rate, prefill_kv_rate), ("decode", decode_rate, decode_kv_rate),
                ):
                    for operation, rate in (("qkv_projection", projection_rate), ("gqa_attention", attention_rate)):
                        row = next(r for r in rows if r["phase"] == phase and r["operation"] == operation)
                        self.assertAlmostEqual(row["tensor_ms"], row["tensor_flops"] / (rate * 1e9))
                self.assertTrue(all(r["weight_dequantization_simd_ms"] == 0 for r in rows))

    def test_cascade_cli_writes_candidate_and_stage_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-S", "cascade_sim.py",
                       "--input-seq-len", "128", "--final-seq-len", "133", "--batch-size", "8",
                       "--runs-dir", directory]
            result = json.loads(subprocess.check_output(command, text=True))
            self.assertEqual(result["accelerator"], "cascade")
            self.assertIsNone(result["run"]["name"])
            output = Path(result["run"]["output_directory"])
            self.assertRegex(output.name, r"^\d{8}T\d{6}\.\d{6}Z$")
            with (output / "parallelism_candidates.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual([r["parallelism"] for r in rows if r["selected"] == "True"],
                             [result["parallelism"]])
            self.assertTrue((output / "cascade_stages.csv").is_file())
            self.assertEqual(result["precision"]["preset"], "bf16")


if __name__ == "__main__":
    unittest.main()
