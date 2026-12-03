import csv
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from cascade_simulator.cascade_attention import AttentionOptions, SRAM_PER_PE, Service, Timeline
from cascade_simulator.backends.cascade_backend import (MODES, BoundaryTransfer, Network, Shard, boundary_sends, boundary_transfer,
                             mode_layout, pipeline_paths, pipeline_schedule, placement, schedule_transfer)
from cascade_dse import candidate_rows, sweep
from cascade_simulator.cascade_gemm import GemmTile, routed_row_counts
from cascade_simulator.simulator import CASCADE_CHIPLET, UnsupportedPartitionError, Workload, resolve_model, simulate
from cascade_simulator.backends.cascade_topology import BRIDGES, CHIPLETS, EDGES, NEIGHBORS, PACKAGE_RING, package_topology, ring_round, route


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
        forward = (((0, 1),), ((1, 2),), ((2, 3),))
        feedback = ((3, 0),)
        transfers = [(tuple(((path[0], 0),) for path in forward), ((feedback[0], 0),))] * 4
        total, first, last, busy = pipeline_schedule(schedule, transfers, 2, 4, 1, None)
        self.assertEqual((total, first, last), (11, 7, 4))
        self.assertEqual(busy, [8]*4)

    def test_pipeline_boundary_cost_can_be_hidden(self):
        class ZeroAttention:
            def seconds(self, _slots):
                return 0

        profile = ([2, 10], [0, 0], [0, 0], ZeroAttention())
        boundary = BoundaryTransfer(((-1, (((0, 1), 1),)),))
        transfers = [((boundary,), ())] * 2
        actual, _, _, _ = pipeline_schedule([profile] * 2, transfers, 1, 2, 1, None)
        baseline, _, _, _ = pipeline_schedule([profile] * 2, transfers, 1, 2, 1, None,
                                               include_boundaries=False)
        self.assertEqual((actual, baseline), (23, 22))

        net = Network()
        stages = net.topology.clusters
        first = pipeline_paths(stages, net)[0][0]
        sends = boundary_sends(first, stages[1], net)
        self.assertEqual(len(sends), len(stages[1]))
        self.assertEqual({path[-1][1] for _, path in sends}, set(stages[1]))
        physical = boundary_transfer(sends, 46_080, CASCADE_CHIPLET, net)
        self.assertGreater(physical.service(), 46_080 / net.d2d_bw + net.startup)

    def test_tp16_all_reduce_adds_fixed_latency_per_ring_round(self):
        bandwidth_only, _ = Network(hop_ns=0).reduce(PACKAGE_RING, 8192)
        with_startup, _ = Network().reduce(PACKAGE_RING, 8192)
        self.assertAlmostEqual((with_startup - bandwidth_only) * 1e9, 30 * 15)

    def test_expanded_package_scales_resources_and_routes_pipeline_feedback(self):
        topology = package_topology(36)
        network = Network(hosts=(topology.chiplet(1, 1), topology.chiplet(6, 6)), topology=topology)
        summary, _ = simulate(Workload(128, 134, 32), cascade_network=network)
        package = summary["package_parameters"]
        self.assertEqual((package["chiplets"], package["tensor_tflops"], package["hbm_tbps"],
                          package["hbm_gb"], package["decode_power_w"]), (36, 792, 99, 864, 2367))
        self.assertNotIn("prefill", summary)
        self.assertEqual(len(topology.edges), 48)
        self.assertLessEqual(max(map(len, topology.neighbors.values())), 3)
        self.assertEqual(summary["cascade_network"]["hosts"], [(1, 1), (6, 6)])
        candidates = {c["parallelism"]: c for c in summary["parallelism_candidates"]}
        pp = candidates["tp+pp"]
        self.assertEqual(pp["pp_degree"], 9)
        self.assertEqual(sum(pp["microbatch_sizes"]), 32)
        self.assertEqual(pp["pipeline_hops"], [1] * 8)
        self.assertGreaterEqual(pp["feedback_hops"], 4)
        self.assertEqual(candidates["tp"]["status"], "unsupported")

    def test_shared_link_allows_transfers_before_a_future_reservation(self):
        link = (1, 2)
        calendar = {link: []}
        for ready, finished in ((10, 12), (3, 5), (9, 14)):
            self.assertEqual(schedule_transfer(ready, ((link, 2),), {}, calendar), finished)
        self.assertEqual(calendar[link], [(3, 5), (10, 12), (12, 14)])

    def test_multi_package_cascade_routes_pcie_and_charges_power(self):
        workload = Workload(128, 135, 8)
        summary, _ = simulate(workload, devices=2, prefill=True)
        slower, _ = simulate(workload, devices=2, cascade_network=Network(pcie_gbps=64), prefill=True)
        self.assertEqual(summary["prefill"], slower["prefill"])
        self.assertEqual(summary["prefill"]["power_w"], 2300)
        self.assertEqual(summary["decode"]["power_w"], 2104)
        self.assertEqual(summary["memory"]["decode_system_capacity_gb"], 768)
        self.assertEqual(summary["system"]["interconnect"], "pcie")
        self.assertEqual(summary["system"]["hop_ns"], 1500)
        self.assertEqual(summary["cascade_network"]["hop_ns"], 15)
        self.assertEqual(summary["system"]["pp_degree"], 2)
        candidates = {row["parallelism"]: row for row in summary["parallelism_candidates"]}
        self.assertEqual(set(candidates), set(MODES))
        self.assertEqual([stage["device"] for stage in candidates["tp+pp"]["stages"]], [1]*4+[2]*4)
        self.assertEqual([stage["cp_degree"] for stage in candidates["tp+cp"]["stages"]], [2, 2])
        self.assertEqual(candidates["tp+cp"]["pp_degree"], 2)
        for row in candidates.values():
            self.assertEqual(row["package_modes"], [row["parallelism"]] * 2)
            if row["status"] == "ok":
                self.assertEqual(row["pcie_bytes"], 8 * (6 * 2880 * 2 + 5 * 4))
        chosen = min((r for r in candidates.values() if r["status"] == "ok"), key=lambda r: r["decode_latency_ms"])
        self.assertEqual(summary["system"]["package_modes"], chosen["package_modes"])
        self.assertEqual(summary["decode"]["latency_ms"], chosen["decode_latency_ms"])
        self.assertGreater(slower["decode"]["latency_ms"], summary["decode"]["latency_ms"])

    def test_multi_package_cascade_selects_one_common_mode(self):
        workload = Workload(None, None, 2, 12_500, context_repeats=1)
        summary, rows = simulate(workload, devices=2, expert_routing="max-distinct")
        self.assertEqual(summary["parallelism"], "tp+cp")
        self.assertEqual(summary["system"]["package_modes"], ["tp+cp", "tp+cp"])
        candidates = summary["parallelism_candidates"]
        self.assertEqual([row["parallelism"] for row in candidates], list(MODES))
        winner = min((row for row in candidates if row["status"] == "ok"), key=lambda row: row["decode_latency_ms"])
        self.assertEqual(winner["parallelism"], summary["parallelism"])
        self.assertEqual([(s["layer_start"], s["layer_end"]) for s in winner["stages"]], [(1, 18), (19, 36)])
        self.assertEqual([s["package_mode"] for s in winner["stages"]], ["tp+cp", "tp+cp"])
        attention = {row["layer"]: row for row in rows if row["operation"] == "gqa_attention"
                     and row["layer_type"] == "full"}
        before = next(row for layer, row in attention.items() if layer <= 18)
        after = next(row for layer, row in attention.items() if layer > 18)
        self.assertEqual(before["kv_read_bytes"], 2 * 256 * 6_251)
        self.assertEqual(after["kv_read_bytes"], 2 * 256 * 6_251)

    def test_multi_package_dse_reports_unsupported_pp_and_oom(self):
        summary, _ = simulate(Workload(None, None, 8, 25_000), devices=3, gpu_overrides={"hbm_gb": 1})
        self.assertEqual(summary["status"], "oom")
        self.assertIsNone(summary["parallelism"])
        self.assertIsNone(summary["system"]["package_modes"])
        self.assertEqual(summary["system"]["estimated_package_modes"], [summary["estimated_parallelism"]] * 3)
        pp = next(row for row in summary["parallelism_candidates"] if row["parallelism"] == "pp")
        self.assertEqual(pp["status"], "unsupported")
        self.assertEqual(pp["package_modes"], ["pp"] * 3)

    def test_rubin_tp_shards_kv_and_times_decode_collectives(self):
        workload = Workload(128, 135, 8)
        one, _ = simulate(workload, accelerator="rubin", prefill=True)
        two, rows = simulate(workload, accelerator="rubin", devices=2, prefill=True)
        slower, _ = simulate(workload, accelerator="rubin", devices=2, nvlink_gbps=900, prefill=True)
        self.assertEqual(two["memory"]["final_kv_cache_gb"], one["memory"]["final_kv_cache_gb"] / 2)
        self.assertEqual(two["memory"]["system_capacity_gb"], 576)
        self.assertEqual(two["system"]["bandwidth_gbps_per_direction"], 1800)
        self.assertEqual(two["system"]["hop_ns"], 900)
        self.assertEqual(two["prefill"], one["prefill"])
        self.assertEqual(two["prefill"], slower["prefill"])
        self.assertEqual(two["decode"]["power_w"], 4600)
        for row in rows:
            if row["operation"].startswith("nvlink_"):
                self.assertEqual(row["phase"], "decode")
                rounds = 1 if row["operation"] == "nvlink_token_all_gather" else 2
                self.assertAlmostEqual(row["nvlink_ms"], row["nvlink_bytes"] / 1.8e9 + rounds * row["calls"] * .0009)
        self.assertGreater(two["system"]["nvlink_decode_ms"], 0)
        self.assertGreater(slower["decode"]["latency_ms"], two["decode"]["latency_ms"])
        settings = {"accelerator": "rubin", "model_name": "qwen3-30b-a3b"}
        four, _ = simulate(workload, devices=4, **settings)
        eight, _ = simulate(workload, devices=8, **settings)
        self.assertEqual(eight["memory"]["kv_head_replication"], 2)
        self.assertEqual(eight["memory"]["final_kv_cache_gb"], four["memory"]["final_kv_cache_gb"])
        with self.assertRaises(UnsupportedPartitionError):
            simulate(workload, accelerator="rubin", devices=3)

    def test_single_run_rejects_multiple_accelerators_and_inapplicable_options(self):
        command = [sys.executable, "-S", "cascade_sim.py", "--input-seq-len", "128",
                   "--final-seq-len", "134", "--batch-size", "2"]
        with tempfile.TemporaryDirectory() as directory:
            for args, message in (
                (["--accelerator", "cascade", "rubin"], "unrecognized arguments"),
                (["--accelerator", "cascade", "--gpu", "rubin"], "Specify one --accelerator"),
                (["--accelerator", "rubin", "--chiplets", "16"], "CASCADE-only options"),
                (["--chiplets", "10"], "positive multiple of 4"),
            ):
                invalid = subprocess.run(command + args + ["--runs-dir", directory], capture_output=True, text=True)
                self.assertEqual(invalid.returncode, 2)
                self.assertIn(message, invalid.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_comparison_runs_named_configurations_and_replots_saved_results(self):
        config = {
            "common": {"input-seq-len": 128, "final-seq-len": 134, "batch-size": 2,
                       "d2d-gbps": 100, "precision": "bf16"},
            "cases": {
                "cascade-8": {"accelerator": "cascade", "chiplets": 8},
                "cascade-16": {"accelerator": "cascade"},
                "rubin-fp8": {"accelerator": "rubin", "precision": None, "compute-precision": "fp8"},
                "h100-fp4": {"accelerator": "h100", "precision": None, "compute-precision": "fp4"},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "config.json"
            source.write_text(json.dumps(config), encoding="utf-8")
            output = root / "comparison"
            command = [sys.executable, "compare.py", "--config", str(source), "--out-dir", str(output),
                       "--output-format", "json"]
            result = json.loads(subprocess.check_output(command, text=True))
            self.assertEqual([r["status"] for r in result["comparison"]], ["oom", "ok", "ok", "unsupported"])
            self.assertEqual([r["configuration"] for r in result["comparison"]], list(config["cases"]))
            self.assertEqual(result["cases"]["cascade-8"]["package_parameters"]["chiplets"], 8)
            self.assertEqual(result["cases"]["cascade-16"]["cascade_network"]["d2d_gbps"], 100)
            self.assertTrue(all(summary["expert_routing"] == "expected" for summary in result["cases"].values()
                                if summary["status"] in ("ok", "oom")))
            self.assertEqual(result["cases"]["rubin-fp8"]["precision"]["compute_precision"], "fp8")
            self.assertIsNone(result["comparison"][-1]["decode_latency_ms"])
            self.assertNotIn("prefill_latency_ms", result["comparison"][0])
            self.assertTrue((output / "cascade-16" / "parallelism_candidates.csv").exists())
            self.assertTrue((output / "rubin-fp8" / "operation_breakdown.csv").exists())
            self.assertEqual(json.loads((output / "comparison.json").read_text()), result)
            with (output / "comparison.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual([row["configuration"] for row in csv.DictReader(stream)], list(config["cases"]))
            graph = output / "comparison.svg"
            self.assertIn("cascade-16", graph.read_text(encoding="utf-8"))
            graph.unlink()
            subprocess.check_output([sys.executable, "compare.py", "--replot", str(output)], text=True)
            self.assertTrue(graph.is_file())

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

    def test_microbatches_follow_total_pp_degree(self):
        model = resolve_model("glm-4.5-air")
        for mode, devices, batch, expected in (
            ("tp+cp", 1, 8, (8,)),
            ("tp+pp", 1, 1, (1,)),
            ("tp+pp", 1, 2, (1, 1)),
            ("tp+pp", 1, 3, (1, 1, 1)),
            ("tp+pp", 1, 10, (3, 3, 2, 2)),
            ("pp", 1, 3, (1, 1, 1)),
            ("tp", 8, 8, (1,) * 8),
            ("tp+cp", 8, 8, (1,) * 8),
            ("tp+cp", 8, 32, (4,) * 8),
            ("tp+pp", 8, 32, (1,) * 32),
        ):
            with self.subTest(mode=mode, devices=devices, batch=batch):
                _, _, microbatches, _ = mode_layout(mode, model, batch, devices=devices)
                self.assertEqual(microbatches, expected)

    def test_dse_sweeps_context_by_default_and_accepts_final_lengths(self):
        args = (("glm-4.5-air",), "bf16", "expected")
        contexts = list(candidate_rows(sweep(*args, batch_sizes=(1,))))
        self.assertEqual({row["context_length"] for row in contexts}, {12_500, 25_000, 50_000, 100_000})
        self.assertTrue(all("final_seq_len" not in row for row in contexts))
        with patch("cascade_dse.FINAL_SEQUENCE_LENGTHS", (1028, 1030)):
            generation = list(candidate_rows(sweep(*args, batch_sizes=(1,), fixed_context=False)))
        self.assertEqual({row["final_seq_len"] for row in generation}, {1028, 1030})
        self.assertTrue(all(row["input_seq_len"] == 1024 and "context_length" not in row for row in generation))

    def test_dse_only_selects_fastest_feasible_candidate(self):
        with patch("cascade_dse.FINAL_SEQUENCE_LENGTHS", (100_000,)):
            points = sweep(("glm-4.5-air",), "bf16", batch_sizes=(1, 32))
        rows = list(candidate_rows(points))
        self.assertEqual(len(rows), 16)
        self.assertEqual({r["expert_routing"] for r in rows}, {"expected", "max-distinct"})
        self.assertEqual({r["context_length"] for r in rows}, {100_000})
        self.assertEqual({r["context_repeats"] for r in rows}, {2})
        for point in points:
            feasible = [c for c in point["candidates"] if c["status"] == "ok"]
            self.assertEqual(set(c["parallelism"] for c in point["candidates"]), set(MODES))
            if feasible:
                self.assertAlmostEqual(point["decode_latency_ms"],
                                       min(c["last_step_ms"] for c in feasible))
            else:
                self.assertIsNone(point["selected_parallelism"])
        self.assertEqual(points[-1]["status"], "oom")

    def test_fixed_context_dse_ranks_by_completion_interval(self):
        with patch("cascade_dse.FINAL_SEQUENCE_LENGTHS", (25_000,)):
            (point,) = sweep(("gpt-oss-120b",), "bf16", "max-distinct", batch_sizes=(32,))
        candidates = {c["parallelism"]: c for c in point["candidates"]}
        tp_cp, tp_pp = candidates["tp+cp"], candidates["tp+pp"]
        self.assertGreater(tp_pp["first_step_ms"], tp_cp["first_step_ms"])
        self.assertLess(tp_pp["last_step_ms"], tp_cp["last_step_ms"])
        self.assertEqual(point["selected_parallelism"], "tp+pp")
        self.assertEqual(point["first_step_ms"], tp_pp["first_step_ms"])
        self.assertAlmostEqual(point["decode_tps"], 32_000 / tp_pp["last_step_ms"])
        report, _ = simulate(Workload(None, None, 32, 25_000), expert_routing="max-distinct")
        self.assertEqual(report["parallelism"], point["selected_parallelism"])
        self.assertAlmostEqual(report["decode"]["latency_ms"], point["decode_latency_ms"])
        self.assertAlmostEqual(report["decode"]["tokens_per_second"], point["decode_tps"])

    def test_gemm_tiles_charge_weight_and_activation_rereads(self):
        model = resolve_model("gpt-oss-120b")
        net = Network()
        args = (model, CASCADE_CHIPLET, net, net.topology.clusters[0], 1, 32)

        def projection(tile):
            return Shard(*args, gemm_tile=tile).project("qkv_projection", 32, 128, 128, "attention")

        default = projection(GemmTile())
        wide_m = projection(GemmTile(m=32))
        narrow_n = projection(GemmTile(n=32))
        narrow_k = projection(GemmTile(k=32))
        self.assertEqual(default.work.weight_bytes, 2 * wide_m.work.weight_bytes)
        self.assertGreater(narrow_n.work.activation_bytes, default.work.activation_bytes)
        self.assertEqual(default.work, narrow_k.work)
        self.assertLess(narrow_k.seconds, default.seconds)

        expected = routed_row_counts(32, 128, 4, "expected")
        self.assertAlmostEqual(sum(count * tokens for tokens, count in expected), 128)
        self.assertEqual(routed_row_counts(32, 128, 4, "max-distinct"), ((1, 128),))

    def test_original_precision_accounts_for_dequantization(self):
        work = Workload(1024, 1030, 8)
        bf16, _ = simulate(work, accelerator="cascade")
        packed, rows = simulate(work, accelerator="cascade", precision="original", prefill=True)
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
                                        kv_cache_stored_precision="fp8", kv_cache_compute_precision=kv, prefill=True)
                self.assertEqual(result["accelerator"], "cascade")
                self.assertEqual(result["gpu_parameters"]["tensor_tflops"], decode_rate)
                self.assertEqual(result["gpu_parameters"]["kv_cache_tensor_tflops"], decode_kv_rate)
                for phase, projection_rate, attention_rate in (
                    ("prefill", prefill_rate, prefill_kv_rate), ("decode", decode_rate, decode_kv_rate),
                ):
                    for operation, rate in (("qkv_projection", projection_rate), ("gqa_attention", attention_rate)):
                        row = next(r for r in rows if r["phase"] == phase and r["operation"] == operation)
                        self.assertAlmostEqual(row["tensor_ms"] - row["attention_softmax_ms"],
                                               row["tensor_flops"] / (rate * 1e9))
                self.assertTrue(all(r["weight_dequantization_simd_ms"] == 0 for r in rows))

    def test_attention_array_softmax_and_gqa_kv_reuse(self):
        model = resolve_model("gpt-oss-120b")
        network, chip = Network(), CASCADE_CHIPLET
        attention = {}
        for mode in ("tp", "tp+cp", "tp+pp"):
            groups, cp, batches, _ = mode_layout(mode, model, 32)
            attention[mode] = Shard(model, chip, network, groups[0], cp, batches[0]).attention()
        tp, cp, pp = (attention[mode] for mode in ("tp", "tp+cp", "tp+pp"))
        full = tp.service(256)
        self.assertEqual(tp.service(128).update, 0)
        self.assertGreater(full.update, 0)
        self.assertAlmostEqual(full.softmax, 32 * 4 * 256 * 11 / 11e12, places=13)
        self.assertAlmostEqual(full.kv_read, pp.service(256).kv_read * 2, places=13)
        self.assertAlmostEqual(cp.service(128).kv_read, pp.service(256).kv_read, places=13)
        self.assertEqual(cp.service(128).normalize, 0)
        self.assertLess(tp.peak_sram_bytes_per_pe, SRAM_PER_PE)
        self.assertEqual(full.bottleneck, "hbm")

    def test_attention_overlap_preserves_work_and_handles_tail_and_local_merge(self):
        model = resolve_model("gpt-oss-120b")
        network, chip = Network(), CASCADE_CHIPLET
        group, cp, batches, _ = mode_layout("tp", model, 1)
        options = AttentionOptions()
        args = (model, chip, network, group[0], cp, batches[0])
        overlap = Shard(*args, options).attention()
        serial = Shard(*args, replace(options, overlap=False)).attention()
        slow = Shard(*args, replace(options, softmax_tops=1)).attention()
        self.assertEqual(overlap.service(1).local_merge, 0)
        for slots in (128, 257, 8192):
            service = overlap.service(slots)
            self.assertEqual(service, serial.service(slots))
            self.assertGreater(service.local_merge, 0)
            self.assertAlmostEqual(service.kv_read, slots * 256 / 2.75e12, places=13)
            self.assertAlmostEqual(serial.seconds(slots), service.hbm + service.vector + service.tensor, places=13)
            self.assertGreaterEqual(overlap.seconds(slots) + 1e-15, max(service.hbm, service.vector, service.tensor))
        self.assertLess(overlap.seconds(8192), serial.seconds(8192))
        self.assertGreater(slow.seconds(8192), overlap.seconds(8192))

    def test_attention_waits_for_kv_and_alternating_buffers(self):
        tile = Service(kv_read=7, qk=3, softmax=2, av=4, update=6)
        first = Timeline().advance(tile, overlap=True)
        second = first.advance(tile, overlap=True)
        third = second.advance(tile, overlap=True)
        self.assertEqual((first.read_end, second.read_end, third.read_end), (7, 14, 23))
        self.assertEqual((first.update_end, second.update_end, third.update_end), (22, 31, 40))

    def test_cascade_cli_writes_candidate_and_stage_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-S", "cascade_sim.py",
                       "--input-seq-len", "128", "--final-seq-len", "133", "--batch-size", "8",
                       "--runs-dir", directory]
            result = json.loads(subprocess.check_output(command, text=True))
            self.assertEqual(result["accelerator"], "cascade")
            self.assertEqual(result["cascade_attention"]["model"], "fusemax-inspired")
            self.assertEqual(result["cascade_attention"]["softmax_tops"], 11)
            self.assertIsNone(result["run"]["name"])
            output = Path(result["run"]["output_directory"])
            self.assertRegex(output.name, r"^\d{8}T\d{6}\.\d{6}Z$")
            with (output / "parallelism_candidates.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual([r["parallelism"] for r in rows if r["selected"] == "True"],
                             [result["parallelism"]])
            self.assertTrue((output / "cascade_stages.csv").is_file())
            with (output / "operation_breakdown.csv").open(newline="") as stream:
                gqa = next(row for row in csv.DictReader(stream) if row["operation"] == "gqa_attention")
            self.assertGreater(float(gqa["attention_softmax_ms"]), 0)
            self.assertGreater(float(gqa["attention_kv_read_ms"]), 0)
            self.assertEqual(result["precision"]["preset"], "bf16")


if __name__ == "__main__":
    unittest.main()
