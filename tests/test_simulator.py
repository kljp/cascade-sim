import json
import math
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import cascade_sim as sim
import gpt_oss as model
from cascade_simulator.model_profiles import GPT_OSS, Model
from cascade_simulator.run_reporting import create_run_directory


class ModelTests(unittest.TestCase):
    def test_checkpoint_storage_matches_openai_index(self):
        self.assertEqual(model.weight_bytes(), 65_248_815_744)
        self.assertEqual(model.LAYERS[:2], ("sliding", "full"))
        self.assertEqual(model.LAYERS.count("sliding"), 18)
        self.assertAlmostEqual(model.expected_active_experts(1), 4)
        self.assertLess(model.expected_active_experts(32), 128)
        self.assertAlmostEqual(model.expected_active_experts(2048), 128)

    def test_prefill_attention_counts_only_visible_keys(self):
        batch, past, end, tile = 2, 123, 259, 64
        for kind in ("full", "sliding"):
            window = model.WINDOW if kind == "sliding" else end
            visible = [set(range(max(0, q + 1 - window), q + 1)) for q in range(past, end)]
            work = model.prefill_attention(batch, past, end, kind, tile)
            pairs = sum(map(len, visible)) * batch
            slots = sum(len(set.union(*visible[i:i+tile])) for i in range(0, len(visible), tile))
            self.assertEqual(work.tensor_flops, 4 * model.Q * pairs)
            self.assertEqual(work.kv_read_bytes, slots * batch * model.KV * model.BF16)

    def test_decode_aggregate_matches_explicit_steps(self):
        gpu = replace(sim.GPU(), hbm_tbps=400, launch_us=3)
        batch, first, steps = 3, 2, 135
        for kind in ("full", "sliding"):
            costs, bytes_read = [], 0
            for context in range(first, first + steps):
                slots = min(model.WINDOW, context) if kind == "sliding" else context
                work = model.attention(batch, batch * slots, batch * slots)
                costs.append(gpu.cost(work))
                bytes_read += work.kv_read_bytes
            tally, start_s, end_s = sim.decode_attention(batch, first, steps, kind, gpu)
            compute_calls = sum(cost.compute_s >= cost.hbm_s for cost in costs)
            self.assertGreater(compute_calls, 0)
            self.assertLess(compute_calls, steps)
            self.assertEqual(tally.compute_bound_calls, compute_calls)
            self.assertEqual(tally.kv_read_bytes, bytes_read)
            self.assertAlmostEqual(tally.latency_ms, sum(cost.roofline_s for cost in costs) * 1000 + 0.003 * steps)
            self.assertAlmostEqual(start_s, costs[0].roofline_s)
            self.assertAlmostEqual(end_s, costs[-1].roofline_s)

    def test_phase_token_count_and_one_token_boundaries(self):
        batch, prompt = 3, 128
        for generated in (0, 1, 2, 3):
            summary, rows = sim.simulate(sim.Workload(prompt, prompt + generated, batch), prefill=True)
            self.assertEqual(summary["prefill"]["tokens"], batch * prompt)
            self.assertEqual(summary["decode"]["steps"], max(0, generated - 1))
            self.assertEqual(summary["end_to_end"]["generated_tokens"], batch * generated)
            if generated == 0:
                self.assertIsNone(summary["prefill"]["ttft_ms"])
                self.assertFalse(any(row["operation"] == "lm_head" for row in rows))
            if generated <= 1:
                self.assertIsNone(summary["decode"]["mean_tpot_ms"])
            if generated == 2:
                self.assertAlmostEqual(summary["decode"]["mean_tpot_ms"], summary["decode"]["first_step_ms"])

    def test_overlap_savings_and_phase_totals(self):
        workload = sim.Workload(8192, 9000, 8)
        baseline, serial = sim.simulate(workload, accelerator="rubin", prefill=True)
        overlap, rows = sim.simulate(workload, accelerator="rubin", prefill=True,
                                     options=sim.Options(overlap_prefill_kv_write=True))
        savings = overlap["prefill"]["overlap_saved_ms"]
        self.assertGreater(savings, 0)
        self.assertAlmostEqual(baseline["prefill"]["latency_ms"] - overlap["prefill"]["latency_ms"], savings)
        self.assertEqual(baseline["decode"], overlap["decode"])
        for before, after in zip(serial, rows, strict=True):
            self.assertEqual(before["hbm_bytes"], after["hbm_bytes"])
            if after["overlap_saved_ms"]:
                self.assertEqual((after["phase"], after["layer_type"], after["operation"]),
                                 ("prefill", "full", "kv_cache_write"))
        for phase in ("prefill", "decode"):
            total = math.fsum(row["latency_ms"] for row in rows if row["phase"] == phase)
            self.assertAlmostEqual(overlap[phase]["latency_ms"], total)
            self.assertAlmostEqual(overlap[phase]["tokens_per_joule"],
                                   overlap[phase]["tokens_per_second"] / overlap[phase]["power_w"])
            self.assertEqual(len({row["layer"] for row in rows if row["phase"] == phase}), 38)
        with tempfile.TemporaryDirectory() as output:
            sim.write_reports(Path(output), "{}", rows)
            self.assertEqual(len((Path(output) / "layer_breakdown.csv").read_text().splitlines()), 77)

    def test_capacity_counts_written_tokens_and_reports_oom(self):
        summary, _ = sim.simulate(sim.Workload(8192, 100_000, 8), accelerator="rubin")
        self.assertEqual(summary["memory"]["final_kv_cache_gb"], model.cache_bytes(8, 99_999) / 1e9)
        oom, rows = sim.simulate(sim.Workload(1024, 100_000, 32), accelerator="rubin")
        self.assertEqual(oom["status"], "oom")
        self.assertEqual(oom["memory"]["oom_phases"], ["decode"])
        self.assertGreater(oom["memory"]["shortfall_gb"], 0)
        self.assertGreater(oom["decode"]["latency_ms"], 0)
        self.assertTrue(all(row["run_status"] == "oom" for row in rows))
        with self.assertRaisesRegex(ValueError, "input length"):
            sim.Workload(300, 200, 1)

    def test_optional_prefill_uses_separate_capacity_and_leaves_decode_metrics_intact(self):
        workload = sim.Workload(16_384, 16_386, 128)
        decode, rows = sim.simulate(workload, accelerator="rubin", devices=4)
        self.assertEqual(decode["status"], "ok")
        self.assertEqual(decode["system"]["prefill_devices"], 0)
        self.assertEqual({row["phase"] for row in rows}, {"decode"})
        for key in ("prefill", "kv_handoff", "end_to_end"):
            self.assertNotIn(key, decode)
        complete, _ = sim.simulate(workload, accelerator="rubin", devices=4, prefill=True)
        self.assertEqual(complete["status"], "oom")
        self.assertEqual(complete["memory"]["oom_phases"], ["prefill"])
        self.assertEqual(complete["decode"], decode["decode"])
        self.assertEqual(complete["system"]["prefill_devices"], 1)
        self.assertEqual(complete["system"]["prefill_accelerator"], "rubin")
        self.assertEqual(complete["memory"]["prefill_capacity_gb"], 288)
        self.assertEqual(complete["kv_handoff"]["pcie_hop_ns"], 1500)

    def test_fixed_context_replays_decode_and_ignores_prefill(self):
        for accelerator in ("rubin", "cascade"):
            with self.subTest(accelerator=accelerator):
                fixed = sim.Workload(50_000, 50_001, 4, context_length=128)
                baseline, rows = sim.simulate(sim.Workload(128, 130, 4), accelerator=accelerator)
                report, fixed_rows = sim.simulate(fixed, accelerator=accelerator, prefill=True)
                self.assertEqual(report["workload"], {"context_length": 128, "batch_size": 4, "context_repeats": 2})
                self.assertEqual(report["system"]["prefill_devices"], 0)
                self.assertNotIn("prefill", report)
                one, two = baseline["decode"], report["decode"]
                self.assertEqual(two["steps"], 2)
                self.assertEqual(two["tokens"], 4)
                self.assertAlmostEqual(two["first_step_ms"], one["latency_ms"])
                self.assertAlmostEqual(two["latency_ms"], two["replay"]["latency_ms"] - two["first_step_ms"])
                self.assertAlmostEqual(two["tokens_per_second"], 4_000 / two["latency_ms"])
                self.assertAlmostEqual(two["tokens_per_joule"], two["tokens_per_second"] / two["power_w"])
                self.assertEqual(sum(row["kv_read_bytes"] for row in fixed_rows),
                                 2 * sum(row["kv_read_bytes"] for row in rows))

    def test_model_layers_and_default_formats(self):
        workload = sim.Workload(8, 10, 1)
        qwen, qwen_rows = sim.simulate(workload, model_name="qwen3-30b-a3b")
        self.assertEqual(qwen["precision"]["stored_precision"], "bf16")
        self.assertEqual({row["layer"] for row in qwen_rows if isinstance(row["layer"], int)},
                         set(range(1, 49)))
        self.assertTrue(any(row["operation"] == "qk_rms_norm" for row in qwen_rows))
        glm, glm_rows = sim.simulate(workload, accelerator="rubin", model_name="glm-4.5-air", precision="original")
        self.assertEqual(glm["precision"]["stored_precision_by_component"]["attention"], "fp8")
        self.assertEqual(glm["precision"]["stored_precision_by_component"]["lm_head"], "bf16")
        ops = {(row["layer"], row["operation"]) for row in glm_rows}
        self.assertIn((1, "dense_ffn_gate_up_projection"), ops)
        self.assertNotIn((1, "moe_router_projection"), ops)
        self.assertIn((2, "shared_expert_down_projection"), ops)
        self.assertIn((46, "moe_down_projection"), ops)
        self.assertEqual(glm["memory"]["final_kv_cache_gb"], 9 * 46 * 2 * 8 * 128 * 2 / 1e9)

    def test_storage_changes_hbm_and_compute_selects_device_rate(self):
        workload = sim.Workload(128, 130, 1)
        baseline, _ = sim.simulate(workload, accelerator="h100", precision="original")
        changed, _ = sim.simulate(workload, accelerator="h100",
                                  stored_precision="bf16", compute_precision="fp8")
        self.assertEqual(baseline["status"], "ok")
        self.assertEqual(changed["status"], "oom")
        self.assertEqual(changed["gpu_parameters"]["tensor_tflops"], 1979)
        self.assertEqual(changed["precision"]["stored_precision"], "bf16")
        self.assertEqual(changed["precision"]["compute_precision"], "fp8")
        self.assertEqual(changed["memory"]["final_kv_cache_gb"], baseline["memory"]["final_kv_cache_gb"])
        self.assertGreater(changed["memory"]["resident_weights_gb"],
                           baseline["memory"]["resident_weights_gb"])
        with self.assertRaisesRegex(ValueError, "does not support FP4"):
            sim.simulate(workload, accelerator="h100", compute_precision="fp4")

    def test_packed_kv_prefill_reads_cache_and_bf16_staging(self):
        packed = Model(GPT_OSS, kv_cache_stored_precision="fp8")
        stored_bytes = 2 * GPT_OSS.kv_heads * (GPT_OSS.head_dim + 4)
        staged_bytes = 2 * packed.kv
        self.assertEqual(packed.kv_cache_write(3).kv_write_bytes, 3 * stored_bytes)
        self.assertEqual(packed.kv_cache_write(3).activation_bytes, 3 * staged_bytes)
        for kind, cached in (("full", 128), ("sliding", 127)):
            work = packed.prefill_attention(1, 128, 131, kind, 64)
            self.assertEqual(work.kv_read_bytes, cached * stored_bytes + 3 * staged_bytes)
        staged_only = packed.prefill_attention(1, 0, 3, "full", 64)
        self.assertEqual(staged_only.kv_read_bytes, 3 * staged_bytes)

    def test_decode_aggregate_with_packed_kv(self):
        packed = Model(GPT_OSS, kv_cache_stored_precision="mxfp4", kv_cache_compute_precision="fp8")
        gpu = replace(sim.GPU(), kv_cache_tensor_tflops=17_500)
        batch, first, steps = 2, 125, 9
        for kind in ("full", "sliding"):
            explicit = []
            for context in range(first, first + steps):
                slots = min(model.WINDOW, context) if kind == "sliding" else context
                staged = batch if kind == "sliding" else 0
                explicit.append(packed.attention(batch, batch * slots, batch * slots, staged))
            tally, _, _ = sim.decode_attention(batch, first, steps, kind, gpu, packed)
            self.assertEqual(tally.kv_read_bytes, sum(work.kv_read_bytes for work in explicit))
            self.assertEqual(tally.vector_ops, sum(work.vector_ops for work in explicit))
            self.assertAlmostEqual(tally.latency_ms, sum(gpu.cost(work).roofline_s for work in explicit) * 1000)

    def test_kv_precision_changes_capacity_and_attention_rate_independently(self):
        workload = sim.Workload(1024, 40_000, 8)
        settings = {"model_name": "qwen3-30b-a3b", "accelerator": "h100"}
        base, base_rows = sim.simulate(workload, **settings)
        packed, packed_rows = sim.simulate(workload, **settings, kv_cache_stored_precision="fp8",
                                          kv_cache_compute_precision="fp8")
        self.assertEqual(base["status"], "oom")
        self.assertEqual(packed["status"], "ok")
        self.assertEqual(base["memory"]["resident_weights_gb"], packed["memory"]["resident_weights_gb"])
        self.assertEqual(packed["gpu_parameters"]["tensor_tflops"], 989.5)
        self.assertEqual(packed["gpu_parameters"]["kv_cache_tensor_tflops"], 1979)
        self.assertEqual(packed["precision"]["kv_cache_stored_precision"], "fp8")
        self.assertEqual(packed["precision"]["kv_cache_compute_precision"], "fp8")
        self.assertEqual(packed["precision"]["compute_precision"], "bf16")
        def decode_op(rows, op):
            return next(row for row in rows if row["phase"] == "decode" and row["operation"] == op)
        self.assertEqual(decode_op(base_rows, "moe_gate_up_projection")["tensor_ms"],
                         decode_op(packed_rows, "moe_gate_up_projection")["tensor_ms"])
        self.assertAlmostEqual(decode_op(base_rows, "gqa_attention")["tensor_ms"],
                               2 * decode_op(packed_rows, "gqa_attention")["tensor_ms"])
        with self.assertRaisesRegex(ValueError, "does not support FP4"):
            sim.simulate(workload, **settings, kv_cache_compute_precision="fp4")


class ReportingTests(unittest.TestCase):
    def test_identical_timestamp_and_run_name_create_separate_directories(self):
        with tempfile.TemporaryDirectory() as output:
            start = datetime(2026, 12, 2, tzinfo=timezone.utc)
            first = create_run_directory(start, "rubin-b8", Path(output))
            marker = first / "summary.json"
            marker.write_text("first run", encoding="utf-8")
            second = create_run_directory(start, "rubin-b8", Path(output))
            self.assertEqual(first.name, "20261202T000000.000000Z_rubin-b8")
            self.assertEqual(second.name, first.name + "_2")
            self.assertEqual(marker.read_text(encoding="utf-8"), "first run")
            with self.assertRaisesRegex(ValueError, "already exists"):
                create_run_directory(start, None, Path(output), first)

    def test_cli_writes_csvs_and_preserves_json_stdout(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            command = [
                sys.executable, "-S", str(Path(sim.__file__).resolve()),
                "--input-seq-len", "128", "--final-seq-len", "130", "--batch-size", "2",
                "--accelerator", "rubin", "--runs-dir", str(root), "--run-name", "rubin",
            ]
            cli = json.loads(subprocess.check_output(command, text=True))
            output_dir = Path(cli["run"]["output_directory"])
            self.assertEqual(output_dir.parent, root)
            self.assertTrue(output_dir.name.endswith("_rubin"))
            self.assertEqual(json.loads((output_dir / "summary.json").read_text()), cli)
            self.assertEqual({path.name for path in output_dir.iterdir()},
                             {"summary.json", "operation_breakdown.csv", "layer_breakdown.csv"})
            text_report = subprocess.check_output(command + ["--output-format", "text"], text=True)
            self.assertIn("input_seq_len: 128", text_report)
            self.assertIn("Expert routing: expected", text_report)
            self.assertIn("Tokens/J", text_report)
            self.assertEqual(len(list(root.iterdir())), 2)

    def test_cli_oom_completes_and_labels_outputs(self):
        with tempfile.TemporaryDirectory() as output:
            command = [
                sys.executable, "-S", str(Path(sim.__file__).resolve()),
                "--input-seq-len", "128", "--final-seq-len", "130", "--batch-size", "1",
                "--model", "GLM-4.5-Air", "--accelerator", "h100", "--stored-precision", "bf16",
                "--compute-precision", "fp8", "--output-format", "text", "--runs-dir", output,
            ]
            result = subprocess.check_output(command, text=True)
            self.assertIn("Status: OOM", result)
            self.assertIn("compute_precision: fp8", result)
            run, = Path(output).iterdir()
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["status"], "oom")
            for name in ("operation_breakdown.csv", "layer_breakdown.csv"):
                lines = (run / name).read_text().splitlines()
                self.assertTrue(lines[0].endswith(",run_status"))
                self.assertTrue(all(line.endswith(",oom") for line in lines[1:]))


if __name__ == "__main__":
    unittest.main()
