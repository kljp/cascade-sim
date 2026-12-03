"""Test AMMA+Rubin mapping, transfer accounting, and resource placement."""

import math
import unittest
from dataclasses import replace

from cascade_simulator.backends.amma_backend import MESH, device_counts
from cascade_simulator.backends.cascade_backend import Network
from cascade_simulator.simulator import Workload, simulate
from cascade_simulator.backends.rubin_backend import UnsupportedPartitionError


class AmmaRubinTests(unittest.TestCase):
    def test_counts_and_mesh(self):
        self.assertEqual(device_counts("2,1", "amma+rubin"), (2, 1))
        self.assertEqual(device_counts("4", "cascade"), 4)
        for value in ("2", "2,0", "1,2,3"):
            with self.assertRaises(ValueError):
                device_counts(value, "amma+rubin")
        self.assertEqual(len(MESH.edges), 24)
        self.assertEqual(len(MESH.neighbors[5]), 4)
        self.assertEqual(len(MESH.neighbors[0]), 2)

    def test_asymmetric_groups_check_shards_independently(self):
        workload = Workload(None, None, 2, 2_000)
        for devices, degrees in (((2, 1), (4, 4, 1)), ((1, 2), (8, 2, 2)), ((2, 4), (4, 4, 4))):
            with self.subTest(devices=devices):
                summary, _ = simulate(workload, accelerator="amma+rubin", devices=devices)
                system = summary["system"]
                self.assertEqual(system["decode_devices"], sum(devices))
                self.assertEqual((system["amma_chiplet_tp_degree"], system["amma_chiplet_cp_degree"],
                                  system["rubin_ffn_tp_degree"]), degrees)
                self.assertEqual(summary["decode"]["power_w"], 1440 * devices[0] + 2300 * devices[1])
        for devices, group in (((3, 1), "AMMA"), ((1, 3), "Rubin")):
            with self.subTest(devices=devices), self.assertRaisesRegex(UnsupportedPartitionError, group):
                simulate(workload, accelerator="amma+rubin", devices=devices)

    def test_host_and_peer_links_have_separate_traffic_and_dependencies(self):
        workload = Workload(1149, 1157, 4)
        summary, rows = simulate(workload, accelerator="amma+rubin", devices=(2, 2))
        layer = [row for row in rows if row["layer"] == 1]
        ops = {row["operation"]: index for index, row in enumerate(layer)}
        ordered = ("rubin_to_amma_activation", "amma_pcie_input_broadcast", "qkv_projection", "gqa_attention",
                   "o_projection", "amma_pcie_output_reduce", "amma_to_rubin_activation",
                   "rubin_attention_broadcast", "moe_combine", "nvlink_ffn_all_reduce", "ffn_residual")
        self.assertEqual([ops[name] for name in ordered], sorted(ops[name] for name in ordered))
        size = 4 * 2880 * 2
        self.assertEqual(sum(r["pcie_dma_legs"] for r in layer if r["pcie_host_bytes"]), 4 * workload.decode_steps)
        self.assertEqual(sum(r["pcie_host_bytes"] for r in layer), 4 * size * workload.decode_steps)
        self.assertEqual(sum(r["pcie_p2p_bytes"] for r in layer), 2 * size * workload.decode_steps)
        self.assertEqual(summary["decode"]["steps"], 7)
        self.assertAlmostEqual(summary["decode"]["latency_ms"], math.fsum(r["latency_ms"] for r in rows))
        self.assertGreater(summary["decode"]["last_step_ms"], summary["decode"]["first_step_ms"])
        slow, _ = simulate(workload, accelerator="amma+rubin", devices=(2, 2),
                           cascade_network=replace(Network(), pcie_gbps=64))
        self.assertGreater(slow["decode"]["latency_ms"], summary["decode"]["latency_ms"])

    def test_precision_memory_and_short_block_simd(self):
        workload = Workload(None, None, 4, 24_999)
        args = {"accelerator": "amma+rubin", "devices": (1, 1), "model_name": "glm-4.5-air"}
        base, rows = simulate(workload, **args)
        amma = base["amma_parameters"]
        self.assertEqual(amma["kv_block_tokens"], 8)
        self.assertEqual(amma["tensor_tflops"], 768)
        full = amma["last_step_attention"]["full"]
        self.assertEqual(full["bottleneck"], "vector")
        self.assertGreater(full["latency_us"], full["hbm_bound_us"] * 7)
        self.assertEqual(base["memory"]["decode_rubin"]["final_kv_cache_gb"], 0)
        dense = [r for r in rows if r["layer_type"] == "full_dense" and r["operation"].startswith("dense_ffn")]
        self.assertTrue(dense)
        self.assertTrue(all(r["executor"] == "rubin" for r in dense))
        low, _ = simulate(workload, **args, compute_precision="fp8", kv_cache_compute_precision="fp4",
                          gpu_overrides={"hbm_gb": 1})
        self.assertEqual(low["status"], "oom")
        self.assertGreater(low["decode"]["latency_ms"], 0)
        self.assertEqual(low["amma_parameters"]["tensor_tflops"], 1536)
        self.assertEqual(low["amma_parameters"]["kv_cache_tensor_tflops"], 3072)

    def test_prefill_hands_prompt_cache_to_amma_only(self):
        summary, rows = simulate(Workload(128, 133, 2), accelerator="amma+rubin", devices=(2, 1), prefill=True)
        self.assertEqual(summary["system"]["prefill_devices"], 1)
        self.assertEqual(summary["system"]["decode_devices"], 3)
        self.assertTrue(all(r["executor"] == "prefill_rubin" for r in rows if r["phase"] == "prefill"))
        self.assertGreater(summary["kv_handoff"]["pcie_host_ms"], 0)
        self.assertGreater(summary["kv_handoff"]["pcie_p2p_ms"], 0)
        self.assertGreater(summary["end_to_end"]["latency_ms"], summary["decode"]["latency_ms"])
