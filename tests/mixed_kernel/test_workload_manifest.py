"""Host-side contract checks for the first mixed software-task pair."""

import json
import tempfile
import unittest
from pathlib import Path

from run_workload import read_manifest, verify_same_simulator_instance


class WorkloadManifestTests(unittest.TestCase):
    def setUp(self):
        self.source = Path(__file__).with_name("workload_pair.example.json")
        self.data = json.loads(self.source.read_text(encoding="utf-8"))

    def parse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(self.data), encoding="utf-8")
            return read_manifest(path)

    def test_valid_pair(self):
        _, rt, compute = self.parse()
        self.assertEqual(rt["task_id"], "ray_0")
        self.assertEqual(compute["task_id"], "compute_0")

    def test_dependency_is_rejected(self):
        self.data["tasks"][1]["depends_on"] = ["ray_0"]
        with self.assertRaisesRegex(ValueError, "no dependencies"):
            self.parse()

    def test_duplicate_task_id_is_rejected(self):
        self.data["tasks"][1]["task_id"] = "ray_0"
        with self.assertRaisesRegex(ValueError, "unique"):
            self.parse()

    def test_unaccounted_output_size_is_rejected(self):
        self.data["tasks"][1]["buffers"][0]["bytes"] -= 4
        with self.assertRaisesRegex(ValueError, "buffer contract"):
            self.parse()

    def test_nonzero_rt_ready_cycle_is_rejected(self):
        self.data["tasks"][0]["ready_cycle"] = 1
        with self.assertRaisesRegex(ValueError, "RT task must arrive"):
            self.parse()

    def test_nonzero_compute_ready_cycle_is_accepted(self):
        self.data["tasks"][1]["ready_cycle"] = 100000
        _, _, compute = self.parse()
        self.assertEqual(compute["ready_cycle"], 100000)

    def test_unbounded_compute_ready_cycle_is_rejected(self):
        self.data["tasks"][1]["ready_cycle"] = 100000001
        with self.assertRaisesRegex(ValueError, "bounded ready_cycle"):
            self.parse()

    def test_same_instance_requires_both_frontends(self):
        host = ("GPGPU-Sim MIXED_KERNEL_INSTANCE origin=host "
                "context=0x1 gpu=0x2 manager=0x3\n")
        compute = host.replace("origin=host", "origin=compute")
        rt = host.replace("origin=host", "origin=rt")
        self.assertEqual(verify_same_simulator_instance([host, compute, rt]),
                         ("0x1", "0x2", "0x3"))
        with self.assertRaisesRegex(ValueError, "different Simulator"):
            verify_same_simulator_instance(
                [host, compute, rt.replace("manager=0x3", "manager=0x4")])
        with self.assertRaisesRegex(ValueError, "missing host/compute/RT"):
            verify_same_simulator_instance([rt])


if __name__ == "__main__":
    unittest.main()
