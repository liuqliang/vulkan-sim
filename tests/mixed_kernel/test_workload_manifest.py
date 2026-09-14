"""Host-side contract checks for the first mixed software-task pair."""

import json
import tempfile
import unittest
from pathlib import Path

from run_workload import read_manifest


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

    def test_nonzero_ready_cycle_is_rejected(self):
        self.data["tasks"][0]["ready_cycle"] = 1
        with self.assertRaisesRegex(ValueError, "ready_cycle=0"):
            self.parse()


if __name__ == "__main__":
    unittest.main()
