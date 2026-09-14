"""Host-side contract checks for the first mixed software-task pair."""

import json
import tempfile
import unittest
from pathlib import Path

from run_workload import (prepare_compute, read_manifest,
                          validate_compute_resource_report,
                          validate_task_lifecycle,
                          verify_same_simulator_instance)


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

    def test_unknown_profile_is_rejected(self):
        self.data["tasks"][1]["profile"] = "unmodeled"
        with self.assertRaisesRegex(ValueError, "unsupported compute profile"):
            self.parse()

    def test_missing_entry_is_rejected(self):
        self.data["tasks"][1]["entry"] = "missing_entry"
        with self.assertRaisesRegex(ValueError, "CPU-checked compute fixture"):
            self.parse()

    def test_missing_compute_source_is_rejected(self):
        _, _, compute = self.parse()
        compute["source"] = "missing_compute_probe.cu"
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with self.assertRaisesRegex(ValueError, "not a CUDA C\\+\\+ file"):
                prepare_compute(directory / "manifest.json", compute,
                                directory, directory)

    def test_unsupported_shared_contract_is_rejected(self):
        self.data["tasks"][1]["profile"] = "shared"
        self.data["tasks"][1]["source"] = "compute_shared.cu"
        self.data["tasks"][1]["launch"]["block"] = [64, 1, 1]
        with self.assertRaisesRegex(ValueError, "launch dimensions"):
            self.parse()

    def test_incomplete_or_unsupported_resource_metadata_is_rejected(self):
        valid = ("ptxas info : Compiling entry function 'mixed_compute_probe'\n"
                 "ptxas info : Used 8 registers\n")
        validate_compute_resource_report(valid, ".entry mixed_compute_probe {}",
                                         "alu")
        cases = (
            ("", ".entry mixed_compute_probe {}", "exactly one supported"),
            (valid + "8 bytes stack frame\n", ".entry mixed_compute_probe {}",
             "local/spill"),
            (valid + "4 bytes spill stores\n", ".entry mixed_compute_probe {}",
             "local/spill"),
            (valid, ".local .b8 scratch[32]", "local/spill"),
            (valid, ".shared .b8 scratch[8192]", "unexpected Shared"),
            (valid, "bar.sync 0;", "unexpected Shared"),
            (valid, ".shared .b8 scratch[8192]; bar.sync 0;",
             "exactly 8192B"),
        )
        for report, ptx, message in cases:
            profile = "shared" if message == "exactly 8192B" else "alu"
            with self.subTest(message=message), self.assertRaisesRegex(
                    ValueError, message):
                validate_compute_resource_report(report, ptx, profile)

    def test_profile_source_mismatch_is_rejected(self):
        self.data["tasks"][1]["profile"] = "shared"
        with self.assertRaisesRegex(ValueError, "source/profile mismatch"):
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

    def lifecycle_lines(self):
        return [
            "GPGPU-Sim MIXED_KERNEL_TASK_WAIT_BEGIN task=ray_0 cycle=0\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_SUBMITTED task=ray_0 uid=1 ready_cycle=0 cycle=0\n",
            "GPGPU-Sim MIXED_KERNEL_BUFFER_ACQUIRED task=compute_0 cycle=0\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_SUBMITTED task=compute_0 uid=2 ready_cycle=0 cycle=0\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_RETIRED task=compute_0 uid=2 cycle=10\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_RETIRED task=ray_0 uid=1 cycle=20\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_WAIT_END task=ray_0 cycle=20\n",
            "GPGPU-Sim MIXED_KERNEL_WAIT_SITE site=barrier\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_COMPLETED task=ray_0 uid=1 cycle=20\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_COMPLETED task=compute_0 uid=2 cycle=10\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_HANDLE_RELEASED task=ray_0 uid=1 cycle=20\n",
            "GPGPU-Sim MIXED_KERNEL_BUFFER_RELEASED task=compute_0\n",
            "GPGPU-Sim MIXED_KERNEL_TASK_HANDLE_RELEASED task=compute_0 uid=2 cycle=20\n",
        ]

    def test_lifecycle_rejects_second_submit(self):
        _, rt, compute = self.parse()
        lines = self.lifecycle_lines()
        lines.insert(4, lines[3])
        with self.assertRaisesRegex(ValueError, "duplicate lifecycle"):
            validate_task_lifecycle(lines, rt, compute)

    def test_lifecycle_rejects_early_emit(self):
        _, rt, compute = self.parse()
        lines = self.lifecycle_lines()
        lines[3] = lines[3].replace("cycle=0", "cycle=-1")
        with self.assertRaisesRegex(ValueError, "before its arrival"):
            validate_task_lifecycle(lines, rt, compute)

    def test_lifecycle_rejects_premature_barrier(self):
        _, rt, compute = self.parse()
        lines = self.lifecycle_lines()
        lines[5], lines[6] = lines[6], lines[5]
        with self.assertRaisesRegex(ValueError, "barrier read before"):
            validate_task_lifecycle(lines, rt, compute)

    def test_lifecycle_rejects_lost_idle_arrival(self):
        _, rt, compute = self.parse()
        compute["ready_cycle"] = 100
        lines = self.lifecycle_lines()
        lines[2] = lines[2].replace("cycle=0", "cycle=100")
        lines[3] = lines[3].replace("cycle=0", "cycle=100")
        lines[4] = lines[4].replace("cycle=10", "cycle=110")
        lines[9] = lines[9].replace("cycle=10", "cycle=110")
        with self.assertRaisesRegex(ValueError, "idle gap lost"):
            validate_task_lifecycle(lines, rt, compute)

    def test_lifecycle_rejects_uid_overwrite(self):
        _, rt, compute = self.parse()
        lines = self.lifecycle_lines()
        lines[4] = lines[4].replace("uid=2", "uid=1")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            validate_task_lifecycle(lines, rt, compute)


if __name__ == "__main__":
    unittest.main()
