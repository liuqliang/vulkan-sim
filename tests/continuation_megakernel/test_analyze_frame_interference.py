#!/usr/bin/env python3

import importlib.util
import pathlib
import tempfile
import unittest


MODULE_PATH = pathlib.Path(__file__).with_name(
    "analyze_frame_interference.py")
SPEC = importlib.util.spec_from_file_location("analyze_frame_interference",
                                              MODULE_PATH)
ANALYZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZER)


class FrameInterferenceAnalyzerTest(unittest.TestCase):
    def test_aggregates_phase_bins_and_derives_rates(self):
        rows = []
        for sm, issued in ((0, 4), (1, 6)):
            rows.append(
                "GPGPU-Sim RTCORE_CONTINUATION_FRAME_INTERFERENCE_PMU "
                f"scope=sm owner_hw_sid={sm} phase=save "
                "cycle_semantics=mutually_exclusive active_cycles=20 "
                "rt_inflight_cycles=10 frame_l1d_attempts=5 "
                "frame_l1d_accepted=4 frame_l1d_arbiter_denied=1 "
                "frame_l1d_transport_bytes=128 "
                "frame_l1d_useful_bytes=96 "
                "frame_grants_while_rt_unserved=2 "
                "rt_frontend_ready_requests=8 "
                "rt_frontend_accepted_requests=6 "
                f"node_issued={issued} primitive_issued=0 "
                "instance_issued=0 stack_issued=0 node_committed=1 "
                "primitive_committed=0 instance_committed=0 "
                "stack_committed=0\n")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as log:
            log.writelines(rows)
            log.flush()
            result = ANALYZER.analyze(ANALYZER.parse([log.name]))

        save = result["aggregate"]["save"]
        self.assertEqual(result["record_count"], 2)
        self.assertEqual(result["sm_count"], 2)
        self.assertEqual(save["active_cycles"], 40)
        self.assertEqual(save["compute_issued"], 10)
        self.assertEqual(
            save["compute_issues_per_1k_rt_inflight_cycles"], 500)
        self.assertEqual(save["frame_l1d_acceptance"], 0.8)
        self.assertEqual(save["frame_payload_efficiency"], 0.75)
        self.assertEqual(save["frame_grants_while_rt_unserved"], 4)
        self.assertEqual(
            save["frame_transactions_per_1k_active_cycles"], 250)
        self.assertEqual(
            save["frame_transport_bytes_per_active_cycle"], 6.4)
        self.assertEqual(
            save["frame_grants_while_rt_unserved_per_1k_rt_inflight_cycles"],
            200)


if __name__ == "__main__":
    unittest.main()
