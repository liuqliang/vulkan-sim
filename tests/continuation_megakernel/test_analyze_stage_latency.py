#!/usr/bin/env python3

import importlib.util
import pathlib
import unittest


MODULE_PATH = pathlib.Path(__file__).with_name("analyze_stage_latency.py")
SPEC = importlib.util.spec_from_file_location("analyze_stage_latency",
                                              MODULE_PATH)
ANALYZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZER)


class StageLatencyAnalyzerTest(unittest.TestCase):
    def test_reconstructs_rt_and_shader_intervals(self):
        task = (0, 7, 3, 2)
        rounds = {
            task + (1,): {
                "handoff_kind": "new_trace",
                "phases": {
                    "trace_save_begin": 10,
                    "trace_save_complete": 20,
                    "rt_submit_ready": 23,
                    "rt_enqueue": 25,
                    "rt_boundary_ready": 75,
                    "rt_service_segment_start": 79,
                    "shader_dispatch": 89,
                    "trace_restore_complete": 100,
                },
            },
            task + (2,): {
                "handoff_kind": "resume_trace",
                "phases": {
                    "rt_submit_ready": 120,
                    "rt_enqueue": 125,
                    "rt_boundary_ready": 175,
                    "rt_service_segment_start": 179,
                    "shader_dispatch": 189,
                    "trace_restore_complete": 200,
                },
            },
        }

        result = ANALYZER.analyze(rounds)
        stages = result["stages"]
        self.assertEqual(stages["trace_save"]["initial"]["mean"], 10)
        self.assertEqual(stages["rt_service"]["all"]["mean"], 50)
        self.assertEqual(
            stages["boundary_to_service_segment"]["all"]["mean"], 4)
        self.assertEqual(
            stages["service_segment_to_shader_dispatch"]["all"]["mean"],
            10)
        self.assertEqual(
            stages["shader_to_next_rt_action_start"]["post_initial"]["mean"],
            31)
        self.assertEqual(
            stages["shader_to_next_submit_ready"]["post_initial"]["mean"],
            31)
        self.assertEqual(
            stages["shader_to_next_enqueue"]["post_initial"]["mean"], 36)
        self.assertEqual(
            stages["boundary_to_next_enqueue"]["post_initial"]["mean"], 50)
        self.assertEqual(result["invalid_order_samples"], 0)
        self.assertEqual(result["incomplete_endpoint_counts"], {})


if __name__ == "__main__":
    unittest.main()
