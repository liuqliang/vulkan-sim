#!/usr/bin/env python3

import importlib.util
import pathlib
import tempfile
import unittest


MODULE_PATH = pathlib.Path(__file__).with_name("analyze_stage_latency.py")
SPEC = importlib.util.spec_from_file_location("analyze_stage_latency",
                                              MODULE_PATH)
ANALYZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZER)


class StageLatencyAnalyzerTest(unittest.TestCase):
    def test_splits_handoff_kind_and_all_executed_shader_stages(self):
        prefix = ("GPGPU-Sim RTCORE_DETACHED_STAGE_TIMESTAMP "
                  "sm=0 kernel_uid=7 logical_task=3 boundary_slot=2 ")
        events = [
            "handoff_round=1 handoff_kind=new_trace submit_pc=0x100 "
            "phase=rt_enqueue cycle=10",
            "handoff_round=1 handoff_kind=return "
            "phase=rt_boundary_ready cycle=110",
            "handoff_round=1 handoff_kind=return "
            "phase=shader_call stage=intersection lane_mask=0x1 cycle=115",
            "handoff_round=1 handoff_kind=return "
            "phase=shader_call stage=any_hit lane_mask=0x3 cycle=120",
            "handoff_round=1 handoff_kind=return "
            "phase=shader_dispatch cycle=120",
            "handoff_round=2 handoff_kind=resume_trace "
            "phase=rt_submit_ready cycle=128",
            "handoff_round=2 handoff_kind=resume_trace submit_pc=0x200 "
            "phase=rt_enqueue cycle=130",
            "handoff_round=2 handoff_kind=return "
            "phase=rt_boundary_ready cycle=180",
            "handoff_round=2 handoff_kind=return "
            "phase=shader_call stage=miss lane_mask=0x2 cycle=185",
        ]
        with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as log:
            log.writelines(prefix + event + "\n" for event in events)
            log.flush()
            rounds, duplicates = ANALYZER.parse([log.name])
        result = ANALYZER.analyze(rounds)
        self.assertEqual(duplicates, 0)
        self.assertEqual(result["rt_service_splits"]["handoff_kind"]
                         ["new_trace"]["mean"], 100)
        self.assertEqual(result["rt_service_splits"]["handoff_kind"]
                         ["resume_trace"]["mean"], 50)
        self.assertEqual(result["rt_service_splits"]["return_stage_set"]
                         ["any_hit+intersection"]["count"], 1)
        self.assertEqual(result["rt_service_splits"]
                         ["round_group_return_stage_set"]
                         ["initial:any_hit+intersection"]["count"], 1)
        self.assertEqual(result["rt_service_splits"]
                         ["round_group_return_stage_set"]
                         ["subsequent:miss"]["count"], 1)
        self.assertEqual(result["rt_service_splits"]
                         ["return_stage_presence"]["intersection"]["mean"],
                         100)
        self.assertEqual(result["stage_call_counts"],
                         {"any_hit": 1, "intersection": 1, "miss": 1})
        self.assertEqual(result["stage_active_lane_calls"]["any_hit"], 2)
        self.assertEqual(result["round_details"][0]["submit_pc"], "0x100")
        self.assertEqual(result["round_details"][1]["submit_pc"], "0x200")
        self.assertEqual(result["transition_splits"]
                         ["shader_to_next_enqueue_by_return_stage_set"]
                         ["any_hit+intersection"]["mean"], 10)
        self.assertEqual(result["transition_splits"]
                         ["shader_to_next_enqueue_by_next_handoff_kind"]
                         ["resume_trace"]["mean"], 10)
        self.assertNotIn("boundary_to_parent_frame_restore",
                         result["incomplete_endpoint_counts"])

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
