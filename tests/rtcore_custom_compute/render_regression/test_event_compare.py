import unittest
from event_compare import MARKERS, compare_events


def fixture():
    lines = [f'GPGPU-Sim {m} cycle={i} owner_hw_sid=3 lane_id=3 warp_uid=19'
             for i, m in enumerate(MARKERS + ('LEAF_PIPELINE_FINAL',))]
    lines += ['GPGPU-Sim MEMORY_READ_ACCEPT cycle=40 owner_hw_sid=3 lane_id=7 warp_uid=27',
              'GPGPU-Sim MEMORY_READ_COMPLETE cycle=42 owner_hw_sid=3 lane_id=3 warp_uid=19']
    return '\n'.join(lines)


class EventComparisonTest(unittest.TestCase):
    def test_renamed_uids_pass(self):
        compare_events(fixture(), fixture().replace('warp_uid=19', 'warp_uid=81').replace('warp_uid=27', 'warp_uid=93'))

    def test_cycle_drift_rejected(self):
        with self.assertRaises(AssertionError):
            compare_events(fixture(), fixture().replace('cycle=42', 'cycle=45'))

    def test_cross_marker_reordering_rejected(self):
        lines = fixture().splitlines()
        lines[0], lines[1] = lines[1], lines[0]
        with self.assertRaises(AssertionError):
            compare_events(fixture(), '\n'.join(lines))

    def test_wrong_lane_rejected(self):
        with self.assertRaises(AssertionError):
            compare_events(fixture(), fixture().replace('lane_id=7', 'lane_id=0'))

    def test_wrong_warp_rejected(self):
        with self.assertRaises(AssertionError):
            compare_events(fixture(), fixture().replace('cycle=42 owner_hw_sid=3 lane_id=3 warp_uid=19',
                                                       'cycle=42 owner_hw_sid=3 lane_id=3 warp_uid=27'))

    def test_missing_duplicate_empty_rejected(self):
        for changed in ['', fixture().split('\n', 1)[1], fixture() + '\n' + fixture().splitlines()[-1]]:
            with self.subTest(changed=changed), self.assertRaises(AssertionError):
                compare_events(fixture(), changed)


if __name__ == '__main__':
    unittest.main()
