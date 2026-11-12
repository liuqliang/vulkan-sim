"""Ordered, cycle-exact event comparison; software UID renaming is bijective."""
import hashlib
import re
from collections import Counter

MARKERS = (
    'NODE_BACKEND_STAGE', 'CUSTOM_TRIANGLE_START',
    'MEMORY_READ_ACCEPT', 'MEMORY_READ_COMPLETE', 'MEMORY_EFFECT_WRITE',
    'RTCORE_V05_RESULT_COMMIT_COMPLETE', 'RTCORE_V04_NATIVE_COMPLETION_INGRESS',
    'RTCORE_V05_PRIVATE_PREBOOK', 'RTCORE_V05_PRIVATE_PREBOOK_ACCEPT',
    'RTCORE_V05_PRIMITIVE_TRANSITION_ACCEPTED',
    'RTCORE_V05_TERMINAL_LANE_RESOURCE_RELEASE',
    'RTCORE_RESIDENT_RT_WARP_RETIRE_COMMIT',
    'LEAF_COMPUTE_FINAL', 'LEAF_POST_FINAL', 'LEAF_FINAL_CARRIER',
)


def event_stream(text, pipeline=True):
    required = MARKERS + (('LEAF_PIPELINE_FINAL',) if pipeline else ())
    uids, counts, result = {}, Counter(), []

    def rename(match):
        # Keep equality/reuse of IDs; replacing every UID with one constant
        # would hide an event attached to the wrong software warp.
        key = match.group(2)
        if key not in uids:
            uids[key] = str(len(uids))
        return match.group(1) + '=' + uids[key]

    for line in text.splitlines():
        m = re.search(r'GPGPU-Sim (\w+) ', line)
        if m and m.group(1) in required:
            counts[m.group(1)] += 1
            result.append(re.sub(r'\b((?:previous_|submit_)?warp_uid)=(\d+)', rename, line))
    missing = set(required) - counts.keys()
    if missing:
        raise AssertionError('missing event streams: ' + ', '.join(sorted(missing)))
    return result, dict(counts)


def compare_events(reference, candidate, pipeline=True):
    left, counts = event_stream(reference, pipeline)
    right, other_counts = event_stream(candidate, pipeline)
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            raise AssertionError(f'event {i} differs:\nOFF: {a}\n ON: {b}')
    if len(left) != len(right):
        raise AssertionError(f'event count differs: {len(left)} != {len(right)}')
    assert counts == other_counts
    return dict(passed=True, events=len(left), counts=counts,
                sha256=hashlib.sha256('\n'.join(left).encode()).hexdigest(),
                comparison='global event order and exact cycles; bijective software warp UID renaming')
