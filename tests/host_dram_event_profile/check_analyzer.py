"""Bounded closure controls for the production report analyzer."""
from pathlib import Path
import importlib.util
import tempfile

sim = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('dram_analyzer', sim / 'scripts/analyze_dram_events.py')
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


def fixture(channel=0):
    rows = [f'HOST_DRAM_EVENT_PROFILE kind=channel schema=1 channel={channel} '
            'ticks=20 model_nop=18 model_act=1 model_pre=0 model_read=1 model_write=0 '
            'model_requests=1 live_requests=0 valid_beats=0 padding_only_ticks=18 '
            'sample_period=256 mode=observe_only']
    values = dict.fromkeys(analyzer.EVENTS, 1)
    for key in ('column_write', 'row_precharge'):
        values[key] = 0
    for key, value in values.items():
        rows.append(f'HOST_DRAM_EVENT_PROFILE kind=event schema=1 channel={channel} event={key} count={value}')
    for key, ticks, runs, maximum, samples, ns, bin_index in (
            ('event', 4, 2, 2, 1, 100, 1), ('quiet', 8, 2, 4, 1, 50, 2),
            ('timer_only', 4, 1, 4, 0, 0, 2), ('live_wait', 4, 1, 4, 0, 0, 2)):
        bins = [0] * 64
        bins[bin_index] = runs
        upper = 0 if key == 'event' else ticks - runs
        rows.append(f'HOST_DRAM_EVENT_PROFILE kind=class schema=1 channel={channel} class={key} '
                    f'ticks={ticks} samples={samples} cpu_ns={ns} runs={runs} run_ticks={ticks} '
                    f'run_max={maximum} retrospective_merge_upper={upper} bins=' + ','.join(map(str, bins)))
    return rows


with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'report.log'
    rows = fixture(0) + fixture(1)
    path.write_text('\n'.join(rows) + '\n')
    result = analyzer.analyze(path, 2)
    assert result['closure_passed'] and not result['online_safe_skip_proven']
    assert result['total_partition_ticks'] == 40
    assert result['retrospective_merge_upper'] == 24
    assert result['classes']['timer_only']['estimated_cpu_s'] is None
    path.write_text('\n'.join(rows + rows) + '\n')
    result = analyzer.analyze(path, 2)
    assert result['snapshot_count'] == 2 and result['total_partition_ticks'] == 40
    controls = {
        'missing_event': rows[:2] + rows[3:],
        'duplicate_event': rows[:2] + [rows[1]] + rows[2:],
        'missing_channel': fixture(0),
        'truncated_snapshot': rows + fixture(0),
        'beat_conservation': [r.replace('event=beat_return count=1', 'event=beat_return count=2') for r in rows],
        'class_closure': [r.replace('class=quiet ticks=8', 'class=quiet ticks=9') for r in rows],
        'histogram_closure': [r.replace('runs=2 run_ticks=8', 'runs=3 run_ticks=8') for r in rows],
        'max_bound': [r.replace('run_max=4', 'run_max=1') for r in rows],
        'negative_event': [r.replace('event=timer_expire count=1', 'event=timer_expire count=-1') for r in rows],
        'sample_cost_without_samples': [r.replace('samples=0 cpu_ns=0', 'samples=0 cpu_ns=1') for r in rows],
        'sample_period': [r.replace('sample_period=256', 'sample_period=255') for r in rows],
    }
    for name, invalid in controls.items():
        path.write_text('\n'.join(invalid) + '\n')
        try:
            analyzer.analyze(path, 2)
        except (AssertionError, KeyError, ValueError):
            continue
        raise AssertionError('negative control accepted: ' + name)
print('analyzer: valid and cumulative reports pass; 11 corruption controls rejected')
