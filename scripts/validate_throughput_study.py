"""Check completed measurements against their frozen protocol and raw artifacts."""

import argparse
import csv
import hashlib
from pathlib import Path

from analyze_articulated_throughput import collect, read
from study_articulated_throughput import write


def validate(root):
    rows, groups = collect(root)
    assert read(root/'completion.json')['complete'], 'Scheduled measurements are incomplete or rejected'
    protocol = read(root/'protocol.json')
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path('src/newton_demo/earth_articulated').glob('*.py')}
    assert sources == protocol['physics_source_sha256'], 'Physics changed during study'
    assert hashlib.sha256(Path('scripts/study_articulated_throughput.py').read_bytes()).hexdigest() == protocol['script_sha256']
    maximum_timer_difference = 0
    sampled_compute_pids = set()
    for item in protocol['schedule']:
        case = item['case']
        directory = root/'runs'/f'{case["name"]}_r{item["repeat"]}'
        status, measured = read(directory/'status.json'), read(directory/'measurement.json')
        assert status['case'] == case and status['repeat'] == item['repeat']
        assert status['returncode'] == 0 and status['sampler_returncode'] == (0 if case['monitor'] else None)
        expected = read(root/'frozen_config.json')
        expected['simulation'].update(world_count=case['worlds'], cuda_graph=case['graph'] == 'on')
        expected['visualization']['viewer'] = 'null'
        assert measured['result']['config'] == expected
        assert measured['result']['provenance']['articulated_source_sha256'] == sources
        assert measured['script_sha256'] == protocol['script_sha256'] and not measured['profiled']
        assert len(measured['result']['metrics']) == case['worlds']
        expected_affinity = read(root/'hardware.json')['cpu_affinity'] if case['cpus'] == 'all' else [int(n) for n in case['cpus'].split(',')]
        assert measured['affinity'] == expected_affinity
        win = measured['simulation_window']
        maximum_timer_difference = max(maximum_timer_difference, win['timer_relative_difference'])
        assert win['timer_relative_difference'] < .005
        if case['monitor']:
            with (directory/'telemetry.csv').open() as stream:
                samples = [s for s in csv.DictReader(stream) if win['start_ns'] <= int(s['monotonic_ns']) <= win['end_ns']]
            pids = {pid for sample in samples for pid in sample['compute_pids'].split(',') if pid}
            assert len(pids) == 1, f'Unexpected GPU compute processes in {directory}: {pids}'
            sampled_compute_pids.update(pids)
    profiles = []
    for directory in sorted((root/'profiles').glob('n*')):
        if not directory.is_dir(): continue
        measured = read(directory/'run'/'measurement.json')
        assert read(directory/'status.json')['returncode'] == 0 and measured['profiled']
        assert measured['result']['provenance']['articulated_source_sha256'] == sources
        assert measured['script_sha256'] == protocol['script_sha256']
        assert all(m['valid_physics'] and m['feasible'] for m in measured['result']['metrics'])
        summary = read(directory/'summary.json')
        assert 0 < summary['gpu_activity_union_pct'] <= 100
        profiles.append(summary['worlds'])
    assert sorted(profiles) == [1, 32, 40, 48, 128]
    calibration = read(root/'capacity_calibration.json')
    assert len(calibration['rows']) == 5
    assert all(len(row['seconds']) == calibration['repeats'] and min(row['seconds']) > 0 for row in calibration['rows'])
    for name in ['throughput', 'hardware_capacity', 'graph_cpu_controls', 'capacity_calibration']:
        assert (root/f'{name}.png').stat().st_size > 10000
        assert (root/f'{name}.svg').stat().st_size > 10000
    assert (root/'profiles'/'cuda_profile.png').stat().st_size > 10000
    result = {'complete': True, 'accepted_runs': len(rows), 'cases': len(groups),
        'valid_and_feasible_world_rollouts': sum(row['worlds'] for row in rows),
        'maximum_timer_relative_difference': maximum_timer_difference,
        'profile_world_counts': profiles, 'monitored_worker_gpu_pids': len(sampled_compute_pids),
        'frozen_physics_source_files': len(sources),
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(set(Path('scripts').glob('*throughput*.py')) |
                                          {Path('scripts/analyze_articulated_profiles.py'), Path('tests/test_throughput_study.py')})},
        'scope': 'Saved-artifact, source, timing, coverage, process and physics acceptance checks; not numerical convergence or hardware-counter validation.'}
    write(root/'validation.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/earth_throughput'))
    validate(parser.parse_args().root)
