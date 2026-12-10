"""Recheck the completed study's source, accounting, test and native-video evidence.

Run from the repository root. This does not simulate, train or change raw data.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import imageio_ffmpeg
import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.deliver import decoded_frames


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_tests(root):
    command = [sys.executable, '-m', 'pytest', '-q',
               f'--junitxml={root / "final_tests_clean.xml"}']
    files = sorted([*Path('src').rglob('*.py'), *Path('tests').glob('*.py'),
                    *Path('configs').rglob('*.json'), Path(__file__)])
    hashes = {str(path): digest(path) for path in files}
    created = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    with (root/'final_tests_clean.log').open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    status = {'command': command, 'returncode': result.returncode,
              'started_utc': created, 'source_test_config_sha256': hashes,
              'elapsed_seconds': time.perf_counter()-started,
              'log': str(root/'final_tests_clean.log'), 'xml': str(root/'final_tests_clean.xml')}
    write_json(root/'final_test_process.json', status)
    assert result.returncode == 0, f'Test process failed; see {status["log"]}'


def check_sources(root):
    legacy = read(root/'legacy_hashes.json')
    for filename, expected in legacy.items():
        assert digest(Path(filename)) == expected, f'Changed legacy source: {filename}'
    package = Path('src/newton_demo/earth_articulated')
    before = read(root/'dataset_k6/metadata.json')['provenance']['articulated_source_sha256']
    assert before == read(root/'dataset_k8/metadata.json')['provenance']['articulated_source_sha256']
    assert {path.name for path in package.glob('*.py')} == set(before)
    current = {name: digest(package/name) for name in before}
    changed = sorted(name for name in before if before[name] != current[name])
    assert set(changed) <= {'reporting.py', 'deliver.py'}, changed
    for path in root.glob('optimization_k*/*/summary.json'):
        saved = read(path.parent/'best/metrics.json')['provenance']['articulated_source_sha256']
        assert saved == before, f'Search source differs from dataset: {path}'
    result = {'physics_training_optimization_unchanged': True,
        'post_experiment_changes': changed, 'legacy_sources_preserved': len(legacy),
        'reason': 'Only reporting/export changed after data collection; raw physics and search sources match.',
        'dataset_source_sha256': before, 'current_source_sha256': current,
        'reproduce': '.venv/bin/python scripts/validate_articulated_delivery.py --sources-only'}
    write_json(root/'source_freeze_check.json', result)
    return result


def validate(root):
    sources = check_sources(root)
    summaries = [read(path) for path in sorted(root.glob('optimization_k*/*/summary.json'))]
    assert len(summaries) == 10
    for summary in summaries:
        assert summary['total_calls_charged'] == 176
        assert summary['search_budget_calls'] == 168 and summary['verification_calls'] == 8
        assert summary['best']['valid_physics'] and summary['best']['feasible']
    accounting = read(root/'optimization_accounting.json')
    assert accounting['sum_cold_start_calls_charged'] == 1760
    assert accounting['actual_unique_calls_for_this_optimization_cohort'] == 1504
    with (root/'method_summary.csv').open() as stream:
        k8 = next(row for row in csv.DictReader(stream) if row['K'] == '8')
    assert k8['own_nominal_feasible'] == 'False'
    assert k8['improved_over_own_nominal'] == '', 'Invalid baseline has no defined improvement'
    k8_search = next(s for s in summaries if s['config']['trajectory']['num_control_points'] == 8)
    assert not k8_search['verification'][0]['feasible']
    assert k8_search['verification'][0]['loss'] is None
    with (root/'refined_optimization/comparison.csv').open() as stream:
        refined = list(csv.DictReader(stream))
    assert len(refined) == 4 and all(row['refined_feasible'] == 'False' for row in refined)

    process = read(root/'final_test_process.json')
    assert process['returncode'] == 0, 'Passing assertions require clean process completion too'
    for name, expected in process['source_test_config_sha256'].items():
        assert digest(Path(name)) == expected, f'Source changed after tests: {name}'
    suites = ET.parse(root/'final_tests_clean.xml').getroot().findall('testsuite')
    counts = {key: sum(int(suite.get(key, '0')) for suite in suites)
              for key in ['tests', 'errors', 'failures', 'skipped']}
    assert counts['tests'] >= 28 and all(counts[key] == 0 for key in ['errors', 'failures', 'skipped'])

    delivery = read(root/'delivery.json')
    assert len(delivery['videos']) == 7
    for selection in delivery['selected_runs']:
        original = Path(selection['source_summary']).parent/'best'
        exported = Path(selection['destination'])
        for name in ['config.json', 'metrics.json', 'trajectory.npz', 'parameters.json']:
            assert digest(original/name) == digest(exported/name), f'Export differs from selected run: {exported/name}'
    movies = []
    for item in delivery['videos']:
        path = Path(item['path'])
        count = decoded_frames(imageio_ffmpeg.get_ffmpeg_exe(), path)
        assert count == item['frames'] == 189
        provenance = None
        if path.name == 'newton_excavation.mp4':
            source, recording = read(path.parent/'source.json'), read(path.parent/'recording.json')
            raw = path.parent.parent/'trajectory.npz'
            assert digest(raw) == source['sha256']
            with np.load(raw) as data:
                assert len(data['snapshot_times']) == count
            assert recording['frames'] == count and recording['fps'] == 20
            assert recording['particles_explicitly_logged'] and recording['particles_recorded_by_viewer']
            provenance = source['sha256']
        movies.append({'path': str(path), 'sha256': digest(path), 'frames': count,
                       'full_decode_passed': True, 'trajectory_sha256': provenance})
    result = {'passed': True, 'test_counts': counts, 'test_process': process,
        'source_check': 'source_freeze_check.json',
        'legacy_sources_preserved': sources['legacy_sources_preserved'],
        'searches_checked': len(summaries), 'accounting': accounting,
        'invalid_k8_nominal_reported_without_improvement': True,
        'selected_refined_runs_all_infeasible': True, 'native_videos': movies,
        'limitations': 'Nominal-preset research results; no converged excavation, measured energy or MPM autodiff claim. See report for failed physics and earlier interrupted test/export processes.',
        'reproduce': '.venv/bin/python scripts/validate_articulated_delivery.py'}
    write_json(root/'final_validation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/earth_articulated_corrected'))
    parser.add_argument('--sources-only', action='store_true')
    parser.add_argument('--run-tests', action='store_true', help='Run the full CPU/GPU suite before validating artifacts')
    args = parser.parse_args()
    if args.run_tests:
        run_tests(args.root)
    result = check_sources(args.root) if args.sources_only else validate(args.root)
    print('Source checks passed' if args.sources_only else 'Final artifact checks passed')
