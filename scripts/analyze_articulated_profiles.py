"""Analyze Nsight Systems CUDA timelines, separately from throughput timings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np

from analyze_articulated_throughput import interval_union, read, table


def profile(directory):
    data = read(directory/'run'/'measurement.json')
    assert data['profiled'] and read(directory/'status.json')['returncode'] == 0
    assert all(m['valid_physics'] and m['feasible'] for m in data['result']['metrics'])
    with sqlite3.connect(directory/'profile.sqlite') as connection:
        strings = dict(connection.execute('SELECT id, value FROM StringIds'))
        ranges = [(start, end) for start, end, text, text_id in connection.execute(
            'SELECT start, end, text, textId FROM NVTX_EVENTS')
            if (text or strings.get(text_id)) == 'active_dig_window']
        assert len(ranges) == 1
        start, end = ranges[0]
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        gpu_intervals, kernel_intervals, summaries = [], [], []
        launch_intervals, sync_intervals = [], []
        kernel_durations = []
        gs_launches, voxel_launches = defaultdict(list), defaultdict(list)
        for kind in ['KERNEL', 'MEMCPY', 'MEMSET', 'RUNTIME', 'DRIVER']:
            name = 'CUPTI_ACTIVITY_KIND_'+kind
            if name not in tables: continue
            connection.row_factory = sqlite3.Row
            grouped = defaultdict(list)
            for event in connection.execute(f'SELECT * FROM {name} WHERE end>? AND start<?', (start, end)):
                a, b = max(start, event['start']), min(end, event['end'])
                if kind == 'KERNEL':
                    label = strings[event['shortName']]
                    kernel_intervals.append((a, b))
                    kernel_durations.append((b-a)/1000)
                    if 'gs_solve' in label or label == 'volume_get_voxel_coords':
                        blocks = event['gridX']*event['gridY']*event['gridZ']
                        threads = event['blockX']*event['blockY']*event['blockZ']
                        launches = gs_launches if 'gs_solve' in label else voxel_launches
                        launches[(blocks, threads)].append(b-a)
                elif kind in ['RUNTIME', 'DRIVER']:
                    label = strings[event['nameId']]
                    if 'GraphLaunch' in label: launch_intervals.append((a, b))
                    if 'CtxSynchronize' in label: sync_intervals.append((a, b))
                else:
                    label = kind.lower()
                grouped[label].append(b-a)
                if kind in ['KERNEL', 'MEMCPY', 'MEMSET']: gpu_intervals.append((a, b))
            for label, durations in grouped.items():
                summaries.append({'kind': kind, 'name': label, 'calls': len(durations),
                    'sum_duration_ms': sum(durations)/1e6,
                    'mean_duration_us': np.mean(durations)/1000,
                    'median_duration_us': np.median(durations)/1000})
    summaries.sort(key=lambda row: row['sum_duration_ms'], reverse=True)
    table(directory/'operations.csv', summaries)
    for label, launches in [('gs', gs_launches), ('voxel', voxel_launches)]:
        table(directory/f'{label}_launch_geometry.csv', [
            {'blocks': blocks, 'threads_per_block': threads, 'total_launched_threads': blocks*threads,
             'calls': len(durations), 'summed_duration_ms': sum(durations)/1e6,
             'mean_duration_us': np.mean(durations)/1000, 'median_duration_us': np.median(durations)/1000}
            for (blocks, threads), durations in sorted(launches.items())])
    result = {'worlds': data['result']['world_count'], 'path': str(directory),
        'simulated_start_s': data['profile_start_simulation_s'],
        'coupling_steps': data['profile_steps'],
        'simulated_duration_s': data['profile_steps']*data['result']['config']['simulation']['mpm_dt_s'],
        'traced_window_ms': (end-start)/1e6,
        'gpu_activity_union_ms': interval_union(gpu_intervals)/1e6,
        'gpu_activity_union_pct': 100*interval_union(gpu_intervals)/(end-start),
        'kernel_union_ms': interval_union(kernel_intervals)/1e6,
        'graph_launch_api_union_ms': interval_union(launch_intervals)/1e6,
        'context_sync_api_union_ms': interval_union(sync_intervals)/1e6,
        'kernel_count': len(kernel_durations), 'median_kernel_us': float(np.median(kernel_durations)),
        'summed_kernel_ms': sum(kernel_durations)/1000,
        'scope': 'CUDA graph node tracing adds overhead; active-dig window only. Not a throughput sample.'}
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result, summaries


def analyze(root):
    profiles = sorted([profile(p.parent) for p in root.glob('n*/profile.sqlite')], key=lambda item: item[0]['worlds'])
    table(root/'profile_summary.csv', [summary for summary, _ in profiles])
    if not profiles: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    blue, orange = '#206491', '#D16D3A'
    labels = [str(summary['worlds']) for summary, _ in profiles]
    duties = [summary['gpu_activity_union_pct'] for summary, _ in profiles]
    axes[0, 0].bar(labels, duties, color=blue)
    axes[0, 0].set(title='GPU activity from traced interval union', ylabel='% of traced window', xlabel='Worlds', ylim=(0, 105))
    for i, value in enumerate(duties): axes[0, 0].text(i, value+1, f'{value:.1f}%', ha='center')
    axes[0, 1].bar(labels, [summary['median_kernel_us'] for summary, _ in profiles], color=orange)
    axes[0, 1].set(title='Typical individual kernel duration', ylabel='Median microseconds', xlabel='Worlds')
    # Exact recorded kernel names are retained in operations.csv.
    categories = [('gs_solve', 'MPM Gauss–Seidel'), ('volume_get_voxel_coords', 'Voxel coordinate extraction'),
                  ('bsr_mv', 'Sparse matrix products'), ('RadixSort', 'Radix sorting'), ('ccd_kernel', 'Rigid CCD')]
    colors = [blue, '#7E9A41', orange, '#79A9A0', '#B39EC9', '#B8B8B8']
    bottom = np.zeros(len(profiles))
    for (fragment, label), color in zip(categories+[('', 'Other kernels')], colors):
        values = []
        for summary, rows in profiles:
            matching = [r for r in rows if r['kind'] == 'KERNEL' and
                        (fragment in r['name'] if fragment else not any(f in r['name'] for f, _ in categories))]
            values.append(100*sum(r['sum_duration_ms'] for r in matching)/summary['summed_kernel_ms'])
        axes[1, 0].bar(labels, values, bottom=bottom, label=label, color=color)
        bottom += values
    axes[1, 0].set(title='Where recorded kernel time goes', ylabel='% of summed kernel durations', xlabel='Worlds')
    axes[1, 0].legend(fontsize=8, bbox_to_anchor=(1, 1))
    for label, field, color in [('CUDA graph launch', 'graph_launch_api_union_ms', blue), ('Context synchronization', 'context_sync_api_union_ms', orange)]:
        values = [100*summary[field]/summary['traced_window_ms'] for summary, _ in profiles]
        axes[1, 1].plot(labels, values, 'o-', color=color, label=label)
    axes[1, 1].set(title='CUDA API time inflated by node tracing', ylabel='% of traced window (interval union)', xlabel='Worlds')
    axes[1, 1].legend(fontsize=8)
    fig.suptitle('Active digging CUDA timeline | separate instrumented runs', fontsize=15)
    fig.text(.02, .01, '20 coupling steps at t=3.0 s. Tracing affects timing. These are activity/time shares, not SM occupancy or peak-FLOPS utilization.', fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .96))
    fig.savefig(root/'cuda_profile.png', dpi=180); fig.savefig(root/'cuda_profile.svg'); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/earth_throughput/profiles'))
    analyze(parser.parse_args().root)
