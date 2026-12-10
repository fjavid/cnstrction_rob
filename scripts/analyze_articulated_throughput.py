"""Reproduce throughput/resource tables and figures from saved measurements."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def table(path, rows):
    if not rows: return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def window_average(times, values, start, end):
    """Duration-weighted, linearly interpolated samples on the covered interval.

    Do not extrapolate past the first/last sample or treat samples as independent
    instantaneous GPU counters. Return coverage separately for the audit.
    """
    times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    assert end > start and len(times) >= 2 and np.all(np.diff(times) > 0)
    left, right = max(start, times[0]), min(end, times[-1])
    assert right > left, 'No telemetry overlaps simulation window'
    x = np.r_[left, times[(times > left) & (times < right)], right]
    return float(np.trapezoid(np.interp(x, times, values), x)/(right-left)), (right-left)/(end-start)


def interval_union(intervals):
    """Union duration for GPU activity, avoiding overlap double counting."""
    if not intervals: return 0
    intervals = sorted(intervals)
    start, end = intervals[0]; total = 0
    for a, b in intervals[1:]:
        assert b >= a
        if a > end:
            total += end-start; start, end = a, b
        else: end = max(end, b)
    return total+end-start


def telemetry(path, window):
    with Path(path).open() as stream: rows = list(csv.DictReader(stream))
    times = np.array([int(row['monotonic_ns']) for row in rows], dtype=np.int64)
    origin = times[0]
    seconds = (times-origin)/1e9
    start, end = (window['start_ns']-origin)/1e9, (window['end_ns']-origin)/1e9
    results = {}
    for field in ['gpu_busy_pct', 'gpu_memory_busy_pct', 'gpu_memory_mib', 'gpu_power_w',
                  'sm_clock_mhz', 'temperature_c', 'host_busy_pct', 'host_steal_pct',
                  'host_memory_used_mib', 'process_rss_mib']:
        values = [float(row[field]) for row in rows]
        average, coverage = window_average(seconds, values, start, end)
        results['mean_'+field] = average
    selected = [row for row, t in zip(rows, seconds) if start <= t <= end]
    assert selected
    results.update(telemetry_coverage_fraction=coverage,
        sampled_peak_gpu_memory_mib=max(float(row['gpu_memory_mib']) for row in selected),
        sampled_peak_process_rss_mib=max(float(row['process_rss_mib']) for row in selected),
        whole_process_sampled_peak_gpu_memory_mib=max(float(row['gpu_memory_mib']) for row in rows),
        clock_event_reasons=','.join(str(n) for n in sorted(set(int(row['clock_event_reasons']) for row in selected))))
    assert coverage >= .999999, 'Sampler must bracket the entire simulation window'
    return results


def collect(root):
    rows, physical = [], []
    for path in sorted((root/'runs').glob('*/status.json')):
        status = read(path)
        measurement = path.parent/'measurement.json'
        if not measurement.exists(): continue
        data = read(measurement); result, win = data['result'], data['simulation_window']
        n = result['world_count']
        valid = sum(m['valid_physics'] for m in result['metrics'])
        feasible = sum(m['feasible'] for m in result['metrics'])
        row = {'case': status['case']['name'], 'repeat': status['repeat'], 'worlds': n,
            'graph': result['config']['simulation']['cuda_graph'], 'affinity_threads': len(data['affinity']),
            'monitored': status['telemetry'], 'process_ok': status['returncode'] == 0 and status['sampler_returncode'] in [None, 0],
            'valid_worlds': valid, 'feasible_worlds': feasible, 'physics_accepted': valid == feasible == n,
            'simulation_seconds': result['wall_seconds'], 'run_end_to_end_seconds': data['run_end_to_end_seconds'],
            'setup_seconds': result['setup_seconds'], 'host_copy_metric_seconds': result['host_copy_and_metric_seconds'],
            'rollouts_per_second': n/result['wall_seconds'], 'end_to_end_rollouts_per_second': n/data['run_end_to_end_seconds'],
            'mpm_world_steps_per_second': result['coupling_world_steps_per_second'],
            'rigid_world_steps_per_second': result['rigid_world_steps_per_second'],
            'cpu_core_equivalents': win['cpu_core_equivalents'], 'cpu_vm_capacity_pct': win['cpu_full_vm_capacity_pct'],
            'timer_relative_difference': win['timer_relative_difference'], 'profiled': data['profiled'], 'path': str(path.parent)}
        sampled = telemetry(path.parent/'telemetry.csv', win) if status['telemetry'] else {}
        for field in ['gpu_busy_pct', 'gpu_memory_busy_pct', 'gpu_memory_mib', 'gpu_power_w', 'sm_clock_mhz',
                      'temperature_c', 'host_busy_pct', 'host_steal_pct', 'host_memory_used_mib', 'process_rss_mib']:
            row['mean_'+field] = sampled.get('mean_'+field)
        for field in ['telemetry_coverage_fraction', 'sampled_peak_gpu_memory_mib', 'sampled_peak_process_rss_mib',
                      'whole_process_sampled_peak_gpu_memory_mib', 'clock_event_reasons']:
            row[field] = sampled.get(field)
        row['estimated_device_electrical_j_per_rollout'] = (row['mean_gpu_power_w']*win['seconds']/n if sampled else None)
        rows.append(row)
        physical.extend({'case': row['case'], **m} for m in result['metrics'])
    table(root/'measurements.csv', rows)
    groups = []
    for case in sorted(set(row['case'] for row in rows)):
        selected = [row for row in rows if row['case'] == case]
        accepted = all(row['process_ok'] and row['physics_accepted'] and not row['profiled'] for row in selected)
        summary = {key: selected[0][key] for key in ['case', 'worlds', 'graph', 'affinity_threads', 'monitored']}
        summary.update(repeats=len(selected), accepted=accepted, valid_worlds=sum(row['valid_worlds'] for row in selected),
                       feasible_worlds=sum(row['feasible_worlds'] for row in selected))
        for field in ['simulation_seconds', 'rollouts_per_second', 'run_end_to_end_seconds', 'end_to_end_rollouts_per_second',
                      'mpm_world_steps_per_second', 'cpu_core_equivalents', 'cpu_vm_capacity_pct',
                      'mean_gpu_busy_pct', 'mean_gpu_memory_busy_pct', 'mean_gpu_power_w', 'mean_sm_clock_mhz',
                      'mean_temperature_c', 'mean_host_busy_pct', 'mean_host_steal_pct', 'mean_process_rss_mib',
                      'estimated_device_electrical_j_per_rollout', 'telemetry_coverage_fraction']:
            values = [row[field] for row in selected if row[field] is not None]
            summary[field] = statistics.median(values) if values else None
        summary['minimum_seconds'] = min(row['simulation_seconds'] for row in selected)
        summary['maximum_seconds'] = max(row['simulation_seconds'] for row in selected)
        summary['sampled_peak_gpu_memory_mib'] = max((row['sampled_peak_gpu_memory_mib'] for row in selected if row['monitored']), default=None)
        summary['sampled_peak_process_rss_mib'] = max((row['sampled_peak_process_rss_mib'] for row in selected if row['monitored']), default=None)
        groups.append(summary)
    table(root/'case_summary.csv', groups)
    physical_summary = []
    for case in sorted(set(row['case'] for row in physical)):
        selected = [row for row in physical if row['case'] == case]
        masses = [row['retained_mass_kg'] for row in selected]
        physical_summary.append({'case': case, 'world_rollouts': len(selected),
            'particles_per_world': selected[0]['mass_reconciliation']['all_particles']['total_particle_count'],
            'retained_mass_min_kg': min(masses), 'retained_mass_median_kg': statistics.median(masses),
            'retained_mass_max_kg': max(masses),
            'maximum_tracking_error_mm': 1000*max(row['maximum_tracking_error_m'] for row in selected),
            'maximum_wall_penetration_mm': 1000*max(row['maximum_final_bucket_wall_penetration_m'] for row in selected),
            'maximum_escaped_mass_kg': max(row['escaped_mass_kg'] for row in selected),
            'maximum_hold_closed_wall_crossing_mass_kg': max(row['hold_closed_wall_crossing_mass_kg'] for row in selected)})
    table(root/'physical_summary.csv', physical_summary)
    if (root/'protocol.json').exists():
        protocol = read(root/'protocol.json')
        expected = {(item['case']['name'], item['repeat']) for item in protocol['schedule']}
        completed = {(row['case'], row['repeat']) for row in rows
                     if row['process_ok'] and row['physics_accepted'] and not row['profiled']}
        idle_coverage = {}
        for name in ['idle_before', 'idle_after']:
            path = root/f'{name}.csv'
            if path.exists():
                with path.open() as stream: samples = list(csv.DictReader(stream))
                idle_coverage[name] = ((int(samples[-1]['monotonic_ns'])-int(samples[0]['monotonic_ns']))/1e9 if len(samples) > 1 else 0)
            else: idle_coverage[name] = 0
        completion = {'complete': expected == completed and min(idle_coverage.values()) >= 29,
                      'expected_runs': len(expected), 'accepted_runs': len(completed),
                      'idle_baseline_coverage_seconds': idle_coverage,
                      'missing_or_rejected': sorted(expected-completed),
                      'unexpected': sorted(completed-expected)}
        (root/'completion.json').write_text(json.dumps(completion, indent=2)+'\n')
    return rows, groups


def figures(root, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    hardware = read(root/'hardware.json')
    main = sorted([r for r in groups if r['case'].startswith('graph_on_n') and r['accepted']], key=lambda r: r['worlds'])
    if not main or not any(r['worlds'] == 1 for r in main): return
    baseline = next(r for r in main if r['worlds'] == 1)
    n = np.array([r['worlds'] for r in main]); t = np.array([r['simulation_seconds'] for r in main]); rate = n/t
    speedup = n*baseline['simulation_seconds']/t
    complete = (read(root/'completion.json')['complete'] if (root/'completion.json').exists() else False)
    suffix = '' if complete else ' — preliminary, repetitions incomplete'
    config = read(root/'frozen_config.json')
    simulated_seconds = sum(config['simulation'][key] for key in ['settle_s', 'hold_s'])+config['trajectory']['duration_s']
    blue, orange = '#206491', '#D16D3A'
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    lower = rate-n/np.array([r['maximum_seconds'] for r in main]); upper = n/np.array([r['minimum_seconds'] for r in main])-rate
    axes[0, 0].errorbar(n, rate, yerr=[lower, upper], fmt='o-', capsize=4, color=blue)
    winner = int(np.argmax(rate)); axes[0, 0].scatter(n[winner], rate[winner], s=130, facecolors='none', edgecolors=orange, linewidth=2)
    axes[0, 0].set(title='Aggregate simulation throughput', ylabel='Completed world rollouts / second', ylim=(0, None))
    axes[0, 1].plot(n, t, 'o-', color=blue, label='Simulation window')
    axes[0, 1].plot(n, [r['run_end_to_end_seconds'] for r in main], 's--', color=orange, label='Run incl. preparation / metrics')
    axes[0, 1].set(title='Latency of one batch', ylabel='Wall seconds'); axes[0, 1].legend(fontsize=8)
    axes[1, 0].plot(n, speedup/n*100, 'o-', color=blue)
    axes[1, 0].axhline(100, color='.6', ls=':'); axes[1, 0].set(title='Parallel efficiency', ylabel='% of ideal linear speedup', ylim=(0, 105))
    axes[1, 1].plot(n, [r['estimated_device_electrical_j_per_rollout'] for r in main], 'o-', color=orange)
    axes[1, 1].set(title='Whole-GPU electrical cost (includes idle)', ylabel='Estimated device joules / rollout')
    for ax in axes.flat:
        ax.set(xlabel='Independent worlds', xscale='log', xticks=n); ax.set_xticklabels(n, rotation=45, ha='right'); ax.grid(alpha=.2)
    fig.suptitle(f'A100 articulated excavation | {simulated_seconds:g} s simulation | CUDA graphs'+suffix, fontsize=14)
    fig.text(.02, .01, 'Median and min–max repeats; setup excluded. GPU electrical energy is unrelated to simulated hydraulic energy.', fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .96)); fig.savefig(root/'throughput.png', dpi=180); fig.savefig(root/'throughput.svg'); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(n, [r['sampled_peak_gpu_memory_mib']/1024 for r in main], 'o-', color=blue)
    axes[0, 0].axhline(hardware['gpu_memory_bytes']/2**30, ls='--', color=orange, label='Assigned GPU capacity')
    axes[0, 0].set(title='Whole-device GPU memory (includes idle)', ylabel='GiB', ylim=(0, None)); axes[0, 0].legend(fontsize=8)
    axes[0, 1].plot(n, [r['cpu_core_equivalents'] for r in main], 'o-', color=blue)
    axes[0, 1].axhline(len(hardware['cpu_affinity']), ls='--', color=orange, label='Available vCPUs')
    axes[0, 1].set(title='Process CPU time, including driver wait', ylabel='CPU-thread equivalents', ylim=(0, None)); axes[0, 1].legend(fontsize=8)
    axes[1, 0].plot(n, [r['mean_gpu_power_w'] for r in main], 'o-', color=blue)
    axes[1, 0].axhline(hardware['gpu_power_limit_w'], ls='--', color=orange, label='Device power limit')
    axes[1, 0].set(title='Whole-device electrical power', ylabel='Mean watts', ylim=(0, None)); axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(n, [r['mean_gpu_busy_pct'] for r in main], 'o-', color=blue, label='Kernel-active time')
    axes[1, 1].plot(n, [r['mean_gpu_memory_busy_pct'] for r in main], 's--', color=orange, label='Memory-active time')
    axes[1, 1].set(title='NVML activity, not FLOPS / bandwidth utilization', ylabel='Rolling activity %', ylim=(0, 105)); axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.set(xlabel='Independent worlds', xscale='log', xticks=n); ax.set_xticklabels(n, rotation=45, ha='right'); ax.grid(alpha=.2)
    fig.suptitle('Measured use versus assigned hardware capacity'+suffix, fontsize=14)
    fig.text(.02, .01, f"VM exposes {hardware['cpu_logical_count']} vCPUs and {hardware['host_memory_bytes']/2**30:.2f} GiB RAM. Low allocation does not exclude bandwidth limits.", fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .96)); fig.savefig(root/'hardware_capacity.png', dpi=180); fig.savefig(root/'hardware_capacity.svg'); plt.close(fig)
    controls = [r for r in groups if r['accepted'] and (r['worlds'] in [1, 32])]
    if controls:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, count in zip(axes, [1, 32]):
            selected = [r for r in controls if r['worlds'] == count]
            if not selected:
                ax.set(title=f'{count} worlds: no accepted runs yet'); ax.axis('off'); continue
            labels = [r['case'].replace(f'_n{count}', '').replace('_', ' ') for r in selected]
            rates = [r['rollouts_per_second'] for r in selected]
            lower = [rate-r['worlds']/r['maximum_seconds'] for rate, r in zip(rates, selected)]
            upper = [r['worlds']/r['minimum_seconds']-rate for rate, r in zip(rates, selected)]
            ax.barh(labels, rates, xerr=[lower, upper], capsize=4,
                    color=[blue if r['graph'] else orange for r in selected])
            ax.set(title=f'{count} {"world" if count == 1 else "worlds"}: controlled comparisons', xlabel='World rollouts / second')
            for i, value in enumerate(rates): ax.text(value, i, f' {value:.3f}', va='center', fontsize=9)
            ax.set_xlim(0, max(rates)*1.2); ax.grid(axis='x', alpha=.2)
        fig.suptitle('CUDA graphs, CPU affinity and monitoring controls'+suffix, fontsize=13)
        fig.tight_layout(); fig.savefig(root/'graph_cpu_controls.png', dpi=180)
        fig.savefig(root/'graph_cpu_controls.svg'); plt.close(fig)


def capacity_figure(root):
    if not (root/'capacity_calibration.json').exists(): return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    calibration, vendor = read(root/'capacity_calibration.json'), read(root/'vendor_capacity.json')
    rows = calibration['rows']
    gpu = next(row for row in rows if row['kind'] == 'gpu_fp32_gemm')
    copy = next(row for row in rows if row['kind'] == 'gpu_device_copy')
    cpu = [row for row in rows if row['kind'] == 'cpu_fp32_gemm']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    blue, orange = '#206491', '#D16D3A'
    axes[0].bar(['Measured GEMM', 'Vendor peak'], [gpu['median_tflops'], vendor['vendor_nominal_fp32_tflops']], color=[blue, orange])
    axes[0].set(title='GPU dense FP32 (TF32 disabled)', ylabel='TFLOPS')
    axes[1].bar(['Measured copy', 'Vendor HBM2'], [copy['median_read_plus_write_gb_s'], vendor['vendor_nominal_hbm_bandwidth_gb_s']], color=[blue, orange])
    axes[1].set(title='GPU copy: read + write traffic', ylabel='GB/s, decimal')
    axes[2].bar([str(row['threads']) for row in cpu], [row['median_tflops'] for row in cpu], color=blue)
    axes[2].set(title='CPU dense FP32 on this VM', ylabel='TFLOPS', xlabel='PyTorch threads')
    for ax, selected in zip(axes, [[gpu], [copy], cpu]):
        for i, row in enumerate(selected):
            work = (2*row['payload_bytes']/1e9 if row['kind'] == 'gpu_device_copy' else 2*row['matrix_size']**3/1e12)
            rates = work/np.array(row['seconds'])
            median = np.median(rates)
            ax.errorbar(i, median, yerr=[[median-min(rates)], [max(rates)-median]], color='black', capsize=4)
            ax.text(i, max(rates)*1.02, f'{median:.2f}', ha='center', fontsize=9)
        ax.set_ylim(0, ax.get_ylim()[1]*1.12); ax.grid(axis='y', alpha=.2)
    fig.suptitle('Separate hardware reference workloads — not measured physics utilization', fontsize=14)
    fig.text(.02, .01, f"Median and min–max of {calibration['repeats']} repetitions. Copy buffers exceed L2; CPU topology and scheduling are virtualized.", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .94))
    fig.savefig(root/'capacity_calibration.png', dpi=180); fig.savefig(root/'capacity_calibration.svg'); plt.close(fig)


def summarize(root, groups):
    if not (root/'completion.json').exists() or not read(root/'completion.json')['complete']: return
    cases = {row['case']: row for row in groups}
    main = sorted([row for row in groups if row['case'].startswith('graph_on_n')], key=lambda row: row['worlds'])
    best = max(main, key=lambda row: row['rollouts_per_second'])
    baseline = cases['graph_on_n1']
    hardware = read(root/'hardware.json')
    results = {'best_tested_world_count': best['worlds'],
        'best_rollouts_per_second': best['rollouts_per_second'],
        'speedup_over_single_world': best['rollouts_per_second']/baseline['rollouts_per_second'],
        'parallel_efficiency_pct': 100*best['rollouts_per_second']/baseline['rollouts_per_second']/best['worlds'],
        'best_batch_median_seconds': best['simulation_seconds'],
        'best_mpm_world_steps_per_second': best['mpm_world_steps_per_second'],
        'best_sampled_gpu_memory_gib': best['sampled_peak_gpu_memory_mib']/1024,
        'best_gpu_memory_capacity_pct': 100*best['sampled_peak_gpu_memory_mib']*2**20/hardware['gpu_memory_bytes'],
        'best_cpu_vm_capacity_pct': best['cpu_vm_capacity_pct'],
        'best_mean_gpu_power_w': best['mean_gpu_power_w'],
        'best_power_limit_pct': 100*best['mean_gpu_power_w']/hardware['gpu_power_limit_w'],
        'largest_batch_worlds': main[-1]['worlds'],
        'largest_batch_rollouts_per_second': main[-1]['rollouts_per_second'],
        'largest_vs_best_throughput_change_pct': 100*(main[-1]['rollouts_per_second']/best['rollouts_per_second']-1),
        'largest_gpu_memory_gib': main[-1]['sampled_peak_gpu_memory_mib']/1024,
        'largest_gpu_memory_capacity_pct': 100*main[-1]['sampled_peak_gpu_memory_mib']*2**20/hardware['gpu_memory_bytes'],
        'largest_process_rss_gib': main[-1]['sampled_peak_process_rss_mib']/1024,
        'largest_process_ram_capacity_pct': 100*main[-1]['sampled_peak_process_rss_mib']*2**20/hardware['host_memory_bytes']}
    for n in [1, 32]:
        if f'graph_off_n{n}' in cases:
            results[f'cuda_graph_speedup_n{n}'] = cases[f'graph_off_n{n}']['simulation_seconds']/cases[f'graph_on_n{n}']['simulation_seconds']
    if 'one_cpu_n32' in cases:
        results['one_cpu_n32_latency_change_pct'] = 100*(cases['one_cpu_n32']['simulation_seconds']/cases['graph_on_n32']['simulation_seconds']-1)
    if 'unmonitored_n1' in cases:
        results['monitoring_n1_latency_change_pct'] = 100*(baseline['simulation_seconds']/cases['unmonitored_n1']['simulation_seconds']-1)
    results['idle_last_ten_seconds'] = {}
    for name in ['idle_before', 'idle_after']:
        with (root/f'{name}.csv').open() as stream: samples = list(csv.DictReader(stream))
        cutoff = int(samples[-1]['monotonic_ns'])-10_000_000_000
        selected = [sample for sample in samples if int(sample['monotonic_ns']) >= cutoff]
        results['idle_last_ten_seconds'][name] = {field: statistics.median(float(row[field]) for row in selected)
            for field in ['gpu_power_w', 'gpu_busy_pct', 'gpu_memory_mib', 'sm_clock_mhz']}
    results['scope'] = 'Completed frozen schedule; medians of repetitions. Capacity ratios are allocation, CPU time and power, not peak arithmetic utilization.'
    (root/'derived_summary.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/earth_throughput'))
    args = parser.parse_args()
    rows, groups = collect(args.root)
    figures(args.root, groups)
    capacity_figure(args.root)
    summarize(args.root, groups)
    print(f'Analyzed {len(rows)} completed runs / {len(groups)} cases')
