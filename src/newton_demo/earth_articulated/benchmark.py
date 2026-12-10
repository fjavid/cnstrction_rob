"""Sequential, isolated-process A100 scaling and numerical sensitivity measurements."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from newton_demo.common import write_csv, write_json
from .config import load_config
from .metrics import finite_json


def case(config, output, repeats):
    from .environment import Environment
    output.mkdir(parents=True, exist_ok=True)
    with (output/'gpu_memory.csv').open('w') as stream:
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits',
                                    '--loop-ms=200'], stdout=stream, stderr=subprocess.DEVNULL)
        try:
            env = Environment(config)
            records = []
            for repeat in range(repeats):
                result = env.run(save=output/'last_rollout' if repeat == repeats-1 else None)
                result['repeat'] = repeat
                records.append(result)
                write_json(output/'records.json', finite_json(records))
                print(f"repeat={repeat} worlds={env.worlds} seconds={result['wall_seconds']:.4f}", flush=True)
                assert all(row['valid_physics'] for row in result['metrics']), 'Invalid physics; inspect metrics'
        finally:
            sampler.terminate()
            sampler.wait()
    samples = [int(x) for x in (output/'gpu_memory.csv').read_text().splitlines() if x.strip().isdigit()]
    write_json(output/'memory.json', {'whole_device_peak_mib': max(samples), 'sampling_interval_ms': 200,
                                     'includes': 'CUDA context, setup, physics, host metric stage'})


def run_child(config, output, repeats):
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'input.json', config)
    command = [sys.executable, '-u', '-m', 'newton_demo.earth_articulated.benchmark', '--case',
               '--config', str(output/'input.json'), '--output', str(output), '--repeats', str(repeats)]
    with (output/'run.log').open('w') as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    result = {'name': output.name, 'command': command, 'returncode': process.returncode,
              'status': 'ok' if process.returncode == 0 else 'failed'}
    write_json(output/'command.json', result)
    if process.returncode == 0:
        result.update(records=json.loads((output/'records.json').read_text()),
                      memory=json.loads((output/'memory.json').read_text()))
    return result


def benchmark(config, output, counts=(1, 2, 4, 8, 16, 32, 64), repeats=3, mode='all'):
    import copy
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if mode == 'report':
        results = json.loads((output/'summary.json').read_text())
        report(output, results)
        return results
    config = copy.deepcopy(config)
    config['visualization']['viewer'] = 'null'
    results = {'scaling': [], 'sensitivity': []}
    if mode in ('all', 'scaling'):
        assert repeats >= 3, 'Report scaling from at least three repetitions'
        for count in counts:
            settings = copy.deepcopy(config)
            settings['simulation']['world_count'] = count
            item = run_child(settings, output/f'worlds_{count}', repeats)
            item['world_count'] = count
            results['scaling'].append(item)
            write_json(output/'summary.json', results)
            print(item['name'], item['status'], flush=True)
            if item['status'] != 'ok': break
    if mode in ('all', 'sensitivity'):
        cases = [
            ('grid_60mm', {'grid_spacing_m': .06}),
            ('grid_40mm', {'grid_spacing_m': .04}),
            ('grid_30mm', {'grid_spacing_m': .03, 'cells_per_world': 32768}),
            ('coupling_10ms', {'mpm_dt_s': .01}),
            ('coupling_2p5ms', {'mpm_dt_s': .0025}),
            ('rigid_2p5ms', {'rigid_dt_s': .0025}),
            ('rigid_0p625ms', {'rigid_dt_s': .000625}),
            ('iterations_100', {'mpm_iterations': 100}),
            ('hold_2p8s', {'hold_s': 2.8}),
        ]
        for name, changes in cases:
            settings = copy.deepcopy(config)
            settings['simulation'].update(world_count=1, **changes)
            item = run_child(settings, output/name, 1)
            results['sensitivity'].append(item)
            write_json(output/'summary.json', results)
            print(item['name'], item['status'], flush=True)
    report(output, results)
    return results


def report(output, results):
    """Regenerate tables/figures from saved runs without another physics call."""
    output = Path(output)
    rows = []
    successful = [item for item in results['scaling'] if item['status'] == 'ok']
    single = next((item for item in successful if item['world_count'] == 1), None)
    if single:
        t1 = np.median([r['wall_seconds'] for r in single['records']])
        for item in successful:
            n, records = item['world_count'], item['records']
            times = [r['wall_seconds'] for r in records]
            tn = np.median(times)
            rows.append({'worlds': n, 'median_seconds': tn, 'min_seconds': min(times), 'max_seconds': max(times),
                'rollouts_per_second': n/tn, 'speedup_N_T1_over_TN': n*t1/tn,
                'coupling_world_steps_per_second': np.median([r['coupling_world_steps_per_second'] for r in records]),
                'rigid_world_steps_per_second': np.median([r['rigid_world_steps_per_second'] for r in records]),
                'setup_seconds': records[0]['setup_seconds'],
                'host_copy_metric_seconds': np.median([r['host_copy_and_metric_seconds'] for r in records]),
                'warp_pool_peak_mib': max(r['warp_pool_peak_bytes'] for r in records)/2**20,
                'whole_device_peak_mib': item['memory']['whole_device_peak_mib'],
                'valid_world_fraction': np.mean([m['valid_physics'] for r in records for m in r['metrics']]),
                'true_feasible_fraction': np.mean([m['feasible'] for r in records for m in r['metrics']]),
                'mean_retained_mass_kg': np.mean([m['retained_mass_kg'] for r in records for m in r['metrics']]),
                'std_retained_mass_kg': np.std([m['retained_mass_kg'] for r in records for m in r['metrics']])})
        write_csv(output/'scaling.csv', rows)
    sensitivity = []
    for item in results['sensitivity']:
        records = item.get('records')
        diagnostic = output/item['name']/'records.json'
        if records is None and diagnostic.exists():
            records = json.loads(diagnostic.read_text())
        if not records:
            sensitivity.append({'case': item['name'], 'status': 'failed', 'retained_mass_kg': None,
                'estimated_pump_energy_j': None, 'peak_soil_force_n': None, 'tracking_error_m': None,
                'feasible': False, 'failure_reasons': 'execution failure; inspect run.log', 'seconds': None})
            continue
        r = records[0]
        m = r['metrics'][0]
        valid = m['valid_physics']
        sensitivity.append({'case': item['name'], 'status': 'valid' if valid else 'failed',
            'retained_mass_kg': m['retained_mass_kg'] if valid else None,
            'estimated_pump_energy_j': m['pump_energy_j'] if valid else None,
            'peak_soil_force_n': m['peak_soil_force_n'] if valid else None,
            'tracking_error_m': m['maximum_tracking_error_m'] if valid else None, 'feasible': m['feasible'],
            'failure_reasons': ','.join(m['failure_reasons']), 'seconds': r['wall_seconds']})
    if sensitivity: write_csv(output/'sensitivity.csv', sensitivity)
    plot(output, rows, sensitivity)


def plot(output, rows, sensitivity):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if rows:
        n = [r['worlds'] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        for ax, field, label in zip(axes, ['rollouts_per_second', 'speedup_N_T1_over_TN', 'whole_device_peak_mib'],
                                  ['Completed rollouts / second', 'Speedup N × T1 / TN', 'Whole GPU peak memory (MiB)']):
            ax.plot(n, [r[field] for r in rows], 'o-')
            ax.set(xlabel='Independent overlapping worlds', ylabel=label, xscale='log', xticks=n)
            ax.set_xticklabels(n)
        fig.suptitle('A100; headless; median of ≥3 runs; reset/control/physics/logging included')
        fig.tight_layout(); fig.savefig(output/'scaling.png', dpi=150); plt.close(fig)
    if sensitivity:
        valid = [r for r in sensitivity if r['status'] == 'valid']
        failed = ', '.join(r['case'] for r in sensitivity if r['status'] != 'valid')
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, field, label in zip(axes, ['retained_mass_kg', 'estimated_pump_energy_j', 'peak_soil_force_n'],
                                  ['Retained mass (kg)', 'Estimated pump input (J)', 'Peak soil force (N)']):
            ax.bar([r['case'] for r in valid], [r[field] for r in valid])
            ax.set_ylabel(label); ax.tick_params(axis='x', rotation=65)
        title = 'Numerical sensitivity; finer simulation is not experimental ground truth'
        if failed: title += f'\nFailed physics excluded from values: {failed}; see sensitivity.csv'
        fig.suptitle(title, fontsize=11)
        fig.tight_layout(); fig.savefig(output/'sensitivity.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--output', type=Path, default=Path('results/earth_articulated_corrected/benchmark'))
    parser.add_argument('--world-counts', default='1,2,4,8,16,32,64')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--mode', choices=['all', 'scaling', 'sensitivity', 'report'], default='all')
    parser.add_argument('--case', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.case:
        case(config, args.output, args.repeats)
    else:
        benchmark(config, args.output, [int(x) for x in args.world_counts.split(',')], args.repeats, args.mode)
