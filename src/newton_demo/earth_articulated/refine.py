"""Extra numerical-reference rollouts of selected trajectories (not search calls)."""

import copy
import json
from pathlib import Path

import numpy as np
from newton_demo.common import write_csv, write_json
from .environment import Environment
from .metrics import finite_json
from .plots import plot_run


def data_only_reference(root):
    """One extra common N=1 check of the best charged offline sample per K."""
    root = Path(root)
    records = []
    for k in [6, 8]:
        dataset = root/f'dataset_k{k}'
        if not dataset.exists(): continue
        metadata = json.loads((dataset/'metadata.json').read_text())
        best = min((row for row in metadata['rows'] if row['feasible']), key=lambda row: row['loss'])
        config = copy.deepcopy(metadata['config'])
        config['simulation']['world_count'] = 1
        target = root/f'data_only_k{k}'
        assert not (target/'metrics.json').exists(), 'Use a new root for a new data-only reference'
        env = Environment(config)
        result = env.run(np.array([best['parameters']]), save=target)
        records.append({'K': k, 'offline_batched_objective': best['loss'],
            'verification': result['metrics'][0], 'dataset_calls_already_charged': metadata['physics_calls'],
            'extra_verification_calls': 1, 'result': str(target)})
        plot_run(target)
        del env
        import gc
        gc.collect()
    write_json(root/'data_only_comparison.json', finite_json({'records': records,
        'extra_calls': len(records), 'scope': 'Additional single-world reference checks, outside the 176-call method budgets. Offline datasets are reused, not generated again.'}))
    return records


def validate(root):
    root = Path(root)
    selected = {}
    for path in sorted(root.glob('optimization_k*/**/summary.json')):
        summary = json.loads(path.read_text())
        if summary['best'] is None: continue
        key = (summary['config']['trajectory']['num_control_points'], summary['method'])
        if key not in selected or summary['best']['loss'] < selected[key][1]['best']['loss']:
            selected[key] = (path, summary)
    assert selected, 'No completed feasible searches'
    output = root/'refined_optimization'; output.mkdir(parents=True, exist_ok=True)
    assert not (output/'summary.json').exists(), 'Use a new root for a new refined-validation study'
    records = []
    env, current_k = None, None
    for (k, method), (path, summary) in sorted(selected.items()):
        config = copy.deepcopy(summary['config'])
        config['simulation']['world_count'] = 1
        # Use the exact tested numerical reference keys from the saved baseline.
        reference = json.loads((root/'refined_baseline'/'config.json').read_text())
        for key in ['grid_spacing_m', 'mpm_dt_s', 'rigid_dt_s', 'mpm_iterations', 'cells_per_world']:
            assert key in config['simulation'] and key in reference['simulation'], key
            config['simulation'][key] = reference['simulation'][key]
        if current_k != k:
            if env is not None:
                del env
                import gc
                gc.collect()
            env, current_k = Environment(config), k
        else:
            assert env.config == config, 'Method physics/config mismatch'
        target = output/f'k{k}_{method}'
        result = env.run(np.array([summary['best']['parameters']]), save=target)
        row = result['metrics'][0]
        records.append({'K': k, 'method': method, 'selected_seed': summary['seed'], 'source': str(path),
            'nominal_objective': summary['best']['loss'], 'nominal_retained_mass_kg': summary['best']['retained_mass_kg'],
            'refined_feasible': row['feasible'], 'refined_valid_physics': row['valid_physics'],
            'refined_objective': row['loss'], 'refined_retained_mass_kg': row['retained_mass_kg'],
            'refined_estimated_pump_energy_j': row['pump_energy_j'], 'refined_peak_soil_force_n': row['peak_soil_force_n'],
            'failure_reasons': ','.join(row['failure_reasons']), 'simulation_seconds': result['wall_seconds'],
            'raw_result': str(target)})
        plot_run(target)
        print(records[-1], flush=True)
    write_csv(output/'comparison.csv', records)
    write_json(output/'summary.json', finite_json({'extra_physics_calls': len(records), 'records': records,
        'baseline_reference': str(root/'refined_baseline'), 'baseline_call_count_separate': 1,
        'interpretation': 'Additional numerical sensitivity checks, not experimental ground truth or search-budget evaluations. Failed constraints preclude a feasible objective.'}))
    return records


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/earth_articulated_corrected'))
    parser.add_argument('--data-only', action='store_true')
    args = parser.parse_args()
    (data_only_reference if args.data_only else validate)(args.root)
