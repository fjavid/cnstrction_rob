"""Comparable CSV/figures from completed searches; never synthesize outcomes."""

import json
from pathlib import Path

import numpy as np
from newton_demo.common import write_csv, write_json
from .trajectory import nominal_controls


def proposal_origins(root, summaries):
    """Attribute saved proposals by replaying their seeded uniform supplements."""
    records = []
    for result in summaries:
        if result['method'] != 'surrogate' or result['best'] is None:
            continue
        config, seed = result['config'], result['seed']
        k = config['trajectory']['num_control_points']
        metadata = json.loads((root/f'dataset_k{k}'/'metadata.json').read_text())
        bounds = np.asarray(metadata['bounds'])
        rng = np.random.default_rng(seed)
        rng.uniform(.15, .85, (config['surrogate']['optimizer_restarts'], len(bounds)))
        edge = config['optimization']['interior_fraction']
        # This is the same draw order/count as optimize.surrogate_proposals.
        uniform = bounds[:, 0]+rng.uniform(edge, 1-edge, (512, len(bounds)))*np.diff(bounds, axis=1)[:, 0]
        offline = np.asarray([row['parameters'] for row in metadata['rows']])
        path = root/f'optimization_k{k}'/f'surrogate_seed{seed}'
        online = json.loads((path/'search.json').read_text())['rows']

        def matches(theta, values):
            return bool(np.any(np.all(np.abs(values-np.asarray(theta)) <= 1e-10, axis=1)))

        counts = {'Adam_iterates': 0, 'uniform_supplements': 0}
        for row in online:
            counts['uniform_supplements' if matches(row['parameters'], uniform) else 'Adam_iterates'] += 1
        theta = result['best']['parameters']
        if matches(theta, offline):
            origin = 'offline_dataset'
        else:
            assert matches(theta, np.asarray([row['parameters'] for row in online]))
            origin = 'uniform_supplements' if matches(theta, uniform) else 'Adam_iterates'
        records.append({'K': k, 'seed': seed, 'new_proposal_origin_counts': counts,
            'selected_best_origin': origin, 'verified_objective': result['best']['loss'],
            'source_summary': str(path/'summary.json')})
    write_json(root/'surrogate_candidate_origins.json', {'records': records,
        'method': 'Replay initial multistart RNG draws and then the 512 uniform supplements using saved bounds/options/seed; parameter matching tolerance1e-10. The only other online source is the Adam iterate archive. Offline matches are checked separately.',
        'scope': 'Origin attribution, not an ablation proving the contribution of gradients or uniform sampling.'})


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root)
    baseline_config = json.loads((root/'baseline'/'config.json').read_text())
    rows, summaries = [], []
    for name in ['baseline', 'phase_baseline', 'refined_baseline', 'data_only_k6', 'data_only_k8']:
        path = root/name/'metrics.json'
        if path.exists():
            result = json.loads(path.read_text())
            row = result['metrics'][0]
            rows.append({'name': name, 'method': name, 'seed': None,
                'K': result['config']['trajectory']['num_control_points'] if result['config']['trajectory']['type'] == 'spline' else None,
                'resolution': 'refined' if name == 'refined_baseline' else 'nominal',
                'feasible': row['feasible'], 'objective': row['loss'], 'retained_mass_kg': row['retained_mass_kg'],
                'estimated_pump_energy_j': row['pump_energy_j'], 'peak_soil_force_n': row['peak_soil_force_n'],
                'maximum_tracking_error_m': row['maximum_tracking_error_m'], 'search_calls_charged': 0,
                'offline_calls_charged': 0, 'new_search_calls': 0, 'verification_calls': 0,
                'cold_start_seconds': None, 'new_end_to_end_seconds': None, 'path': str(path.parent)})
            if name.startswith('data_only_'):
                dataset = json.loads((root/f'dataset_k{rows[-1]["K"]}'/'metadata.json').read_text())
                rows[-1].update(search_calls_charged=dataset['physics_calls'],
                    offline_calls_charged=dataset['physics_calls'], verification_calls=1)
    for path in sorted(root.glob('optimization_k*/**/summary.json')):
        result = json.loads(path.read_text()); summaries.append(result)
        for section in ['objective', 'excavator', 'soil', 'hydraulics']:
            assert result['config'][section] == baseline_config[section], f'Incomparable {section} in {path}; use a separate study root and matching baselines'
        k = result['config']['trajectory']['num_control_points']
        if k != baseline_config['trajectory']['num_control_points'] and not any(r['name'] == f'baseline_k{k}' for r in rows):
            nominal = result['verification'][0]
            entry = rows[0].copy()
            entry.update(name=f'baseline_k{k}', method=f'baseline_k{k}', K=k, feasible=nominal['feasible'],
                objective=nominal['loss'], retained_mass_kg=nominal['retained_mass_kg'],
                estimated_pump_energy_j=nominal['pump_energy_j'], peak_soil_force_n=nominal['peak_soil_force_n'],
                maximum_tracking_error_m=nominal['maximum_tracking_error_m'], path=str(path.parent/'verification'/'00'))
            rows.append(entry)
        row = result['best']
        rows.append({'name': path.parent.name, 'method': result['method'], 'seed': result['seed'],
            'K': result['config']['trajectory']['num_control_points'], 'resolution': 'nominal',
            'feasible': row is not None, 'objective': row['loss'] if row else None,
            'retained_mass_kg': row['retained_mass_kg'] if row else None,
            'estimated_pump_energy_j': row['pump_energy_j'] if row else None,
            'peak_soil_force_n': row['peak_soil_force_n'] if row else None,
            'maximum_tracking_error_m': row['maximum_tracking_error_m'] if row else None,
            'search_calls_charged': result['search_budget_calls'],
            'offline_calls_charged': result['offline_dataset_calls_charged'],
            'new_search_calls': result['new_search_calls'], 'verification_calls': result['verification_calls'],
            'cold_start_seconds': result['cold_start_seconds'], 'new_end_to_end_seconds': result['new_end_to_end_seconds'],
            'path': str(path.parent/'best')})
    assert summaries, 'No completed optimization outcomes to report'
    components = []
    for row in rows:
        row['best_is_nominal_fallback'] = None
        if (Path(row['path'])/'metrics.json').exists():
            result = json.loads((Path(row['path'])/'metrics.json').read_text())
            metric = result['metrics'][0]
            row.update({name: metric[name] for name in ['valid_physics', 'inner_wall_skin_mass_kg',
                'strict_cavity_plus_skin_mass_kg', 'maximum_final_bucket_wall_penetration_m', 'smoothness']})
            row['failure_reasons'] = ','.join(metric['failure_reasons'])
            if row['method'] in ['surrogate', 'cem', 'finite_difference'] and row['feasible']:
                row['best_is_nominal_fallback'] = bool(np.allclose(metric['parameters'],
                    nominal_controls(result['config'])[1:-1].ravel(), rtol=0, atol=1e-10))
            if row['feasible']:
                obj = result['config']['objective']
                terms = {'mass_term': -obj['mass_weight']*metric['retained_mass_kg']/obj['mass_ref_kg'],
                    'estimated_energy_term': obj['energy_weight']*metric['pump_energy_j']/obj['energy_ref_j'],
                    'force_term': obj['peak_force_weight']*metric['peak_soil_force_n']/obj['force_ref_n'],
                    'smoothness_term': obj['smoothness_weight']*metric['smoothness']}
                assert np.isclose(sum(terms.values()), row['objective'], rtol=1e-10, atol=1e-12)
                components.append({key: row[key] for key in ['name', 'K', 'method', 'seed', 'resolution', 'objective']} | terms)
    write_csv(root/'comparison.csv', rows)
    write_csv(root/'objective_components.csv', components)
    baseline = next(r for r in rows if r['method'] == 'baseline')
    phase = next((r for r in rows if r['method'] == 'phase_baseline' and r['feasible']), None)
    colors = {'surrogate': 'tab:blue', 'cem': 'tab:orange', 'finite_difference': 'tab:green'}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for row in rows:
        if row['method'] not in colors or not row['feasible'] or row['K'] != 6: continue
        label = row['method'] if row['seed'] == 3 else None
        axes[0].scatter(row['estimated_pump_energy_j'], row['retained_mass_kg'], color=colors[row['method']], label=label)
        axes[1].scatter(row['new_end_to_end_seconds'], row['objective'], color=colors[row['method']], label=label)
        axes[2].scatter(row['cold_start_seconds'], row['objective'], color=colors[row['method']], label=label)
    axes[0].scatter(baseline['estimated_pump_energy_j'], baseline['retained_mass_kg'], marker='*', s=120, color='black', label='Nominal baseline')
    if phase:
        axes[0].scatter(phase['estimated_pump_energy_j'], phase['retained_mass_kg'], marker='D', color='purple', label='Fixed phase baseline')
    axes[0].set(xlabel='Estimated pump input [J]', ylabel='Final retained mass [kg]')
    for ax, title in zip(axes[1:], ['New wall time incl. checks [s]', 'Cold-start wall time incl. data/train [s]']):
        ax.axhline(baseline['objective'], color='black', linestyle='--', label='Baseline objective')
        if phase:
            ax.axhline(phase['objective'], color='purple', linestyle=':', label='Fixed phase objective')
        ax.set(xlabel=title, ylabel='Verified objective (lower is better)')
    axes[0].legend(fontsize=8)
    fig.suptitle('K6 common single-world verification; energy is a model estimate')
    fig.tight_layout(); fig.savefig(root/'optimization_comparison.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for result in summaries:
        if result['config']['trajectory']['num_control_points'] != 6: continue
        directory = root/'optimization_k6'/f'{result["method"]}_seed{result["seed"]}'
        import csv
        trace = list(csv.DictReader((directory/'convergence.csv').open()))
        ax.plot([int(r['charged_calls']) for r in trace],
                [float(r['best_batched_feasible_loss']) if r['best_batched_feasible_loss'] else np.nan for r in trace],
                color=colors[result['method']], alpha=.6, label=result['method'] if result['seed'] == 3 else None)
        if result['best']:
            ax.scatter(result['total_calls_charged'], result['best']['loss'], color=colors[result['method']], marker='*')
    ax.axhline(baseline['objective'], color='black', linestyle='--', label='Nominal baseline')
    if phase:
        ax.axhline(phase['objective'], color='purple', linestyle=':', label='Fixed phase baseline')
    ax.set(xlabel='Charged Newton world-rollout calls (offline data included)', ylabel='Best feasible objective',
           title='Lines: batched search; stars: common N=1 checks (8 extra calls)')
    ax.legend(); fig.tight_layout(); fig.savefig(root/'objective_convergence.png', dpi=150); plt.close(fig)
    accepted = [row for row in rows if row['feasible'] and row['resolution'] == 'nominal']
    fig, ax = plt.subplots(figsize=(11, max(4, .4*len(accepted))))
    labels = [f"K{row['K']} {row['name']}" if row['K'] is not None else row['name'] for row in accepted]
    cavity = np.array([row['retained_mass_kg'] for row in accepted])
    skin = np.array([row['inner_wall_skin_mass_kg'] for row in accepted])
    ax.barh(labels, cavity, label='Strict cavity: objective metric')
    ax.barh(labels, skin, left=cavity, label='Inner-wall skin: excluded diagnostic')
    ax.invert_yaxis()
    ax.set(xlabel='Terminal particle mass [kg]', title='Nominal preset: accepted runs; expanded count is not calibrated payload')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(root/'payload_definitions.png', dpi=150); plt.close(fig)
    # Count physical dataset reuse once per distinct checkpoint for this cohort.
    offline = {}
    for result in summaries:
        if result['offline_dataset_calls_charged']:
            offline[result['checkpoint']] = result['offline_dataset_calls_charged']
    accounting = {'completed_searches': len(summaries),
        'sum_cold_start_calls_charged': sum(r['total_calls_charged'] for r in summaries),
        'unique_offline_calls': sum(offline.values()),
        'new_search_calls': sum(r['new_search_calls'] for r in summaries),
        'verification_calls': sum(r['verification_calls'] for r in summaries),
        'actual_unique_calls_for_this_optimization_cohort': sum(offline.values())+sum(r['new_search_calls']+r['verification_calls'] for r in summaries),
        'excluded': 'Baselines (including data-only N=1 rechecks), tuning, sensitivity, scaling, regression tests and refined validation are separate experiments, not hidden search calls.'}
    write_json(root/'optimization_accounting.json', accounting)
    grouped = []
    for k in sorted(set(r['K'] for r in rows if r['method'] in colors)):
        for method in colors:
            selected = [r for r in rows if r['K'] == k and r['method'] == method]
            if not selected: continue
            safe = [r for r in selected if r['feasible']]
            own_nominal = next((r for r in rows if r['name'] == f'baseline_k{k}'), baseline)
            grouped.append({'K': k, 'method': method, 'seeds': len(selected), 'feasible_results': len(safe),
                'nominal_fallback_count': sum(bool(r['best_is_nominal_fallback']) for r in safe),
                'own_nominal_feasible': own_nominal['feasible'],
                'improved_over_own_nominal': (sum(r['objective'] < own_nominal['objective']-1e-8 for r in safe)
                                             if own_nominal['feasible'] else None),
                'improved_over_k6_baseline': sum(r['objective'] < baseline['objective']-1e-8 for r in safe),
                'mean_verified_objective': float(np.mean([r['objective'] for r in safe])) if safe else None,
                'std_verified_objective': float(np.std([r['objective'] for r in safe])) if safe else None,
                'mean_cold_seconds': float(np.mean([r['cold_start_seconds'] for r in selected])),
                'mean_new_seconds': float(np.mean([r['new_end_to_end_seconds'] for r in selected]))})
    write_csv(root/'method_summary.csv', grouped)
    write_csv(root/'proposal_feasibility.csv', [{'K': result['config']['trajectory']['num_control_points'],
        'method': result['method'], 'seed': result['seed'], 'new_calls': result['new_search_calls'],
        'new_valid_physics': round(result['new_search_calls']*result['proposal_valid_physics_fraction']),
        'new_fully_feasible': round(result['new_search_calls']*result['proposal_true_feasible_fraction']),
        'verification_calls': result['verification_calls'],
        'verification_feasible': sum(row['feasible'] for row in result['verification'])} for result in summaries])
    proposal_origins(root, summaries)
    return rows


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/earth_articulated_corrected'))
    report(parser.parse_args().root)
