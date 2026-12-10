"""Budgeted Newton searches and surrogate-only autodiff, with common N=1 checks."""

import copy
from collections import Counter
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from newton_demo.common import write_json, write_csv
from .dataset import label_values, output_limits, feasible_predictions
from .environment import Environment
from .metrics import loss, finite_json
from .trajectory import parameter_bounds, nominal_controls, prepare
from .surrogate import load_models, predict, objective


def configure_search(config, overrides):
    """Change search effort without changing the physical problem/model support."""
    result = copy.deepcopy(config)
    assert set(overrides) <= {'optimization', 'surrogate'}, 'Physical/trajectory changes require matching new data and a checkpoint'
    for section, values in overrides.items():
        allowed = set(result['optimization']) if section == 'optimization' else {'optimizer_restarts', 'optimization_steps', 'constraint_margin'}
        assert set(values) <= allowed, f'Unsupported {section} search settings: {set(values)-allowed}'
        result[section].update(values)
    options, surrogate = result['optimization'], result['surrogate']
    for key in ['newton_search_budget', 'batch_worlds', 'verification_candidates', 'cem_population', 'fd_steps', 'fd_initial_samples']:
        assert isinstance(options[key], int) and options[key] > 0, f'{key} must be a positive integer'
    assert surrogate['optimizer_restarts'] > 0 and surrogate['optimization_steps'] > 0
    assert 0 <= surrogate['constraint_margin'] < 1
    assert 0 <= options['interior_fraction'] < .5
    assert 0 < options['cem_elite_fraction'] <= 1 and options['fd_epsilon_unit'] > 0
    assert options['surrogate_learning_rate'] > 0
    assert 0 in options['fd_line_search_steps'] and min(options['fd_line_search_steps']) >= 0
    return result


def merit(row, config):
    """Infeasible samples guide search, but can never be selected as a solution."""
    if not row['valid_physics']:
        return 1e6
    limits = output_limits(config)
    finite = np.isfinite(limits)
    values = label_values(row, config)
    violation = np.maximum(values[finite]/limits[finite]-1, 0)
    payload = max(0., (config['objective']['minimum_retained_mass_kg']-values[0]) /
                  config['objective']['mass_ref_kg'])
    return loss(row, config)+config['optimization']['constraint_penalty_weight']*(violation@violation+payload**2)


class Evaluator:
    def __init__(self, config, output):
        self.config, self.output = config, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.environments = {}
        self.rows, self.batches, self.calls = [], [], 0

    def evaluate(self, theta, stage):
        theta = np.asarray(theta)
        maximum_worlds = self.config['simulation']['world_count']
        rows = []
        for start in range(0, len(theta), maximum_worlds):
            begin = time.perf_counter()
            batch = theta[start:start+maximum_worlds]
            worlds = len(batch)
            if worlds not in self.environments:
                settings = copy.deepcopy(self.config)
                settings['simulation']['world_count'] = worlds
                self.environments[worlds] = Environment(settings)
            try:
                result = self.environments[worlds].run(batch)
            except RuntimeError as error:
                write_json(self.output/'failure.json', {'stage': stage, 'error': str(error),
                    'physics_calls_including_failed_batch': self.calls+worlds})
                raise
            self.calls += worlds
            for row in result['metrics']:
                row = dict(row, stage=stage, call=len(self.rows)+1)
                row['loss'] = loss(row, self.config)
                row['search_merit'] = merit(row, self.config)
                self.rows.append(row); rows.append(row)
            self.batches.append({'stage': stage, 'physics_calls_after': self.calls,
                'world_count': worlds,
                'simulation_seconds': result['wall_seconds'],
                'host_copy_and_metric_seconds': result['host_copy_and_metric_seconds'],
                'end_to_end_seconds': time.perf_counter()-begin})
            write_json(self.output/'search.json', finite_json({'rows': self.rows, 'batches': self.batches,
                'physics_calls': self.calls, 'config': self.config}))
            feasible = [r['loss'] for r in self.rows if r['feasible']]
            print(f'{stage}: calls={self.calls}, best feasible={min(feasible) if feasible else None}', flush=True)
        return rows


def analytic_ok(theta, config, rejects):
    try:
        prepare(config, theta)
    except AssertionError as error:
        rejects.append({'parameters': np.asarray(theta).tolist(), 'reason': str(error)})
        return False
    return True


def feasible_unit_samples(rng, count, config, rejects, mean=None, std=None):
    bounds = parameter_bounds(config)
    rows, attempts = [], 0
    while len(rows) < count:
        u = rng.uniform(size=len(bounds)) if mean is None else np.clip(rng.normal(mean, std), 0, 1)
        if analytic_ok(bounds[:, 0]+u*np.diff(bounds, axis=1)[:, 0], config, rejects):
            rows.append(u)
        attempts += 1
        assert attempts < max(1000, count*100), 'Insufficient analytic support'
    return np.asarray(rows)


def cem(evaluator, budget, seed, rejects):
    config = evaluator.config
    rng = np.random.default_rng(seed)
    options = config['optimization']
    population = options['cem_population']
    assert budget % population == 0
    bounds = parameter_bounds(config)
    center, std = np.full(len(bounds), .5), np.full(len(bounds), .25)
    for generation in range(budget//population):
        u = feasible_unit_samples(rng, population, config, rejects, center, std)
        if generation == 0: u[0] = .5
        rows = evaluator.evaluate(bounds[:, 0]+u*np.diff(bounds, axis=1)[:, 0], f'cem_{generation}')
        ids = np.argsort([r['search_merit'] for r in rows])[:max(2, round(population*options['cem_elite_fraction']))]
        center = u[ids].mean(0)
        std = np.maximum(u[ids].std(0), options['cem_minimum_std_unit'])


def finite_difference(evaluator, budget, seed, rejects):
    config, rng = evaluator.config, np.random.default_rng(seed)
    options, bounds = config['optimization'], parameter_bounds(config)
    width = np.diff(bounds, axis=1)[:, 0]
    initial_samples, dimension = options['fd_initial_samples'], len(bounds)
    steps, line_steps = options['fd_steps'], options['fd_line_search_steps']
    assert budget == initial_samples+steps*(2*dimension+len(line_steps)), 'FD budget must include probes and line searches'
    u = feasible_unit_samples(rng, initial_samples, config, rejects)
    u[0] = .5
    rows = evaluator.evaluate(bounds[:, 0]+u*width, 'fd_initial')
    current = u[np.argmin([r['search_merit'] for r in rows])].copy()
    for step in range(steps):
        probes, distances = [], []
        for j in range(dimension):
            h = options['fd_epsilon_unit']
            for retry in range(20):
                plus, minus = current.copy(), current.copy()
                plus[j], minus[j] = min(1., current[j]+h), max(0., current[j]-h)
                if (analytic_ok(bounds[:, 0]+plus*width, config, rejects) and
                        analytic_ok(bounds[:, 0]+minus*width, config, rejects)):
                    break
                h *= .5
            else: raise AssertionError('Cannot form analytic FD probe pair')
            probes.extend([plus, minus]); distances.append(plus[j]-minus[j])
        rows = evaluator.evaluate(bounds[:, 0]+np.asarray(probes)*width, f'fd_probes_{step}')
        values = np.array([r['search_merit'] for r in rows]).reshape(-1, 2)
        gradient = (values[:, 0]-values[:, 1])/np.asarray(distances)
        direction = gradient/max(np.linalg.norm(gradient), 1e-12)
        trials = []
        for length in line_steps:
            for retry in range(20):
                proposal = np.clip(current-length*direction, 0, 1)
                if analytic_ok(bounds[:, 0]+proposal*width, config, rejects): break
                length *= .5
            else: proposal = current.copy()
            trials.append(proposal)
        rows = evaluator.evaluate(bounds[:, 0]+np.asarray(trials)*width, f'fd_line_{step}')
        current = trials[np.argmin([r['search_merit'] for r in rows])].copy()


def surrogate_proposals(models, checkpoint, config, count, seed, rejects):
    """Differentiate the ensemble and exact spline regularizer, never the solver."""
    torch.set_num_threads(1)
    options, sc = config['optimization'], config['surrogate']
    bounds = parameter_bounds(config)
    lower = torch.tensor(bounds[:, 0]); width = torch.tensor(np.diff(bounds, axis=1)[:, 0])
    train = (torch.tensor(checkpoint['training_theta'])-lower)/width
    rng = np.random.default_rng(seed)
    initial = rng.uniform(.15, .85, (sc['optimizer_restarts'], len(bounds)))
    initial[0] = .5
    u = torch.tensor(initial, requires_grad=True)
    optimizer = torch.optim.Adam([u], lr=options['surrogate_learning_rate'])
    limits = output_limits(config)
    constrained = np.flatnonzero(np.isfinite(limits))
    limit_tensor = torch.tensor(limits[constrained])
    margin = sc['constraint_margin']
    terms, norm = checkpoint['smoothness_terms'], checkpoint['normalization']
    radius = checkpoint['trust_radius_unit_box']
    archive, history = [], []

    def scores(unit):
        theta = lower+unit*width
        members = predict(models, theta, norm)
        mean = members.mean(0)
        objectives = objective(members, theta, config, terms)
        # Conservative disagreement penalty is heuristic, not a confidence bound.
        violation = torch.relu(mean[:, constrained]/limit_tensor-(1-margin))
        payload = torch.relu(config['objective']['minimum_retained_mass_kg']*(1+margin)-mean[:, 0]) / config['objective']['mass_ref_kg']
        distance = torch.cdist(unit, train).min(dim=1).values
        penalty = violation.square().sum(-1)+payload.square()+torch.relu(distance-radius).square()
        return (objectives.mean(0)+options['uncertainty_weight']*objectives.std(0, unbiased=False)+
                options['constraint_penalty_weight']*penalty), mean, distance

    for iteration in range(sc['optimization_steps']):
        optimizer.zero_grad()
        score, _, _ = scores(u)
        score.sum().backward(); optimizer.step()
        with torch.no_grad(): u.clamp_(options['interior_fraction'], 1-options['interior_fraction'])
        if iteration % 10 == 0 or iteration == sc['optimization_steps']-1:
            archive.extend(u.detach().numpy().copy())
            history.append({'iteration': iteration, 'minimum_penalized_score': float(score.min().detach())})
    # Distinct candidates from optimization iterates; uniform supplementary points
    # are also surrogate-ranked and obey the same trust/feasibility filters.
    archive.extend(rng.uniform(options['interior_fraction'], 1-options['interior_fraction'], (512, len(bounds))))
    unit = torch.tensor(np.asarray(archive))
    with torch.no_grad(): score, predictions, distance = scores(unit)
    chosen, diagnostics = [], []
    for index in np.argsort(score.numpy()):
        point = unit[index].numpy()
        if distance[index] > radius: continue
        if not feasible_predictions(predictions[index].numpy(), config, margin): continue
        if chosen and np.min(np.linalg.norm(np.asarray(chosen)-point, axis=1)) < .06: continue
        theta = bounds[:, 0]+point*width.numpy()
        if not analytic_ok(theta, config, rejects): continue
        chosen.append(point)
        diagnostics.append({'parameters': theta.tolist(), 'penalized_prediction': float(score[index]),
            'predicted_values': predictions[index].tolist(), 'nearest_training_distance_unit_box': float(distance[index]),
            'predicted_feasible_with_margin': True})
        if len(chosen) == count: break
    assert len(chosen) == count, f'Only {len(chosen)} trusted feasible surrogate proposals; no extrapolation fallback'
    return bounds[:, 0]+np.asarray(chosen)*width.numpy(), {'iterations': history, 'proposals': diagnostics}


def verification_pool(rows, config, count):
    nominal = nominal_controls(config)[1:-1].ravel()
    # Always compare the exact baseline in the same single-world conditions.
    selected = [nominal]
    for row in sorted((r for r in rows if r['feasible']), key=lambda r: loss(r, config)):
        if len(selected) == count: break
        theta = np.asarray(row['parameters'])
        if any(np.allclose(theta, value, rtol=0, atol=1e-10) for value in selected): continue
        selected.append(theta)
        if len(selected) == count: break
    # Repeated baseline evaluations count; no hidden free replacement calls.
    selected += [nominal]*(count-len(selected))
    return selected


def optimize(checkpoint_path, output, method='surrogate', seed=3, budget=None, energy_weight=None, force_limit=None, search_config=None):
    begin = time.perf_counter()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    assert not (output/'summary.json').exists(), 'Completed search exists; choose a new output or use the study runner with --resume'
    models, checkpoint = load_models(checkpoint_path)
    config = configure_search(checkpoint['config'], json.loads(Path(search_config).read_text()) if search_config is not None else {})
    if energy_weight is not None: config['objective']['energy_weight'] = energy_weight
    if force_limit is not None: config['objective']['force_limit_n'] = force_limit
    assert config['objective']['force_limit_n'] > 0
    config['simulation']['world_count'] = config['optimization']['batch_worlds']
    config['visualization']['viewer'] = 'null'
    budget = config['optimization']['newton_search_budget'] if budget is None else budget
    assert isinstance(budget, int) and budget > 0, 'Search budget must be a positive integer'
    config['optimization']['newton_search_budget'] = budget
    rejects, details, offline_rows = [], {}, []
    offline_calls, offline_seconds, training_seconds = 0, 0., 0.
    if method == 'surrogate':
        offline_calls, offline_seconds = checkpoint['dataset_physics_calls'], checkpoint['dataset_seconds']
        metadata = json.loads((Path(checkpoint['dataset'])/'metadata.json').read_text())
        offline_rows = copy.deepcopy(metadata['rows'])
        # Recheck configured force/objective overrides against original true labels.
        for row in offline_rows:
            row['failure_reasons'] = [reason for reason in row['failure_reasons'] if reason != 'force']
            if row['valid_physics'] and row['peak_soil_force_n'] > config['objective']['force_limit_n']:
                row['failure_reasons'].append('force')
            row['feasible'] = row['valid_physics'] and not row['failure_reasons']
            row['loss'] = loss(row, config) if row['valid_physics'] else None
        training_seconds = json.loads((Path(checkpoint_path).parent/'training.json').read_text())['training_seconds']
    assert budget > offline_calls
    evaluator = Evaluator(config, output)
    search_start = time.perf_counter()
    if method == 'cem': cem(evaluator, budget, seed, rejects)
    elif method == 'finite_difference': finite_difference(evaluator, budget, seed, rejects)
    elif method == 'surrogate':
        candidates, details = surrogate_proposals(models, checkpoint, config, budget-offline_calls, seed, rejects)
        evaluator.evaluate(candidates, 'surrogate_newton_proposals')
    else: raise ValueError(method)
    setup_seconds = sum(env.setup_seconds for env in evaluator.environments.values())
    search_seconds = time.perf_counter()-search_start-setup_seconds
    assert evaluator.calls+offline_calls == budget
    all_rows = offline_rows+evaluator.rows
    count = config['optimization']['verification_candidates']
    candidates = verification_pool(all_rows, config, count)
    search_batches, search_calls = evaluator.batches, evaluator.calls
    evaluator.environments.clear()
    import gc
    gc.collect()
    verification_config = copy.deepcopy(config)
    verification_config['simulation']['world_count'] = 1
    verification_begin = time.perf_counter()
    env = Environment(verification_config)
    checked = []
    for i, theta in enumerate(candidates):
        result = env.run(np.asarray([theta]), save=output/'verification'/f'{i:02d}')
        row = dict(result['metrics'][0], verification_index=i, source='common single-world Newton recheck')
        checked.append(row)
        print(f'verify {i+1}/{count}: feasible={row["feasible"]}, L={row["loss"]}', flush=True)
    feasible = [r for r in checked if r['feasible']]
    best = min(feasible, key=lambda r: r['loss']) if feasible else None
    verified_predictions = []
    if method == 'surrogate':
        with torch.no_grad():
            theta = torch.tensor(np.asarray(candidates), dtype=torch.float64)
            mean = predict(models, theta, checkpoint['normalization']).mean(0)
            predicted_loss = objective(mean, theta, config, checkpoint['smoothness_terms'])
        for i, row in enumerate(checked):
            verified_predictions.append({'verification_index': i, 'predicted_values': mean[i].tolist(),
                'predicted_objective': float(predicted_loss[i]),
                'predicted_feasible_with_margin': bool(feasible_predictions(mean[i].numpy(), config, config['surrogate']['constraint_margin'])),
                'true_feasible': row['feasible'], 'true_objective': row['loss']})
    if best is not None:
        source = output/'verification'/f'{best["verification_index"]:02d}'
        (output/'best').mkdir(exist_ok=True)
        for name in ['config.json', 'metrics.json', 'trajectory.npz']:
            shutil.copy2(source/name, output/'best'/name)
        write_json(output/'best'/'parameters.json', [best['parameters']])
    summary = {'method': method, 'seed': seed, 'config': config, 'checkpoint': str(Path(checkpoint_path).resolve()),
        'search_budget_calls': budget, 'offline_dataset_calls_charged': offline_calls,
        'new_search_calls': search_calls, 'verification_calls': count, 'total_calls_charged': budget+count,
        'offline_dataset_seconds': offline_seconds, 'offline_training_seconds': training_seconds,
        'search_setup_seconds': setup_seconds, 'online_search_seconds_excluding_setup': search_seconds,
        'verification_seconds_including_setup_and_writes': time.perf_counter()-verification_begin,
        'new_end_to_end_seconds': time.perf_counter()-begin,
        'cold_start_seconds': time.perf_counter()-begin+offline_seconds+training_seconds,
        'best': best, 'verification': checked, 'verified_predictions': verified_predictions,
        'search_batches': search_batches, 'analytic_rejections': rejects,
        'surrogate': details, 'offline_best_feasible': min((r for r in offline_rows if r['feasible']), key=lambda r: r['loss'], default=None),
        'search_true_feasible_fraction': float(np.mean([r['feasible'] for r in all_rows])),
        'proposal_true_feasible_fraction': float(np.mean([r['feasible'] for r in evaluator.rows])),
        'search_valid_physics_fraction': float(np.mean([r['valid_physics'] for r in all_rows])),
        'proposal_valid_physics_fraction': float(np.mean([r['valid_physics'] for r in evaluator.rows])),
        'proposal_failure_reason_counts': dict(Counter(reason for r in evaluator.rows for reason in r['failure_reasons'])),
        'accounting': 'Offline data charged in each cold-start method comparison, physically reused across seeds; all final checks charged separately. No rendering in timings.',
        'wall_time_scope': 'Function entry through recorded verification and best-artifact copying; excludes interpreter/import startup and subsequent summary/plot generation. Offline collection and training use their recorded function timers.',
        'scope': 'Fixed machine/material/soil seed. Autodiff only through surrogate. Estimated pump energy, not measured consumption.'}
    write_json(output/'summary.json', finite_json(summary))
    plot_search(output)
    return summary


def plot_search(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    summary = json.loads((output/'summary.json').read_text())
    search = json.loads((output/'search.json').read_text())
    offset = summary['offline_dataset_calls_charged']
    rows = search['rows']
    best = summary['offline_best_feasible']
    running = best['loss'] if best is not None else np.inf
    trace = []
    for i, row in enumerate(rows):
        if row['feasible']: running = min(running, row['loss'])
        trace.append({'charged_calls': offset+i+1, 'best_batched_feasible_loss': running if np.isfinite(running) else None})
    write_csv(output/'convergence.csv', trace)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r['charged_calls'] for r in trace], [r['best_batched_feasible_loss'] for r in trace], label='Batched search incumbent')
    if summary['best'] is not None:
        ax.scatter([summary['total_calls_charged']], [summary['best']['loss']], marker='*', s=120, label='Common N=1 verified best')
    ax.set(xlabel='Newton world-rollout calls (offline data included)', ylabel='Dimensionless objective (lower is better)',
           title=f'{summary["method"]}, seed {summary["seed"]}')
    ax.legend(); fig.tight_layout(); fig.savefig(output/'convergence.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=['surrogate', 'cem', 'finite_difference'], default='surrogate')
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--budget', type=int)
    parser.add_argument('--energy-weight', type=float)
    parser.add_argument('--force-limit', type=float)
    parser.add_argument('--search-config', type=Path, help='JSON optimization settings and/or surrogate search settings; physical configuration stays in the checkpoint')
    args = parser.parse_args()
    optimize(args.checkpoint, args.output, args.method, args.seed, args.budget, args.energy_weight, args.force_limit, args.search_config)
