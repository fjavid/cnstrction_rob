"""Positive smooth ensemble; derivatives stop at the learned model, never MPM."""

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from newton_demo.common import write_json, write_csv
from .dataset import LABELS, feasible_predictions, output_limits
from .trajectory import parameter_bounds, nominal_controls, evaluate


def make_model(dimension, outputs, config):
    layers, width = [], config['surrogate']['hidden_width']
    for _ in range(config['surrogate']['hidden_layers']):
        layers.extend([nn.Linear(dimension, width), nn.SiLU()])
        dimension = width
    layers.append(nn.Linear(width, outputs))
    return nn.Sequential(*layers).double()


def normalization(x, y):
    scale = np.maximum(y.mean(axis=0), 1e-5)
    return {'x_mean': x.mean(axis=0).tolist(), 'x_std': np.maximum(x.std(axis=0), 1e-8).tolist(),
            'y_scale': scale.tolist(), 'loss_scale': np.maximum(y.std(axis=0), .05*scale).tolist(),
            'y_mean': y.mean(axis=0).tolist()}


def predict(models, theta, norm):
    constants = {k: torch.as_tensor(v, dtype=theta.dtype, device=theta.device) for k, v in norm.items()}
    x = (theta-constants['x_mean'])/constants['x_std']
    # Softplus keeps every physical magnitude/utilization nonnegative and smooth.
    return torch.stack([nn.functional.softplus(model(x))*constants['y_scale'] for model in models])


def smoothness_quadratic(config):
    """Exact quadratic of spline acceleration on the same physical-time grid."""
    sim, traj = config['simulation'], config['trajectory']
    total = sim['settle_s']+traj['duration_s']+sim['hold_s']
    times = np.arange(round(total/sim['rigid_dt_s'])+1)*sim['rigid_dt_s']
    nominal = nominal_controls(config)[1:-1].ravel()
    acceleration = evaluate(times, config, nominal)[2]
    columns = []
    for j in range(len(nominal)):
        delta = np.zeros_like(nominal); delta[j] = 1.
        columns.append(evaluate(times, config, nominal+delta)[2]-acceleration)
    a = np.stack(columns, axis=-1)
    b = acceleration-a@nominal
    scales = np.array([traj['tool_acceleration_limit_m_s2']]*2+[traj['pitch_rate_limit_rad_s']/traj['duration_s']])
    weights = np.full(len(times), sim['rigid_dt_s']/traj['duration_s'])
    weights[[0, -1]] *= .5
    factor = np.sqrt(weights[:, None])/scales
    a, b = (a*factor[..., None]).reshape(-1, len(nominal)), (b*factor).ravel()
    return {'quadratic': (a.T@a).tolist(), 'linear': (a.T@b).tolist(), 'constant': float(b@b)}


def smoothness(theta, terms):
    matrix = torch.as_tensor(terms['quadratic'], dtype=theta.dtype)
    linear = torch.as_tensor(terms['linear'], dtype=theta.dtype)
    return ((theta@matrix)*theta).sum(-1)+2*(theta*linear).sum(-1)+terms['constant']


def objective(predictions, theta, config, terms):
    obj = config['objective']
    return (-obj['mass_weight']*predictions[..., 0]/obj['mass_ref_kg']+
            obj['energy_weight']*predictions[..., 1]/obj['energy_ref_j']+
            obj['peak_force_weight']*predictions[..., 2]/obj['force_ref_n']+
            obj['smoothness_weight']*smoothness(theta, terms))


def gradient_check(models, norm, config, terms):
    bounds = parameter_bounds(config)
    rng = np.random.default_rng(91)
    theta = bounds[:, 0]+rng.uniform(.15, .85, (4, len(bounds)))*np.diff(bounds, axis=1)[:, 0]
    x = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    loss = objective(predict(models, x, norm).mean(0), x, config, terms)
    autodiff = torch.autograd.grad(loss.sum(), x)[0].detach().numpy()
    finite = np.zeros_like(theta)
    for j in range(theta.shape[1]):
        step = 1e-5*(bounds[j, 1]-bounds[j, 0])
        delta = np.zeros_like(theta); delta[:, j] = step
        with torch.no_grad():
            plus, minus = torch.tensor(theta+delta), torch.tensor(theta-delta)
            finite[:, j] = (objective(predict(models, plus, norm).mean(0), plus, config, terms)-
                            objective(predict(models, minus, norm).mean(0), minus, config, terms)).numpy()/(2*step)
    relative = np.linalg.norm(autodiff-finite, axis=1)/np.maximum(np.linalg.norm(finite, axis=1), 1e-10)
    # Also exercise every metric head, including hard constraints whose default
    # objective weight is zero. Normalize physical units before comparing.
    scales = torch.tensor(norm['y_scale'], dtype=torch.float64)
    point = x[0].detach().requires_grad_(True)
    jacobian = torch.autograd.functional.jacobian(
        lambda value: predict(models, value[None], norm).mean(0)[0]/scales, point).detach().numpy()
    finite_heads = np.zeros_like(jacobian)
    with torch.no_grad():
        for j in range(len(point)):
            step = 1e-5*(bounds[j, 1]-bounds[j, 0])
            delta = torch.zeros_like(point); delta[j] = step
            finite_heads[:, j] = ((predict(models, (point+delta)[None], norm).mean(0)[0]-
                predict(models, (point-delta)[None], norm).mean(0)[0])/scales/(2*step)).numpy()
    heads_relative = float(np.linalg.norm(jacobian-finite_heads)/max(np.linalg.norm(finite_heads), 1e-10))
    return {'scope': 'surrogate ensemble objective plus analytic spline regularizer; NOT Newton derivatives',
        'maximum_relative_l2_error': float(relative.max()), 'maximum_absolute_error': float(np.max(np.abs(autodiff-finite))),
        'all_output_heads_relative_l2_error': heads_relative,
        'all_output_heads_scope': 'Jacobian of all normalized physical predictions, including force and constraints, at the first interior point',
        'passed': bool(relative.max() < 1e-5 and heads_relative < 1e-5), 'parameters': theta.tolist(),
        'autograd': autodiff.tolist(), 'central_difference': finite.tolist()}


def split_groups(theta, seed):
    # Identical parameter vectors stay in the same split even if later collection
    # adds repeated trajectories. Fixed soil seed is part of this study's scope.
    _, groups = np.unique(theta, axis=0, return_inverse=True)
    order = np.random.default_rng(seed).permutation(np.unique(groups))
    ntrain, nval = int(.7*len(order)), max(4, int(.15*len(order)))
    sets = {'train': order[:ntrain], 'validation': order[ntrain:ntrain+nval], 'test': order[ntrain+nval:]}
    return {name: np.flatnonzero(np.isin(groups, selected)) for name, selected in sets.items()}


def safety_context(metrics):
    """State the denominator: a safe-only split cannot test failure detection."""
    unsafe = metrics['count']-metrics['actual_safe_count']
    return {'actual_unsafe_count': unsafe,
        'false_safe_given_actually_unsafe': metrics['false_safe_count']/unsafe if unsafe else None,
        'false_safe_note': ('No actually unsafe examples in this split. The observed rate among predicted-safe cases is descriptive only; failure-detection performance is not estimable.'
                            if not unsafe else 'Both conditional denominators are reported; this finite local test is not a safety guarantee.')}


def train(dataset, output, seed=7, epochs=2000):
    start = time.perf_counter()
    torch.set_num_threads(1)
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = np.load(dataset/'dataset.npz')
    metadata = json.loads((dataset/'metadata.json').read_text())
    assert metadata['complete'] and metadata['label_names'] == LABELS
    config = metadata['config']
    x, y = data['theta'], data['values']
    valid = data['valid'] & np.isfinite(y).all(axis=1)
    splits = split_groups(x, seed)
    eligible = {name: ids[valid[ids]] for name, ids in splits.items()}
    assert len(eligible['train']) >= 16 and len(eligible['validation']) >= 4 and len(eligible['test']) >= 4
    norm = normalization(x[eligible['train']], y[eligible['train']])
    xx, yy = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    loss_scale = torch.tensor(norm['loss_scale'])
    models, histories, best_epochs = [], [], []
    for member in range(config['surrogate']['ensemble_size']):
        torch.manual_seed(seed+101*member)
        model = make_model(x.shape[1], len(LABELS), config)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=1e-5)
        # Bootstrap only training groups; validation/test never enter fitting.
        ids = np.random.default_rng(seed+member).choice(eligible['train'], len(eligible['train']), replace=True)
        best, best_epoch, saved, history = float('inf'), 0, None, []
        for epoch in range(epochs):
            optimizer.zero_grad()
            prediction = predict([model], xx[ids], norm)[0]
            loss = ((prediction-yy[ids])/loss_scale).square().mean()
            loss.backward(); optimizer.step()
            with torch.no_grad():
                validation = float(((predict([model], xx[eligible['validation']], norm)[0]-yy[eligible['validation']])/loss_scale).square().mean())
            history.append([epoch, float(loss.detach()), validation])
            if validation < best-1e-7:
                best, best_epoch, saved = validation, epoch, copy.deepcopy(model.state_dict())
            if epoch-best_epoch >= 200: break
        model.load_state_dict(saved); model.eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
        models.append(model); histories.append(history); best_epochs.append(best_epoch)
    with torch.no_grad():
        members = predict(models, xx, norm).numpy()
    mean, disagreement = members.mean(axis=0), members.std(axis=0)
    metrics = {}
    for name, ids in splits.items():
        observed_ids = eligible[name]
        error = mean[observed_ids]-y[observed_ids]
        predicted_safe = feasible_predictions(mean[ids], config)
        actual_safe = data['feasible'][ids] & data['valid'][ids]
        falsely_safe = predicted_safe & ~actual_safe
        metrics[name] = {'count': len(ids), 'physical_regression_count': len(observed_ids),
            'mae': np.abs(error).mean(axis=0).tolist(), 'rmse': np.sqrt((error**2).mean(axis=0)).tolist(),
            'training_mean_predictor_rmse': np.sqrt(((y[observed_ids]-norm['y_mean'])**2).mean(axis=0)).tolist(),
            'mean_ensemble_std': disagreement[observed_ids].mean(axis=0).tolist(),
            'predicted_safe_count': int(predicted_safe.sum()), 'actual_safe_count': int(actual_safe.sum()),
            'false_safe_count': int(falsely_safe.sum()),
            'false_safe_fraction_of_predictions': float(falsely_safe.mean()),
            'false_safe_given_predicted_safe': float(falsely_safe.sum()/predicted_safe.sum()) if predicted_safe.any() else None}
        metrics[name].update(safety_context(metrics[name]))
    terms = smoothness_quadratic(config)
    check = gradient_check(models, norm, config, terms)
    assert check['passed']
    # Distance support is calibrated ONLY from training trajectories in scaled
    # parameter-box coordinates. It is a trust rule, not a confidence guarantee.
    bounds = parameter_bounds(config)
    train_unit = (x[eligible['train']]-bounds[:, 0])/np.diff(bounds, axis=1)[:, 0]
    distances = np.linalg.norm(train_unit[:, None]-train_unit[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    trust_radius = float(np.quantile(distances.min(axis=1), .95))
    checkpoint = {'state_dicts': [model.state_dict() for model in models], 'normalization': norm,
        'dimension': x.shape[1], 'config': config, 'labels': LABELS, 'seed': seed,
        'splits': {k: v.tolist() for k, v in splits.items()}, 'training_theta': x[eligible['train']].tolist(),
        'trust_radius_unit_box': trust_radius, 'smoothness_terms': terms, 'dataset': str(dataset.resolve()),
        'dataset_physics_calls': metadata['physics_calls'], 'dataset_seconds': metadata['end_to_end_seconds']}
    torch.save(checkpoint, output/'ensemble.pt')
    np.savez_compressed(output/'predictions.npz', theta=x, observed=y, predicted=mean, disagreement=disagreement,
        members=members, valid=valid, feasible=data['feasible'], **splits)
    report = {'config': config, 'labels': LABELS, 'normalization': norm, 'metrics': metrics,
        'split_trajectory_ids': {k: data['trajectory_id'][v].tolist() for k, v in splits.items()},
        'best_epochs': best_epochs, 'histories': histories, 'gradient_check': check,
        'training_seconds': time.perf_counter()-start, 'dataset_physics_calls': metadata['physics_calls'],
        'dataset_seconds': metadata['end_to_end_seconds'], 'trust_radius_unit_box': trust_radius,
        'dtype': 'float64', 'device': 'cpu', 'torch_version': torch.__version__,
        'scope': 'terminal metrics from fixed-machine, fixed-soil-seed dynamic rollouts; NOT MPM autodiff or MPC',
        'uncertainty_note': 'ensemble spread is disagreement, not calibrated uncertainty bounds'}
    write_json(output/'training.json', report)
    write_csv(output/'heldout_errors.csv', [{'metric': key, 'test_mae': metrics['test']['mae'][j],
        'test_rmse': metrics['test']['rmse'][j], 'mean_predictor_rmse': metrics['test']['training_mean_predictor_rmse'][j],
        'ensemble_std': metrics['test']['mean_ensemble_std'][j]} for j, key in enumerate(LABELS)])
    plot(output)
    print(json.dumps({'test_mae_mass_energy_force': metrics['test']['mae'][:3],
        'test_false_safe_count': metrics['test']['false_safe_count'], 'gradient_check': check['maximum_relative_l2_error'],
        'test_actual_unsafe_count': metrics['test']['actual_unsafe_count'],
        'false_safe_note': metrics['test']['false_safe_note'],
        'training_seconds': report['training_seconds']}, indent=2), flush=True)
    return report


def load_models(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    models = []
    for state in checkpoint['state_dicts']:
        model = make_model(checkpoint['dimension'], len(checkpoint['labels']), checkpoint['config'])
        model.load_state_dict(state); model.eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
        models.append(model)
    return models, checkpoint


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    d = np.load(output/'predictions.npz')
    ids = d['test'][d['valid'][d['test']]]
    selected = [0, 1, 2, LABELS.index('peak_cylinder_pressure_pa_boom'),
                LABELS.index('peak_total_flow_m3_s'), LABELS.index('maximum_tracking_error_m')]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, j in zip(axes.ravel(), selected):
        actual, predicted = d['observed'][ids, j], d['predicted'][ids, j]
        ax.errorbar(actual, predicted, yerr=d['disagreement'][ids, j], fmt='o', ms=4, alpha=.8)
        lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        ax.plot([lo, hi], [lo, hi], 'k--')
        ax.set(xlabel=f'Newton {LABELS[j]}', ylabel='Ensemble prediction')
        ax.ticklabel_format(style='sci', axis='both', scilimits=(-2, 4))
    fig.suptitle(f'Held-out trajectories n={len(ids)}; bars show ensemble disagreement, not confidence bounds')
    fig.tight_layout(); fig.savefig(output/'heldout_predictions.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--epochs', type=int, default=2000)
    args = parser.parse_args()
    train(args.dataset, args.output, args.seed, args.epochs)
