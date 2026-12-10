"""Seeded feasible-reference sampling and actual articulated terminal labels."""

import copy
import json
from pathlib import Path
import time

import numpy as np

from newton_demo.common import write_csv, write_json
from newton_demo.newton_earth.dataset import latin_hypercube
from .environment import Environment, run_provenance
from .trajectory import nominal_controls, parameter_bounds, prepare
from .metrics import finite_json

# Physical output units are encoded in names. Additional dimensionless outputs
# express actual constraint utilization; <=1 is allowed. Never train on NaNs.
SCALAR_LABELS = ['retained_mass_kg', 'pump_energy_j', 'peak_soil_force_n', 'peak_total_flow_m3_s',
                 'maximum_tracking_error_m', 'maximum_pitch_error_rad', 'terminal_error_m',
                 'terminal_pitch_error_rad', 'joint_position_ratio', 'cylinder_stroke_ratio',
                 'transmission_ratio', 'peak_supply_pressure_pa']
VECTOR_LABELS = ['peak_torque_nm', 'peak_cylinder_pressure_pa', 'peak_cylinder_inlet_flow_m3_s',
                 'peak_joint_speed_rad_s', 'peak_cylinder_speed_m_s']
RATIO_LABELS = ['floor_clearance_ratio', 'final_lift_ratio', 'escaped_mass_ratio', 'ground_penetration_ratio']
LABELS = SCALAR_LABELS+[f'{name}_{joint}' for name in VECTOR_LABELS for joint in ['boom', 'stick', 'bucket']]+RATIO_LABELS


def label_values(row, config):
    sim, hyd, obj, traj = [config[k] for k in ['simulation', 'hydraulics', 'objective', 'trajectory']]
    grid = sim['grid_spacing_m']
    final_height = config['soil']['bed_size_m'][2]+traj['minimum_final_clearance_m']
    ratios = [max(0., 1+(traj['minimum_floor_clearance_m']-row['minimum_bucket_floor_clearance_m'])/grid),
              max(0., 1+(final_height-row['final_bucket_floor_clearance_m'])/grid),
              row['escaped_mass_kg']/max(.005*row['total_particle_mass_kg'], 1e-8),
              row['maximum_ground_penetration_m']/(.5*grid)]
    return np.r_[[row[key] for key in SCALAR_LABELS],
                 np.concatenate([row[key] for key in VECTOR_LABELS]), ratios]


def output_limits(config):
    arm, hyd, obj = [config[k] for k in ['excavator', 'hydraulics', 'objective']]
    return np.r_[[np.inf, np.inf, obj['force_limit_n'], hyd['total_flow_limit_m3_s'],
                  obj['tracking_error_limit_m'], obj['pitch_error_limit_rad'], obj['terminal_error_limit_m'],
                  obj['pitch_error_limit_rad'], 1., 1., 1., hyd['pressure_limit_pa']], arm['torque_limits_nm'],
                 np.repeat(hyd['pressure_limit_pa'], 3), hyd['cylinder_flow_limits_m3_s'],
                 arm['joint_velocity_limits_rad_s'], hyd['cylinder_speed_limits_m_s'], np.ones(4)]


def feasible_predictions(values, config, margin=0.):
    thresholds = output_limits(config)
    finite = np.isfinite(thresholds)
    return ((values[..., finite] <= thresholds[finite]*(1-margin)).all(axis=-1) &
            (values[..., 0] >= config['objective']['minimum_retained_mass_kg']*(1+margin)))


def sample_parameters(config, count, seed):
    """Reject analytic reference failures before expensive dynamics; save reasons."""
    bounds = parameter_bounds(config)
    accepted, rejected = [], []
    round_index = 0
    while len(accepted) < count:
        for theta in latin_hypercube(count-len(accepted), bounds, seed+round_index):
            try:
                prepare(config, theta)
            except AssertionError as error:
                rejected.append({'parameters': theta.tolist(), 'reason': str(error)})
            else:
                accepted.append(theta)
        round_index += 1
        assert round_index < 100, 'No adequate feasible reference support; inspect trajectory bounds'
    return np.array(accepted), rejected


def collect(config, samples, worlds, seed, output, pilot=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(config)
    config['simulation']['world_count'] = worlds
    config['visualization']['viewer'] = 'null'
    assert config['trajectory']['type'] == 'spline'
    begin = time.perf_counter()
    prior_count, prior_seconds, calls = 0, 0., 0
    rows, batches, rejects = [], [], []
    if pilot is not None:
        pilot = Path(pilot)
        metadata = json.loads((pilot/'metadata.json').read_text())
        assert metadata['config'] == config and metadata['complete']
        data = np.load(pilot/'dataset.npz')
        prior_count = len(data['theta'])
        prior_seconds, calls = metadata['end_to_end_seconds'], metadata['physics_calls']
        rows, batches, rejects = metadata['rows'], metadata['batches'], metadata['analytic_rejections']
        assert samples > prior_count
    new, rejected = sample_parameters(config, samples-prior_count, seed)
    rejects += rejected
    if not prior_count:
        # Include the unchanged baseline once, with its own trajectory ID.
        new[0] = nominal_controls(config)[1:-1].ravel()
    theta = np.r_[data['theta'], new] if prior_count else new
    values = np.full((samples, len(LABELS)), np.nan)
    valid, feasible = np.zeros(samples, dtype=bool), np.zeros(samples, dtype=bool)
    if prior_count:
        values[:prior_count], valid[:prior_count], feasible[:prior_count] = data['values'], data['valid'], data['feasible']
    env = Environment(config)
    for start in range(prior_count, samples, worlds):
        count = min(worlds, samples-start)
        parameters = theta[start:start+count]
        if count < worlds:
            parameters = np.r_[parameters, np.tile(nominal_controls(config)[1:-1].ravel(), (worlds-count, 1))]
        batch_begin = time.perf_counter()
        # Capacity/numerical failures are recorded; no fabricated valid labels.
        try:
            result = env.run(parameters, save=output/f'batch_{start:04d}' if start == prior_count or start+count == samples else None)
        except RuntimeError as error:
            write_json(output/'failure.json', {'batch_start': start, 'error': str(error),
                'computed_worlds': worlds, 'physics_calls_including_failed_batch': calls+worlds})
            raise
        for i, row in enumerate(result['metrics'][:count]):
            values[start+i] = label_values(row, config)
            valid[start+i] = row['valid_physics'] and np.isfinite(values[start+i]).all()
            feasible[start+i] = row['feasible']
            rows.append(row)
        calls += worlds  # Padded physical worlds count in the cost budget.
        end = start+count
        batches.append({'start': start, 'samples': count, 'computed_worlds': worlds,
            'simulation_seconds': result['wall_seconds'], 'host_copy_and_metric_seconds': result['host_copy_and_metric_seconds'],
            'batch_end_to_end_seconds': time.perf_counter()-batch_begin, 'physics_calls_after': calls})
        np.savez_compressed(output/'dataset.npz', theta=theta[:end], values=values[:end], valid=valid[:end],
                            feasible=feasible[:end], trajectory_id=np.arange(end), soil_seed=np.full(end, config['simulation']['seed']))
        csv = [dict(trajectory_id=i, valid_physics=bool(valid[i]), feasible=bool(feasible[i]),
            inner_wall_skin_mass_kg=rows[i]['inner_wall_skin_mass_kg'],
            strict_cavity_plus_skin_mass_kg=rows[i]['strict_cavity_plus_skin_mass_kg'],
            **{f'theta_{j}': float(v) for j, v in enumerate(theta[i])}, **dict(zip(LABELS, values[i].tolist()))) for i in range(end)]
        write_csv(output/'dataset.csv', csv)
        metadata = {'config': config, 'samples': end, 'requested_samples': samples, 'complete': end == samples,
            'sampling_method': 'Seeded Latin-hypercube proposals with analytic rejection and nominal insertion; pilot extension is a separate block, not one combined LHS',
            'sampling_seed': seed, 'soil_seed': config['simulation']['seed'], 'label_names': LABELS,
            'bounds': parameter_bounds(config).tolist(), 'valid_samples': int(valid[:end].sum()),
            'feasible_samples': int(feasible[:end].sum()), 'numerical_failure_rate': float(1-valid[:end].mean()),
            'true_infeasible_rate': float(1-feasible[:end].mean()), 'analytic_rejections': rejects,
            'physics_calls': calls, 'end_to_end_seconds': prior_seconds+time.perf_counter()-begin,
            'incremental_seconds': time.perf_counter()-begin, 'setup_seconds': env.setup_seconds,
            'reused_pilot': str(pilot) if pilot else None, 'rows': rows, 'batches': batches,
            'provenance': run_provenance(), 'energy_kind': 'quasi-static pump-input estimate, not measured consumption',
            'retained_mass_definition': 'Strict cavity as required by the primary specification; inner-wall skin and cavity-plus-skin are diagnostic covariates in CSV/rows, not training targets or objective terms',
            'scope': 'fixed machine/material/soil seed; trajectory-level samples; no MPM autodiff'}
        write_json(output/'metadata.json', finite_json(metadata))
        print(f"{end}/{samples}: physics-valid={valid[:end].sum()}, feasible={feasible[:end].sum()}, calls={calls}", flush=True)
    return metadata


if __name__ == '__main__':
    import argparse
    from .config import load_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--world-count', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('results/earth_articulated_corrected/dataset_k6'))
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--num-spline-points', type=int, default=6)
    args = parser.parse_args()
    collect(load_config(args.config, {'trajectory': {'num_control_points': args.num_spline_points}}),
            args.samples, args.world_count, args.seed, args.output, args.pilot)
