import numpy as np
import pytest

from newton_demo.earth_articulated.config import load_config
from newton_demo.earth_articulated.kinematics import forward, inverse, tool_jacobian, cylinder_geometry
from newton_demo.earth_articulated.trajectory import evaluate, prepare, nominal_controls, parameter_bounds


def test_spline_ik_cylinders_and_inertias():
    from newton_demo.earth_articulated.scene import mass_properties
    config = load_config()
    data = prepare(config)
    np.testing.assert_allclose(forward(data["q"], config), data["pose"], atol=1e-12)
    np.testing.assert_allclose(data["velocity"][[0, -1]], 0, atol=1e-12)
    np.testing.assert_allclose(data["acceleration"][[0, -1]], 0, atol=1e-12)
    for count in [4, 6, 8, 10]:
        config["trajectory"]["num_control_points"] = count
        prepare(config)
        t = np.linspace(.7, 6.5, 100)
        p, v, a = evaluate(t, config)
        eps = 1e-5
        plus, minus = evaluate(t+eps, config), evaluate(t-eps, config)
        np.testing.assert_allclose(v, (plus[0]-minus[0])/(2*eps), atol=1e-7)
        np.testing.assert_allclose(a, (plus[1]-minus[1])/(2*eps), atol=1e-7)
    q = data["q"][::100]
    length, jac = cylinder_geometry(q, config)
    eps = 1e-6
    np.testing.assert_allclose(jac, (cylinder_geometry(q+eps, config)[0]-
                                   cylinder_geometry(q-eps, config)[0])/(2*eps), atol=1e-8)
    for j in range(3):
        dq = np.eye(3)[j]*eps
        np.testing.assert_allclose(tool_jacobian(q, config)[..., j],
                                   (forward(q+dq, config)-forward(q-dq, config))/(2*eps), atol=1e-8)
    masses, com, inertia = mass_properties(config)
    assert np.all(masses > 0) and np.all(np.linalg.eigvalsh(inertia) > 0)
    with pytest.raises(AssertionError, match="Unreachable"):
        inverse([[100, 100, 0]], config)
    config["trajectory"]["type"] = "five_parameter"
    prepare(config)


def test_hydraulic_energy_and_limits():
    from newton_demo.earth_articulated.hydraulics import evaluate as hydraulic
    config = load_config()
    force, speed = np.array([10000., -8000., -4000.]), np.array([.03, -.04, .02])
    out = hydraulic(force, speed, config)
    cap = np.pi*np.array(config["hydraulics"]["bore_diameter_m"])**2/4
    ann = cap-np.pi*np.array(config["hydraulics"]["rod_diameter_m"])**2/4
    np.testing.assert_allclose(cap*out["cap_pressure"]-ann*out["rod_pressure"], force)
    assert out["pump_power"] >= 0 and out["rod_pressure"][2] > out["cap_pressure"][2]
    hold = hydraulic(force, np.zeros(3), config)
    assert hold["pump_power"] == 0 and hold["cap_pressure"].max() > 0
    near_hold = hydraulic(force, np.full(3, 1e-9), config)
    assert near_hold["pump_power"] == 0 and np.all(near_hold["inlet_flow"] == 0)
    saturated = hydraulic(force*1000, speed, config)
    assert np.max(saturated["cap_pressure"]) <= config["hydraulics"]["pressure_limit_pa"]
    assert np.max(saturated["rod_pressure"]) <= config["hydraulics"]["pressure_limit_pa"]
    assert np.linalg.norm(saturated["force"]) < np.linalg.norm(force*1000)
    config["hydraulics"].update(return_pressure_pa=0., minimum_inlet_pressure_pa=0.,
        valve_margin_pa=0., pump_efficiency=1., pump_architecture="independent_ideal")
    force = np.array([1000., -2000., 3000.])
    ideal = hydraulic(force, speed, config)
    assert ideal["pump_power"] == pytest.approx(np.dot(force, speed))
    q = prepare(config)["q"][500]
    _, jacobian = cylinder_geometry(q, config)
    qdot = np.array([.2, -.3, .1])
    assert np.dot(force*jacobian, qdot) == pytest.approx(np.dot(force, jacobian*qdot))


def test_newton_fk_and_wrench_impulse():
    import newton
    import warp as wp
    from newton_demo.common import initialize
    from newton_demo.earth_articulated.scene import make_rigid
    from newton_demo.earth_articulated.kernels import collect_wrench
    config = load_config()
    q = prepare(config)['q'][1200]
    device = initialize('cpu')
    model = make_rigid(config, q, device)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    bucket = state.body_q.numpy()[2]
    from newton_demo.earth_articulated.kinematics import rotate_y
    length, _, height = config['excavator']['bucket_size_m']
    tip = bucket[:3]+rotate_y([-length, 0, -height], np.sum(q))
    np.testing.assert_allclose(tip[[0, 2]], forward(q, config)[:2], atol=2e-7)
    # Two impulses on one body; torque reference is transformed center of mass.
    impulses = np.array([[1., 2., 3.], [-2., 1., .5]])
    positions = np.array([[1., 0., 0.], [0., 1., 0.]])
    poses = wp.array([[.2, .3, .4, 0, 0, 0, 1]], dtype=wp.transform, device=device)
    com = wp.array([[.1, 0, 0]], dtype=wp.vec3, device=device)
    wrench = wp.zeros((1, 6), dtype=wp.float64, device=device)
    interval = .02
    wp.launch(collect_wrench, 2, inputs=[interval,
        wp.array(impulses, dtype=wp.vec3, device=device), wp.array(positions, dtype=wp.vec3, device=device),
        wp.array([0, 1], dtype=int, device=device), wp.array([0, 0], dtype=int, device=device), poses, com, wrench], device=device)
    expected = np.r_[impulses.sum(axis=0), np.cross(positions-[.3, .3, .4], impulses).sum(axis=0)]
    np.testing.assert_allclose(wrench.numpy()[0]*interval, expected, atol=5e-7)
    # Holding that wrench for four substeps integrates exactly one MPM impulse.
    np.testing.assert_allclose(sum(wrench.numpy()[0]*(interval/4) for _ in range(4)), expected, atol=5e-7)


def test_cavity_excludes_shell_and_outside_mouth():
    from newton_demo.earth_articulated.metrics import cavity_mask
    config = load_config()
    length, width, height = config['excavator']['bucket_size_m']
    points = np.array([[-length/2, 0, -height/2], [-length-.01, 0, -.1],
                       [-length/2, width/2+.01, -.1], [-length/2, 0, -height-.01]])
    np.testing.assert_array_equal(cavity_mask(points, np.array([0, 0, 0, 0, 0, 0, 1]), config), [True, False, False, False])


def test_surrogate_regularizer_gradients_and_split_groups():
    import torch
    from newton_demo.earth_articulated.surrogate import (
        make_model, predict, smoothness_quadratic, smoothness, gradient_check, split_groups)
    from newton_demo.earth_articulated.dataset import LABELS, output_limits
    config = load_config()
    nominal = nominal_controls(config)[1:-1].ravel()
    terms = smoothness_quadratic(config)
    x = torch.tensor(nominal, dtype=torch.float64, requires_grad=True)
    assert float(smoothness(x, terms).detach()) == pytest.approx(prepare(config)['smoothness'], abs=1e-10)
    perturbed = nominal.copy(); perturbed[0] += .005; perturbed[4] += .002
    assert float(smoothness(torch.tensor(perturbed), terms)) == pytest.approx(prepare(config, perturbed)['smoothness'], abs=1e-10)
    torch.manual_seed(2)
    models = [make_model(len(nominal), len(LABELS), config)]
    norm = {'x_mean': nominal.tolist(), 'x_std': np.tile([.03, .03, .1], len(nominal)//3).tolist(),
            'y_scale': np.ones(len(LABELS)).tolist()}
    assert torch.all(predict(models, x, norm) >= 0)
    assert gradient_check(models, norm, config, terms)['passed']
    assert len(output_limits(config)) == len(LABELS)
    theta = np.random.default_rng(0).normal(size=(40, len(nominal)))
    theta[-1] = theta[0]
    splits = split_groups(theta, 2)
    containing = [ids for ids in splits.values() if 0 in ids]
    assert len(containing) == 1 and 39 in containing[0]


def test_optimizer_budgets_and_fd_direction(monkeypatch):
    """On an analytic quadratic, all probes count and the FD search descends."""
    from newton_demo.earth_articulated import optimize as search
    config = load_config()
    bounds = parameter_bounds(config)
    width = np.diff(bounds, axis=1)[:, 0]
    config['simulation']['world_count'] = 8
    monkeypatch.setattr(search, 'analytic_ok', lambda theta, config, rejects: True)

    class Quadratic:
        def __init__(self):
            self.config, self.calls, self.rows = config, 0, []

        def evaluate(self, theta, stage):
            unit = (theta-bounds[:, 0])/width
            assert np.all(unit >= -1e-12) and np.all(unit <= 1+1e-12)
            assert len(theta) % 8 == 0
            rows = [{'search_merit': float(np.sum((x-.25)**2)), 'stage': stage} for x in unit]
            self.calls += len(theta); self.rows.extend(rows)
            return rows

    fd = Quadratic()
    search.finite_difference(fd, 168, 3, [])
    assert fd.calls == 168
    initial = min(r['search_merit'] for r in fd.rows[:8])
    final = min(r['search_merit'] for r in fd.rows[-8:])
    assert final < .01*initial
    cem = Quadratic()
    search.cem(cem, 168, 3, [])
    assert cem.calls == 168
    assert min(r['search_merit'] for r in cem.rows[-24:]) < min(r['search_merit'] for r in cem.rows[:24])


def test_articulated_gpu_dig_reset_and_graph(tmp_path):
    """Actual 9.4 s coupled trajectory, mass/energy labels and complete reset."""
    from newton_demo.common import initialize
    from newton_demo.earth_articulated.environment import Environment
    from newton_demo.earth_articulated.kernels import SCALARS
    from newton_demo.earth_articulated.metrics import cavity_mask
    if initialize('cuda:0') is None:
        pytest.skip('CUDA required for Newton implicit MPM')
    config = load_config()
    env = Environment(config)
    first = env.run()
    record = env.last_record
    row = first['metrics'][0]
    assert row['valid_physics'] and row['feasible'] and row['retained_mass_kg'] > 0
    assert row['hold_initial_mass_kg'] > 0
    assert row['hold_closed_wall_crossing_mass_kg'] == 0
    assert row['total_particle_mass_kg'] == pytest.approx(180., rel=1e-6)
    inside = cavity_mask(record['final_particles'][0], record['body_poses'][-1, 0, 2], config)
    assert record['particle_masses'][0, inside].sum(dtype=float) == pytest.approx(row['retained_mass_kg'])
    power = record['history'][:, 0, SCALARS['pump_power']].astype(float)
    assert np.all(power >= 0)
    assert power.sum()*config['simulation']['rigid_dt_s'] == pytest.approx(row['pump_energy_j'])
    positions = record['final_particles'].copy()
    second = env.run()
    np.testing.assert_array_equal(env.last_record['final_particles'], positions)
    assert second['metrics'][0]['loss'] == row['loss']
    config['simulation']['cuda_graph'] = False
    eager = Environment(config)
    third = eager.run()
    np.testing.assert_allclose(eager.last_record['final_particles'], positions, rtol=0, atol=1e-7)
    assert third['metrics'][0]['pump_energy_j'] == pytest.approx(row['pump_energy_j'], rel=1e-7)


def test_search_configuration_preserves_physical_training_problem():
    from newton_demo.earth_articulated.optimize import configure_search
    original = load_config()
    changed = configure_search(original, {'optimization': {'fd_steps': 8, 'newton_search_budget': 264},
                                          'surrogate': {'optimizer_restarts': 32}})
    assert changed['optimization']['fd_steps'] == 8
    assert original['optimization']['fd_steps'] == 5
    for section in ['simulation', 'soil', 'excavator', 'hydraulics', 'trajectory']:
        assert changed[section] == original[section]
    with pytest.raises(AssertionError, match='new data'):
        configure_search(original, {'soil': {'density_kg_m3': 2000}})
    with pytest.raises(AssertionError, match='Unsupported'):
        configure_search(original, {'surrogate': {'hidden_width': 128}})
    with pytest.raises(AssertionError, match='verification_candidates'):
        configure_search(original, {'optimization': {'verification_candidates': 0}})
    reference = load_config('configs/earth_articulated/refined.json')
    assert reference['simulation']['grid_spacing_m'] == .03
    assert reference['excavator'] == original['excavator']


def test_proxy_rewind_static_contact_and_world_inertia():
    from newton_demo.earth_articulated.kernels import prepare_proxy_velocity
    from newton_demo.common import initialize
    import warp as wp
    initialize('cpu')
    pose = wp.array([wp.transform([0., 0., 0.], wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), np.pi/2))],
                    dtype=wp.transform, device='cpu')
    actual = wp.zeros(1, dtype=wp.spatial_vector, device='cpu')
    force = wp.array([[0., 0., -19.62, 3., 4., 5.]], dtype=wp.spatial_vector, device='cpu')
    mass = wp.array([20.], dtype=float, device='cpu')
    inertia = wp.array([np.diag([.25, .5, 1.])], dtype=wp.mat33, device='cpu')
    proxy = wp.empty_like(actual)
    wp.launch(prepare_proxy_velocity, dim=1, inputs=[.01, pose, actual, force, mass, inertia, proxy], device='cpu')
    np.testing.assert_allclose(proxy.numpy()[0], [0., 0., .00981, -.03, -.02, -.0125], atol=1e-7)
    np.testing.assert_array_equal(actual.numpy(), np.zeros((1, 6)))
    # A 2 kg load and 20 kg contact proxy must both remain still after the
    # frictionless normal contact impulse balances the load's gravity impulse.
    falling_load_velocity = -9.81*.01
    impulse = (float(proxy.numpy()[0, 2])-falling_load_velocity)/(1/2+1/20)
    assert falling_load_velocity+impulse/2 == pytest.approx(0., abs=1e-8)
    assert float(proxy.numpy()[0, 2])-impulse/20 == pytest.approx(0., abs=1e-8)


def test_search_batches_charge_only_actual_worlds(monkeypatch, tmp_path):
    from newton_demo.earth_articulated import optimize as search
    config = load_config()
    config['simulation']['world_count'] = 32
    created, executed = [], []

    class RecordedEnvironment:
        def __init__(self, settings):
            self.worlds = settings['simulation']['world_count']
            self.setup_seconds = .25
            created.append(self.worlds)

        def run(self, parameters):
            assert len(parameters) == self.worlds
            executed.append(self.worlds)
            return {'metrics': [{'feasible': True} for _ in parameters],
                    'wall_seconds': 1., 'host_copy_and_metric_seconds': .1}

    monkeypatch.setattr(search, 'Environment', RecordedEnvironment)
    monkeypatch.setattr(search, 'loss', lambda row, config: 0.)
    monkeypatch.setattr(search, 'merit', lambda row, config: 0.)
    evaluator = search.Evaluator(config, tmp_path)
    for count in [40, 24, 8]:
        assert len(evaluator.evaluate(np.zeros((count, 12)), 'test')) == count
    assert created == [32, 8, 24]
    assert executed == [32, 8, 24, 8]
    assert evaluator.calls == len(evaluator.rows) == 72
    assert sum(b['world_count'] for b in evaluator.batches) == 72
