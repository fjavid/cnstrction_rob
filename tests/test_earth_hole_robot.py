"""Four-joint machine: frames, Jacobians, cycle references, actuation and the controller clock."""

import copy

import numpy as np
import pytest

from newton_demo.common import ROOT
from newton_demo.earth_articulated.kinematics import cylinder_geometry
from newton_demo.earth_hole import actuation, machine, motion
from newton_demo.earth_hole.config import load_config


def air_config(**simulation):
    config = load_config(ROOT/"configs/earth_hole/air.json")
    config["simulation"].update(device="cpu", **simulation)
    return config


def test_formulas_match_newton_frames_and_swing_direction():
    import newton
    import warp as wp
    from newton_demo.common import initialize
    from newton_demo.earth_hole.scene import make_machine
    config = air_config()
    device = initialize("cpu")
    length, _, height = config["excavator"]["bucket_size_m"]
    for q in np.array([[0., -.6, 1., .2], [.7, -.2, .9, -.8], [-1.2, .1, 1.6, 1.1]]):
        with wp.ScopedDevice(device):
            model = make_machine(config, q, device)
            state = model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state)
            body_q = state.body_q.numpy()
        lip = np.array(wp.transform_point(wp.transform(*body_q[3]), wp.vec3(-length, 0., -height)))
        pose = machine.forward(q, config)
        np.testing.assert_allclose(lip, machine.world_point(pose, config), atol=2e-6)
        np.testing.assert_allclose(body_q[1:, :3], machine.joint_origins(q, config), atol=2e-6)
        # Bucket orientation is Rz(yaw) Ry(pitch): its +x axis in the world.
        axis = np.array(wp.quat_rotate(wp.quat(*body_q[3, 3:]), wp.vec3(1., 0., 0.)))
        expected = [np.cos(pose[2])*np.cos(pose[3]), np.cos(pose[2])*np.sin(pose[3]), -np.sin(pose[2])]
        np.testing.assert_allclose(axis, expected, atol=2e-6)
    # Positive swing carries the lip toward +y; the arm reaches along +x at zero swing.
    centre = machine.world_point(machine.forward([0., -.6, 1., .2], config), config)
    turned = machine.world_point(machine.forward([.3, -.6, 1., .2], config), config)
    assert centre[1] == pytest.approx(config["excavator"]["swing_axis_xy_m"][1]) and turned[1] > centre[1]
    np.testing.assert_allclose(model.body_mass.numpy()[:4], machine.mass_properties(config)[0])


def test_inverse_round_trip_and_analytic_jacobians():
    config = air_config()
    rng = np.random.default_rng(0)
    q = np.column_stack([rng.uniform(-1.5, 1.5, 20), rng.uniform(-1., .2, 20), rng.uniform(.5, 1.8, 20),
                         rng.uniform(-1., 1., 20)])
    pose = machine.forward(q, config)
    for row, target in zip(q, pose):
        np.testing.assert_allclose(machine.inverse(target, config, seed=row)[0], row, atol=1e-9)
    step = 1e-6
    for row in q[:5]:
        numeric_point = np.stack([(machine.world_point(machine.forward(row+step*e, config), config)
                                   -machine.world_point(machine.forward(row-step*e, config), config))/(2*step)
                                  for e in np.eye(4)], axis=1)
        numeric_task = np.stack([(machine.forward(row+step*e, config)-machine.forward(row-step*e, config))/(2*step)
                                 for e in np.eye(4)], axis=1)
        np.testing.assert_allclose(machine.point_jacobian(row, config), numeric_point, atol=1e-8)
        np.testing.assert_allclose(machine.task_jacobian(row, config), numeric_task, atol=1e-8)
    with pytest.raises(AssertionError, match="swing axis"):
        machine.inverse([.2, .6, 0., 0.], config)
    with pytest.raises(AssertionError, match="Unreachable"):
        machine.inverse([1.9, .6, 0., 0.], config)


def test_cycle_reference_is_continuous_counts_variables_and_rejects_bad_paths():
    config = air_config()
    phases = config["cycles"]["reference"]
    reference = motion.build(phases, config)
    dt = config["simulation"]["control_dt_s"]
    assert reference["free_variables"] == 4*(2-2)+4*(6-2)+4*(3-2)+0+0 == 20
    assert motion.free_variable_count([{"points": np.zeros((6, 4))}]) == 16
    # Stop-to-stop: zero joint rate at every deadline, and no jump between samples.
    assert np.abs(reference["qd"][reference["deadline_steps"]]).max() < 1e-9
    assert np.abs(np.diff(reference["q"], axis=0)).max() < 1.05*np.abs(reference["qd"]).max()*dt
    np.testing.assert_allclose(reference["pose"][reference["deadline_steps"][1]], phases[1]["points"][-1])
    # Joint rates integrate to the joint path.
    np.testing.assert_allclose(np.cumsum(reference["qd"], axis=0)[-1]*dt, reference["q"][-1]-reference["q"][0], atol=2e-3)
    fast = copy.deepcopy(phases)
    fast[2]["duration_s"] = .5
    with pytest.raises(AssertionError, match="speed|acceleration"):
        motion.build(fast, config)
    broken = copy.deepcopy(phases)
    broken[1]["points"][0][0] += .01
    with pytest.raises(AssertionError, match="does not start"):
        motion.build(broken, config)
    low = copy.deepcopy(phases)
    low[1]["points"][2][1] = -.05
    with pytest.raises(AssertionError, match="floor"):
        motion.build(low, config)


def test_cylinder_virtual_work_motor_efficiency_and_shared_pump():
    config = air_config()
    hyd, motor = config["hydraulics"], config["hydraulics"]["swing_motor"]
    rng = np.random.default_rng(1)
    q = np.column_stack([rng.uniform(-.9, .2, 50), rng.uniform(.5, 1.8, 50), rng.uniform(-1., 1., 50)])
    rate, torque = rng.uniform(-1, 1, (50, 3)), rng.uniform(-300, 300, (50, 3))
    _, transmission = cylinder_geometry(q, machine.arm_config(config))
    force, speed = torque/transmission, transmission*rate
    np.testing.assert_allclose(force*speed, torque*rate, rtol=1e-12)
    swing_torque, swing_rate = rng.uniform(-900, 900, 50), rng.uniform(-1.2, 1.2, 50)
    result = actuation.evaluate(force, speed, swing_torque, swing_rate, config)
    driving = swing_torque*swing_rate > 0
    hydraulic = (result["swing_inlet_pressure"]-hyd["return_pressure_pa"])*result["swing_inlet_flow"]
    efficiency = motor["mechanical_efficiency"]*motor["volumetric_efficiency"]
    loaded = driving & (result["swing_inlet_pressure"] > hyd["minimum_inlet_pressure_pa"])
    assert loaded.sum() > 10
    np.testing.assert_allclose((swing_torque*swing_rate)[loaded], efficiency*hydraulic[loaded], rtol=1e-12)
    # Braking takes makeup flow at makeup pressure and returns nothing to the pump.
    assert np.all(result["swing_inlet_pressure"][~driving] == hyd["minimum_inlet_pressure_pa"])
    assert np.all(result["pump_power"] >= 0)
    np.testing.assert_allclose(result["total_flow"], result["cylinder_inlet_flow"].sum(axis=-1)+result["swing_inlet_flow"])
    np.testing.assert_allclose(result["hydraulic_power"], result["supply_pressure"]*result["total_flow"])
    assert np.all(result["supply_pressure"] >= result["swing_inlet_pressure"]+hyd["valve_margin_pa"]-1e-6)
    # A swing-only motion: every joule of pump input is flow to the motor at its own supply pressure.
    alone = actuation.evaluate(np.zeros(3), np.zeros(3), 400., .8, config)
    inlet = hyd["return_pressure_pa"]+400./(motor["mechanical_efficiency"]*motor["displacement_m3_per_rad"])
    flow = motor["displacement_m3_per_rad"]*.8/motor["volumetric_efficiency"]
    assert alone["pump_power"] == pytest.approx((inlet+hyd["valve_margin_pa"])*flow/hyd["pump_efficiency"])
    # The pressure limit caps the torque, and a flow above the pump limit is flagged.
    limit = motor["mechanical_efficiency"]*motor["displacement_m3_per_rad"]*(
        hyd["pressure_limit_pa"]-hyd["valve_margin_pa"]-hyd["return_pressure_pa"])
    assert actuation.evaluate(np.zeros(3), np.zeros(3), 1e5, .5, config)["swing_torque"] == pytest.approx(limit)
    assert actuation.evaluate(np.zeros(3), np.full(3, .29), 0., 1.5, config)["flow_exceeded"]
    assert not alone["flow_exceeded"]


@pytest.fixture(scope="module")
def swing_run():
    """One short CPU run: swing by 0.5 rad with the arm held, then hold."""
    from newton_demo.earth_hole.episode import Episode
    config = air_config(rigid_dt_s=.000625)
    park = config["motion"]["park_pose"]
    phases = [{"name": "swing", "duration_s": 1., "dwell_s": .2, "points": [park, [park[0], park[1], park[2], .5]]}]
    reference = motion.build(phases, config)
    episode = Episode(config, park, 1.5)
    return config, reference, episode.run_cycle([reference])


def test_controller_matches_the_cpu_reference_on_its_own_clock(swing_run):
    from newton_demo.earth_hole.episode import SCALARS, cycle_metrics, joint_field
    config, reference, record = swing_run
    history = record["history"][:, 0].astype(float)
    # One row per controller period although the rigid step is half of it.
    assert len(history) == round(1.2/config["simulation"]["control_dt_s"]) == 960
    assert len(record["body_poses"]) == round(1.2/config["simulation"]["coupling_dt_s"])+1
    requested, rate = joint_field(history, "requested_torque"), joint_field(history, "qd")
    transmission = joint_field(history, "transmission")[:, 1:]
    expected = actuation.evaluate(requested[:, 1:]/transmission, joint_field(history, "actuator_speed")[:, 1:],
                                  requested[:, 0], rate[:, 0], config)
    np.testing.assert_allclose(joint_field(history, "delivered_torque")[:, 0], expected["swing_torque"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(joint_field(history, "delivered_torque")[:, 1:], expected["cylinder_force"]*transmission,
                               rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(history[:, SCALARS["total_flow"]], expected["total_flow"], rtol=1e-4, atol=1e-9)
    np.testing.assert_allclose(history[:, SCALARS["pump_power"]], expected["pump_power"], rtol=2e-4, atol=1e-2)
    metrics = cycle_metrics(record, reference, config)
    assert metrics["feasible"] and metrics["maximum_tracking_error_m"] < .002
    assert metrics["estimated_pump_energy_j"] > 0 and metrics["estimated_pump_energy_by_actuator_j"][0] > 0
    np.testing.assert_allclose(sum(metrics["estimated_pump_energy_by_actuator_j"]), metrics["estimated_pump_energy_j"], rtol=1e-9)


def test_swing_torque_sign_and_inertia_match_the_rigid_model(swing_run):
    from newton_demo.earth_hole.episode import joint_field
    config, reference, record = swing_run
    history = record["history"][:, 0].astype(float)
    dt = config["simulation"]["control_dt_s"]
    torque, rate = joint_field(history, "delivered_torque")[:, 0], joint_field(history, "qd")[:, 0]
    peak = int(rate.argmax())
    assert rate[peak] > .5 and torque[:peak//2].mean() > 0      # positive torque starts a positive swing
    # Angular impulse up to the fastest sample against the swing inertia of the held arm.
    inertia = torque[:peak].sum()*dt/rate[peak]
    assert inertia == pytest.approx(machine.swing_inertia(reference["q"][0], config), rel=2e-3)
    final = record["final_q"][0]
    assert final[0] == pytest.approx(.5, abs=2e-3) and np.abs(final[1:]-reference["q"][0, 1:]).max() < 3e-4


def test_missed_deadline_is_reported_even_when_the_dwell_recovers():
    from newton_demo.earth_hole.episode import Episode, cycle_metrics
    config = air_config()
    config["excavator"]["torque_limits_nm"][0] = 70.      # a swing drive too weak for this deadline
    park = config["motion"]["park_pose"]
    phases = [{"name": "swing", "duration_s": 1., "dwell_s": 1.5, "points": [park, [park[0], park[1], park[2], .5]]}]
    reference = motion.build(phases, config)
    record = Episode(config, park, 2.5).run_cycle([reference])
    metrics = cycle_metrics(record, reference, config)
    assert not metrics["arrival"][0]["arrived"] and "deadline_missed" in metrics["failure_reasons"]
    assert metrics["final_position_error_m"] < config["motion"]["arrival_tolerance_m"]   # the dwell caught up
    assert not metrics["feasible"]
