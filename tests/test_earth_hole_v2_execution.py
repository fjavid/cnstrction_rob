"""The valve servo, device progress clock and their limits on the real rigid arm."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from newton_demo.earth_hole import machine, motion
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.episode import (CLOCK_FULL_ERROR_M, CLOCK_STOP_ERROR_M, FLOW_POSITION_GAIN,
    Episode, cycle_metrics, joint_field, shared_flow_scale)


def air_config(mode="flow_elastic_time", **simulation):
    return load_config("configs/earth_hole/air.json", {"simulation": {"device": "cpu", "execution": mode, **simulation}})


def swing_reference(config, duration=1., dwell=.2, angle=.5):
    park = config["motion"]["park_pose"]
    return motion.build([{"name": "swing", "duration_s": duration, "dwell_s": dwell,
                          "points": [park, [*park[:3], angle]]}], config)


@pytest.mark.parametrize("rigid_dt", [.00125, .000625])
def test_stick_load_stiffness_and_settling(rigid_dt):
    pose = [.95, .15, -.3, 0.]
    measured = {}
    for mode in ("pd_fixed_time", "flow_elastic_time"):
        config = air_config(mode, rigid_dt_s=rigid_dt)
        reference = motion.build([{"name": "loaded_hold", "duration_s": 1., "points": [pose]*2}], config)
        episode = Episode(config, pose, 2.)
        wrench = np.zeros((4, 6), dtype=np.float32)
        # Spatial vectors store linear then angular. Opposite torques on stick
        # and boom make a pure external stick-joint torque, with no boom load.
        wrench[1, 4], wrench[2, 4] = -1000., 1000.
        episode.wrench.assign(wrench)
        record = episode.run_cycle([reference])
        history = record["history"][:, 0].copy()
        q = joint_field(history, "q")[-160:]
        lag = reference["q"][-1]-q.mean(axis=0)
        lip_error = np.linalg.norm(machine.world_point(machine.forward(q, config), config)-
                                   machine.world_point(pose, config), axis=1)
        expected = -1000./(config["excavator"]["kp"][2] if mode == "pd_fixed_time" else
                            FLOW_POSITION_GAIN*config["excavator"]["kd"][2])
        assert lag[2] == pytest.approx(expected, rel=.01, abs=2e-5)
        assert np.abs(joint_field(history, "qd")[-160:]).max() < .003
        assert np.ptp(lip_error) < .0001
        if mode == "flow_elastic_time":
            assert lip_error.max() < .005
        measured[mode] = {"lip_lag_mm": float(lip_error.mean()*1000), "stick_lag_rad": float(lag[2]),
                          "tail_speed_rad_s": float(np.abs(joint_field(history, "qd")[-160:]).max())}
    print("STIFFNESS", rigid_dt, measured)


def test_unloaded_clock_is_nominal_and_dwell_is_not_stretched():
    config = air_config()
    reference = swing_reference(config)
    record = Episode(config, config["motion"]["park_pose"], 2.5).run_cycle([reference])
    metrics = cycle_metrics(record, reference, config)
    np.testing.assert_array_equal(record["execution_history"][:, 0, 1], 1.)
    np.testing.assert_array_equal(record["reference_progress"][:, 0], np.arange(961))
    assert metrics["duration_s"] == pytest.approx(1.2)
    assert metrics["phase_durations"][0]["actual_duration_s"] == 1.
    assert metrics["feasible"]
    print("UNLOADED", metrics["maximum_tracking_error_m"], metrics["phase_durations"])


def test_blocked_world_stalls_expires_at_twice_nominal_and_does_not_delay_other_clock():
    config = air_config(world_count=2)
    config["excavator"]["torque_limits_nm"][0] = .001
    blocked = swing_reference(config, duration=1., dwell=0.)
    park = config["motion"]["park_pose"]
    idle = motion.build([{"name": "hold", "duration_s": 1., "points": [park]*2}], config)
    record = Episode(config, park, 2.5).run_cycle([blocked, idle])
    failed = cycle_metrics(record, blocked, config, 0)
    passed = cycle_metrics(record, idle, config, 1)
    assert "deadline_missed" in failed["failure_reasons"]
    assert failed["phase_durations"][0]["actual_duration_s"] == 2.
    assert failed["phase_durations"][0]["stretch_limit_missed"]
    assert record["execution_history"][-1, 0, 1] < .001
    rates = record["execution_history"][:, 0, 1]
    assert np.all((rates >= 0) & (rates <= 1)) and np.any((rates > .1) & (rates < .9))
    rows = record["reference_progress"][:-1, 0]
    assert np.any(rows != np.floor(rows))
    expected_q = np.column_stack([np.interp(rows, np.arange(len(blocked["times"])), blocked["q"][:, j])
                                  for j in range(4)])
    np.testing.assert_allclose(joint_field(record["history"][:, 0], "q_ref"), expected_q, atol=2e-7)
    assert failed["maximum_tracking_error_m"] < CLOCK_STOP_ERROR_M+.001
    assert passed["feasible"] and passed["duration_s"] == 1.
    assert record["finish_steps"].tolist() == [1600, 800]
    single = copy.deepcopy(config)
    single["simulation"]["world_count"] = 1
    alone = Episode(single, park, 2.5).run_cycle([idle])
    np.testing.assert_allclose(record["history"][:800, 1], alone["history"][:, 0], atol=1e-6, rtol=1e-6)
    print("BLOCKED", failed["phase_durations"], "OTHER", passed["phase_durations"])


@wp.kernel
def flow_share_test(command: wp.array[wp.vec4], trans: wp.vec4, cap: wp.array[float], ann: wp.array[float],
                    output: wp.array[wp.vec4], scales: wp.array[float]):
    i = wp.tid()
    scale = shared_flow_scale(command[i], trans, cap, ann, .00008/.95, .0008)
    output[i] = scale*command[i]
    scales[i] = scale


def test_shared_pump_scales_every_speed_by_one_factor_per_world():
    commands = np.array([[10., 10., -10., 10.], [.01, -.02, .01, -.01]], dtype=np.float32)
    trans = np.array([1., .2, -.2, .1])
    cap = np.array([.002, .0016, .0013], dtype=np.float32)
    ann = .7*cap
    output, scales = wp.zeros(2, dtype=wp.vec4, device="cpu"), wp.zeros(2, device="cpu")
    wp.launch(flow_share_test, dim=2, inputs=[wp.array(commands, dtype=wp.vec4, device="cpu"), wp.vec4(*trans),
        wp.array(cap, device="cpu"), wp.array(ann, device="cpu"), output, scales], device="cpu")
    speed = output.numpy()*trans
    flow = .00008/.95*np.abs(speed[:, 0])+(np.abs(speed[:, 1:])*np.where(speed[:, 1:] >= 0, cap, ann)).sum(axis=1)
    assert scales.numpy()[0] < 1 and scales.numpy()[1] == 1
    np.testing.assert_allclose(output.numpy()/commands, scales.numpy()[:, None]*np.ones((2, 4)), rtol=1e-6)
    assert flow[0] == pytest.approx(.0008, rel=1e-6)
    assert flow[1] < .0008
    print("FLOW", scales.numpy(), flow)


def test_cpu_graph_request_uses_identical_uncaptured_history():
    histories = []
    for capture in (False, True):
        config = air_config(cuda_graph=capture)
        park = config["motion"]["park_pose"]
        reference = motion.build([{"name": "hold", "duration_s": .05, "points": [park]*2}], config)
        episode = Episode(config, park, .1)
        assert episode.graph is None  # Warp CUDA graphs cannot capture a CPU device.
        histories.append(episode.run_cycle([reference])["history"].copy())
    np.testing.assert_array_equal(*histories)
    assert CLOCK_FULL_ERROR_M < CLOCK_STOP_ERROR_M < config["motion"]["arrival_tolerance_m"]


def test_config_scope_preserves_previous_experiments():
    for name in ("scene", "lip_pilot", "target"):
        assert load_config(f"configs/earth_hole_v2/{name}.json").get("simulation", {}).get("execution", "pd_fixed_time") == "pd_fixed_time"
    for name in ("heuristic_shallow", "heuristic_deep"):
        assert load_config(f"configs/earth_hole_v2/{name}.json")["simulation"]["execution"] == "flow_elastic_time"


def test_multiple_phase_deadlines_and_cycle_time_cap():
    config = air_config()
    park = config["motion"]["park_pose"]
    reference = motion.build([{"name": name, "duration_s": .05, "dwell_s": .025, "points": [park]*2}
                              for name in ("first", "second")], config)
    record = Episode(config, park, .2).run_cycle([reference])
    metrics = cycle_metrics(record, reference, config)
    assert [r["time_s"] for r in metrics["arrival"]] == [.05, .125]
    assert [r["actual_duration_s"] for r in metrics["phase_durations"]] == [.05, .05]
    assert metrics["duration_s"] == .15 and metrics["reference_completed"]
    blocked = air_config()
    blocked["excavator"]["torque_limits_nm"][0] = .001
    reference = swing_reference(blocked, dwell=0.)
    record = Episode(blocked, park, 1.).run_cycle([reference])
    metrics = cycle_metrics(record, reference, blocked)
    assert metrics["duration_s"] == 1.
    assert not metrics["reference_completed"] and "deadline_missed" in metrics["failure_reasons"]
    assert metrics["phase_durations"][0]["maximum_cycle_reached"]


def test_fractional_clock_finish_charges_the_last_coupling_interval():
    from newton_demo.earth_hole.episode import SCALARS
    config = air_config()
    park = config["motion"]["park_pose"]
    reference = motion.build([{"name": "hold", "duration_s": .05, "points": [park]*2}], config)
    record = Episode(config, park, .1).run_cycle([reference])
    # A completed world with three controller holds left in the current coupling
    # still consumed their measured energy. Arrival is kept at its exact sample.
    record["finish_steps"][0] = 37
    record["phase_arrival_steps"][0, 0] = 37
    metrics = cycle_metrics(record, reference, config)
    assert metrics["duration_s"] == .05
    assert metrics["arrival"][0]["time_s"] == 37*.00125
    assert metrics["estimated_pump_energy_j"] == pytest.approx(
        record["history"][:, 0, SCALARS["pump_power"]].astype(float).sum()*.00125)


@pytest.fixture(scope="module")
def stretched_export_case():
    config = load_config("configs/earth_hole_v2/heuristic_deep.json", {"simulation": {"device": "cpu"}})
    config.pop("soil")  # Real blocked rigid dynamics; the caller tests stub soil and choice only.
    config["excavator"]["torque_limits_nm"][0] = .001
    park = config["motion"]["park_pose"]
    reference = motion.build([{"name": "cut", "duration_s": 1., "points": [park, [*park[:3], .5]]}], config)
    record = Episode(config, park, 2.5).run_cycle([reference])
    movement = cycle_metrics(record, reference, config)
    assert len(record["history"]) == 1600 and len(reference["times"]) == 801
    assert "deadline_missed" in movement["failure_reasons"]
    # Reuse the stretched record in the hold slots to exercise all three exports.
    record["particles"] = np.zeros((1, 1, 3))
    records = {key: copy.deepcopy(record) for key in ("dig", "rest_before", "rest_after")}
    records.update(hold_references=[reference], stepping_seconds=3*record["wall_seconds"])
    metrics = [{"dig": movement, "rests": [movement, movement], "feasible": False,
                "duration_s": 3*movement["duration_s"], "energy_kind": movement["energy_kind"],
                "estimated_pump_energy_j": 3*movement["estimated_pump_energy_j"]}]
    return config, reference, records, metrics


def assert_stretched_export(output, reference, record):
    from matplotlib.image import imread
    assert imread(output/"cycle.png").shape[0] > 0
    with np.load(output/"trajectory.npz") as saved:
        assert saved["reference_times"].shape == (1601,)
        assert saved["reference_times"][-1] == 2.
        np.testing.assert_array_equal(saved["reference_pose"], record["reference_pose"])
        np.testing.assert_array_equal(saved["phase"], reference["phase"][record["reference_progress"][:, 0].astype(int)])
    saved_metrics = json.loads((output/"metrics.json").read_text())
    assert saved_metrics["deadlines_s"] == [None]
    assert saved_metrics["metrics"]["phase_durations"][0]["actual_duration_s"] == 2.
    assert "deadline_missed" in saved_metrics["metrics"]["failure_reasons"]
    # Export must not change the nominal plan that the caller still owns.
    assert reference["times"].shape == (801,) and reference["times"][-1] == 1.
    np.testing.assert_array_equal(reference["deadline_steps"], [800])


def test_stretched_cycle_saves_and_plots_without_error(tmp_path, stretched_export_case):
    from newton_demo.earth_hole.simulate import save_cycle
    config, reference, records, metrics = copy.deepcopy(stretched_export_case)
    output = save_cycle(tmp_path, "blocked", config, reference, records["dig"], metrics[0]["dig"], "Blocked arm")
    assert_stretched_export(output, reference, records["dig"])


def test_deep_cylinder_episode_exports_stretched_dig_and_holds(tmp_path, monkeypatch, stretched_export_case):
    from newton_demo.earth_hole import cylinder_episode, episode, removal
    config, reference, records, metrics = copy.deepcopy(stretched_export_case)
    config["episode"]["maximum_cycles"] = 1
    points = records["dig"]["particles"]
    stub = SimpleNamespace(worlds=1, particles_per_world=1, graph=None, device="cpu", statics=[],
        settle=lambda seconds: {"positions": points, "velocities": points, "mass": 1.},
        mpm=SimpleNamespace(check_sparse_grid_rebuild_status=lambda: None))
    monkeypatch.setattr(episode, "Episode", lambda *args: stub)
    monkeypatch.setattr(removal, "settled_surfaces", lambda *args: [.26])
    monkeypatch.setattr(removal, "dig_step", lambda *args: (
        records, metrics, [{"settled": True, "valid_physics": True}], [1.]))
    fields = {"final_surface": np.zeros((1, 1)), "initial_surface": np.zeros((1, 1))}
    monkeypatch.setattr(cylinder_episode, "cylinder_fill", lambda *args: (
        {"passed": False, "cylinder_fill_fraction": .5, "removed_mass_kg": 1.}, fields))
    monkeypatch.setattr(cylinder_episode, "choose_stroke", lambda *args: (
        {"action": {"yaw_rad": .5}, "reference": reference, "load_l_m": .4, "load_limit_l_m": .7}, [], None))
    monkeypatch.setattr(cylinder_episode, "path_columns", lambda *args: np.zeros((1, 1), dtype=bool))
    monkeypatch.setattr(cylinder_episode, "terrain_diagnostics", lambda *args: {"minimum_soil_depth_under_path_m": .2})
    # The real episode orchestration and exporter remain in use.
    result = cylinder_episode.run_episode(config, tmp_path)
    assert result["cycles_run"] == 1 and not result["feasible"]
    assert result["cycles"][0]["phase_durations"][0]["actual_duration_s"] == 2.
    for step, key in enumerate(("dig", "rest_before", "rest_after")):
        assert_stretched_export(tmp_path/f"cycle_001_{step}_{key}", reference, records[key])


def test_replay_job_exports_stretched_dig_and_holds(tmp_path, monkeypatch, stretched_export_case):
    from newton_demo.earth_hole import replay_strokes, simulate
    config, reference, records, metrics = copy.deepcopy(stretched_export_case)
    points = records["dig"]["particles"]
    source, output = tmp_path/"source", tmp_path/"replay"
    (source/"cycles").mkdir(parents=True)
    (source/"episode.json").write_text(json.dumps({"config": config}))
    np.savez(source/"initial_state.npz", particles=points)
    np.savez(source/"state_005.npz", particles=points, removed=np.zeros((1, 1), dtype=bool))
    (source/"cycles/005.json").write_text(json.dumps({"action": {"yaw_rad": 0.}}))
    chosen = {"action": {"yaw_rad": .5, "end_radius_m": .81, "run_m": .23, "bottom_z_m": .2},
              "top_z_m": .26, "entry_angle_deg": 35., "motion": metrics[0]}
    (source/"cycles/006.json").write_text(json.dumps(chosen))
    stub = SimpleNamespace(graph=None, particles_per_world=1,
        soil_state=SimpleNamespace(particle_q=SimpleNamespace(assign=lambda value: None),
                                   particle_qd=SimpleNamespace(zero_=lambda: None)),
        mpm=SimpleNamespace(reset=lambda state: None, check_sparse_grid_rebuild_status=lambda: None),
        particles=lambda: {"mass": 1.}, remove_particles=lambda mask: None,
        active_particles=lambda: np.ones((1, 1), dtype=bool))
    monkeypatch.setattr(replay_strokes, "Episode", lambda *args: stub)
    monkeypatch.setattr(replay_strokes, "settled_surfaces", lambda *args: [.26])
    monkeypatch.setattr(replay_strokes, "rest", lambda *args, **kwargs: (records["rest_before"], [reference]))
    monkeypatch.setattr(replay_strokes.motion, "build", lambda *args: reference)
    monkeypatch.setattr(replay_strokes, "dig_step", lambda *args: (
        records, metrics, [{"settled": True, "valid_physics": True}], [1.]))
    monkeypatch.setattr(simulate, "soil_checks", lambda *args, **kwargs: {"valid_physics": True})
    # This is the same function the sbatch's replay_strokes CLI calls.
    result = replay_strokes.replay(source, output, cycles=(6,), modes=("flow_elastic_time",))
    assert len(result["runs"]) == 1 and not result["runs"][0]["cut_deadline_reached"]
    run_output = output/"cycle_006_flow_elastic_time"
    assert (run_output/"history.npz").is_file()
    assert json.loads((run_output/"metrics.json").read_text())["cycle"] == 6
    for key in ("dig", "rest_before", "rest_after"):
        assert_stretched_export(run_output/key, reference, records[key])
