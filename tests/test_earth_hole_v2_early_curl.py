"""Filtered, device-local early curl and real coarse-soil cylinder integration."""

import inspect
import json
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from newton_demo.earth_hole import cylinder_episode, dig, episode, motion
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.episode import EARLY_CURL_FILTER_S, WIDTH, early_curl_update
from newton_demo.earth_hole.machine import world_point


def test_filter_rejects_short_spike_trips_sustained_load_and_records_missing_exit():
    dt, samples, worlds = .00125, 100, 3
    history = np.zeros((samples, worlds, WIDTH), dtype=np.float32)
    history[:, :, 22] = -1500.
    history[:, 0, 22] = -1100.
    history[10:14, 0, 22] = -1500.  # 5 ms, full-limit spike above the real 1200 Nm threshold.
    def array(values, dtype=float):
        return wp.array(values, dtype=dtype, device="cpu")
    index = array([1], int)
    filtered = array([1100.]*worlds)
    filtered_history = wp.zeros((samples, worlds), device="cpu")
    progress, phase, start = array([100.]*worlds), array([1]*worlds, int), array([0]*worlds, int)
    lookup = np.tile([500, 500, -1], (101, 1))
    deadlines, ends = array(np.full((worlds, 3), 200), int), array(np.full((worlds, 3), 200), int)
    arrivals = array(np.full((worlds, 3), -1), int)
    trips, exits, branches, unavailable = [array([-1]*worlds, int) for _ in range(4)]
    torque, row = array([0.]*worlds), array([0.]*worlds)
    for sample in range(samples):
        index.assign([sample+1])
        wp.launch(early_curl_update, dim=worlds, inputs=[index, array(history),
            1-np.exp(-dt/EARLY_CURL_FILTER_S), 1200., filtered, filtered_history, array([1]*worlds, int),
            progress, phase, start, array(lookup, int), array(np.full((101, worlds), 97), int),
            array([20]*worlds, int), deadlines, ends, arrivals, array([0]*worlds, int),
            trips, torque, row, exits, branches, unavailable], device="cpu")
    assert trips.numpy()[0] == -1 and filtered_history.numpy()[:, 0].max() < 1200.
    assert trips.numpy()[1] == 12 and torque.numpy()[1] >= 1200.
    assert progress.numpy().tolist() == [100., 500., 100.]
    assert phase.numpy().tolist() == [1, 2, 1]
    assert exits.numpy().tolist() == [-1, 97, -1]
    assert arrivals.numpy()[1, 1] == start.numpy()[1] == 12
    assert deadlines.numpy()[1, 2] == ends.numpy()[1, 2] == 520
    assert ends.numpy()[1, 1] == 500  # Curl's 2x timeout counts from its own start.
    assert trips.numpy()[2] == -1 and unavailable.numpy()[2] == 12
    print("FILTER", filtered_history.numpy()[:, 0].max(), trips.numpy(), torque.numpy())


def test_gate_uses_stick_limit_after_early_curl_and_preserves_pd_rule():
    update = cylinder_episode.update_load_limit
    factor = (1200.-490.)/(1500.-490.)
    assert update(.7, .6, 1210., early_curl=True) == pytest.approx(.6*factor)
    assert update(.7, .149, 1210., early_curl=True) == .7
    assert update(.7, .6, 900., execution="pd_fixed_time") == pytest.approx(.6*(711-490)/(900-490))
    assert factor == pytest.approx(.702970297029703)
    for name, budget in (("shallow", 20), ("deep", 100)):
        config = load_config(f"configs/earth_hole_v2/heuristic_{name}.json")
        assert config["motion"]["early_curl_stick_torque_nm"] == 1200.
        assert config["episode"]["maximum_cycles"] == budget
        assert config["hydraulics"]["idle_power_w"] == 0.


def test_branches_keep_curl_duration_spacing_and_drop_failed_builds():
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json")
    action = dict(yaw_rad=0., end_radius_m=.81, run_m=.23, bottom_z_m=.20)
    reference = motion.build(dig.cycle_without_dump(config, action, .26), config)
    plan = dig.early_curl_branches(reference, config)
    assert plan["branches"] and plan["rejected"]
    first, last = reference["deadline_steps"][:2]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(world_point(reference["pose"][first:last+1], config), axis=0), axis=1))]
    candidates = sorted([b["exit_step"] for b in plan["branches"]]+[r["exit_step"] for r in plan["rejected"]]+[last])
    assert np.diff(distance[np.asarray(candidates)-first]).max() <= .010
    for branch in plan["branches"]:
        assert branch["reference"]["times"][-1] == 3.
        np.testing.assert_array_equal(branch["reference"]["pose"][0], reference["pose"][branch["exit_step"]])
        np.testing.assert_allclose(branch["reference"]["pose"][-1], reference["pose"][-1], atol=1e-12)
        assert 0 <= branch["cut_fraction"] < 1
    print("BRANCHES", len(plan["branches"]), "REJECTED", len(plan["rejected"]),
          "BUILD_SECONDS", plan["build_seconds"], "MAX_CANDIDATE_GAP_M", np.diff(distance[np.asarray(candidates)-first]).max())


def test_export_keeps_nominal_samples_before_backward_jump():
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json")
    action = dict(yaw_rad=0., end_radius_m=.81, run_m=.23, bottom_z_m=.20)
    reference = motion.build(dig.cycle_without_dump(config, action, .26), config)
    plan = dig.early_curl_branches(reference, config)
    branch = plan["branches"][5]
    branch["offset"] = len(reference["times"])
    exit_step, offset = branch["exit_step"], branch["offset"]
    progress = np.array([exit_step-1., exit_step+1., exit_step+2., offset, offset+1.])[:, None]
    pose = np.column_stack([np.interp(progress[:, 0], np.arange(len(reference["times"])), reference["pose"][:, j])
                            for j in range(4)])[:, None]
    record = {"reference_progress": progress.copy(), "reference_pose": pose.copy(), "times": np.arange(4)*.00125}
    def array(values, dtype=float):
        return wp.array(values, dtype=dtype, device="cpu")
    stub = SimpleNamespace(config=config, trip_step=array([3], int), trip_torque=array([1201.]),
        exit_row=array([exit_step], int), trip_row=array([exit_step+3.]), unavailable_step=array([-1], int),
        filtered_stick_history=array(np.zeros((4, 1))))
    episode.Episode.record_curl_branches(stub, record, [reference], [plan])
    np.testing.assert_array_equal(record["reference_pose"][:3], pose[:3])
    np.testing.assert_array_equal(record["reference_pose"][3:, 0], branch["reference"]["pose"][:2])
    assert record["reference_phase"][:, 0].tolist() == [1, 1, 1, 2, 2]
    assert record["early_curl"][0]["early_curl_jump_m"] < .01


@pytest.fixture(scope="module", params=[260., 1200.], ids=["trip", "nominal"])
def coarse_episode(request, tmp_path_factory):
    # CPU MPM is diagnostic only. Bypass exactly the CUDA assertion in memory;
    # all motion, physics and test assertions stay active, as in the runbook harness.
    namespace = dict(vars(episode))
    source = textwrap.dedent(inspect.getsource(episode.Episode.make_soil_buffers))
    needle = 'assert self.device.is_cuda, "Coupled MPM uses CUDA"'
    assert source.count(needle) == 1
    exec(compile(source.replace(needle, "pass"), episode.__file__, "exec"), namespace)
    output = tmp_path_factory.mktemp(f"coarse_{int(request.param)}")
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json", {
        "simulation": {"device": "cpu", "particle_spacing_m": .04, "mpm_iterations": 10},
        "episode": {"maximum_cycles": 1}, "visualization": {"record_particles": False},
        "motion": {"early_curl_stick_torque_nm": request.param}})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(episode.Episode, "make_soil_buffers", namespace["make_soil_buffers"])
        result = cylinder_episode.run_episode(config, output)
    return output, result, request.param == 260.


def test_real_coarse_cycle_is_feasible_valid_removes_soil_and_exports_branch(coarse_episode):
    from matplotlib.image import imread
    output, result, tripped = coarse_episode
    assert result["cycles_run"] == 1 and result["feasible"] and result["valid_physics"]
    row = result["cycles"][0]
    assert row["removed_mass_kg"] > 0
    assert row["early_curl"] is tripped
    assert json.loads((output/"cycles/001.json").read_text()) == row
    movement = row["motion"]["dig"]
    for field in ("early_curl", "early_curl_trip_time_s", "early_curl_filtered_stick_torque_nm",
                  "early_curl_exit_step", "early_curl_exit_pose", "early_curl_cut_fraction"):
        assert row[field] == movement[field]
    assert all(a["arrived"] for a in movement["arrival"])
    assert movement["maximum_tracking_error_m"] < .05
    assert movement["phase_durations"][2]["nominal_duration_s"] == 3.
    if tripped:
        assert 2.5 < row["early_curl_trip_time_s"] < 5.5
        assert row["early_curl_filtered_stick_torque_nm"] >= 260.
        assert 0 < row["early_curl_cut_fraction"] < 1
        assert row["early_curl_exit_step"]*.00125 <= row["early_curl_trip_clock_s"]
        assert movement["arrival"][1]["time_s"] == row["early_curl_trip_time_s"]
        assert row["next_load_limit_l_m"] == pytest.approx(cylinder_episode.update_load_limit(
            .7, row["load_l_m"], 1500.))
    else:
        assert row["early_curl_trip_time_s"] is None
        assert row["motion"]["duration_s"] == 10.5
    folder = output/"cycle_001_0_dig"
    with np.load(folder/"trajectory.npz") as saved:
        assert len(saved["reference_times"]) == len(saved["history"])+1
        assert saved["reference_pose"].shape == (len(saved["history"])+1, 1, 4)
        assert set(saved["phase"].tolist()) == {0, 1, 2}
        assert len(saved["filtered_stick_torque_nm"]) == len(saved["history"])
        if tripped:
            config = json.loads((folder/"config.json").read_text())
            nominal = motion.build(dig.cycle_without_dump(config, row["action"], row["top_z_m"],
                entry_rad=np.radians(row["entry_angle_deg"])), config)
            trip = round(row["early_curl_trip_time_s"]/.00125)
            clock = saved["execution_history"][:trip, 0, 0]
            expected = np.column_stack([np.interp(clock, np.arange(len(nominal["times"])),
                nominal["pose"][:, j]) for j in range(4)])
            np.testing.assert_array_equal(saved["reference_pose"][:trip, 0], expected)
            np.testing.assert_array_equal(saved["reference_pose"][trip, 0], row["early_curl_exit_pose"])
            assert saved["filtered_stick_torque_nm"][trip-1, 0] == row["early_curl_filtered_stick_torque_nm"]
            q = episode.joint_field(saved["history"][trip, 0], "q")
            error = np.linalg.norm(world_point(episode.forward(q, config), config)-
                                   world_point(np.asarray(row["early_curl_exit_pose"]), config))
            assert error == pytest.approx(movement["arrival"][1]["position_error_m"], abs=1e-7)
    assert imread(folder/"cycle.png").shape[0] > 0
    assert json.loads((folder/"metrics.json").read_text())["metrics"] == movement
    print("COARSE_EPISODE", output, json.dumps({key: row[key] for key in (
        "early_curl", "early_curl_trip_time_s", "early_curl_filtered_stick_torque_nm",
        "early_curl_cut_fraction", "early_curl_branch_count", "early_curl_build_seconds",
        "removed_mass_kg", "estimated_pump_energy_j", "next_load_limit_l_m")}))
