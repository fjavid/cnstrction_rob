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


@pytest.mark.parametrize("action, top, entry, duration", [
    # First GPU smoke action: the old outward arc rejected the first 31 exits.
    (dict(yaw_rad=0., end_radius_m=.7899999999999999,
          run_m=.2499999999999999, bottom_z_m=.17822644489858191), .25542735631844765, 35., 4.),
    (dict(yaw_rad=.125586059414767, end_radius_m=.76,
          run_m=.26, bottom_z_m=.19119733825071952), .26018760272459074, 35., 4.),
    (dict(yaw_rad=-.041862019804922324, end_radius_m=.72,
          run_m=.26, bottom_z_m=.17822644489858191), .25491650117200826, 35., 3.),
    # Deep cycles 24/31 cover inner radius/rate limits; 35/41 have short lifts.
    (dict(yaw_rad=-.05602327307534272, end_radius_m=.48,
          run_m=.26, bottom_z_m=.2226193722413372), .18264580769709862, 35., 3.),
    (dict(yaw_rad=0., end_radius_m=.7999999999999999,
          run_m=.2599999999999999, bottom_z_m=.04621502880341148), .2543451270142837, 45., 4.),
    (dict(yaw_rad=-.22409309230137087, end_radius_m=.49,
          run_m=.26, bottom_z_m=.2183671375179118), .17984642456997568, 35., 3.),
    (dict(yaw_rad=.16806981922602815, end_radius_m=.53,
          run_m=.26, bottom_z_m=.17098481860789388), .12590443732896767, 35., 3.),
    # Deep 42 used 4 s for rejected lift options; the accepted arc needs only 3 s.
    (dict(yaw_rad=0., end_radius_m=.6500000000000001,
          run_m=.26, bottom_z_m=.04542727705970861), .21375508634751117, 35., 3.),
], ids=["smoke_1", "smoke_2", "smoke_3", "inner", "deep_31", "deep_35", "deep_41", "deep_42"])
def test_branches_cover_cut_without_changing_nominal_reference(action, top, entry, duration):
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json")
    reference = motion.build(dig.cycle_without_dump(config, action, top, entry_rad=np.radians(entry)), config)
    nominal = {key: value.copy() for key, value in reference.items() if isinstance(value, np.ndarray)}
    plan = dig.early_curl_branches(reference, config)
    assert plan["branches"] and not plan["rejected"]
    assert plan["curl_duration_s"] == duration
    for key, value in nominal.items():
        np.testing.assert_array_equal(reference[key], value)
    first, last = reference["deadline_steps"][:2]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(world_point(reference["pose"][first:last+1], config), axis=0), axis=1))]
    candidates = sorted([b["exit_step"] for b in plan["branches"]]+[r["exit_step"] for r in plan["rejected"]]+[last])
    assert np.diff(distance[np.asarray(candidates)-first]).max() <= .010
    assert plan["branches"][0]["exit_step"] == first
    for branch in plan["branches"]:
        assert branch["reference"]["times"][-1] == duration
        np.testing.assert_array_equal(branch["reference"]["pose"][0], reference["pose"][branch["exit_step"]])
        np.testing.assert_allclose(branch["reference"]["pose"][-1], reference["pose"][-1], atol=1e-12)
        poses = branch["reference"]["pose"]
        assert branch["shape"] in ("arc", "lift")
        if branch["shape"] == "lift" and poses[0, 0] >= poses[-1, 0]:
            assert poses[:, 0].max() <= poses[0, 0]+1e-12
        assert poses[:, 1].min() >= poses[0, 1]-1e-12
        below = poses[:, 1] < top
        assert np.all(poses[below, 0] >= action["end_radius_m"]-1e-12)
        allowance = dig.EARLY_CURL_ARC_INWARD_LIMIT_M if branch["shape"] == "arc" else 0.
        assert np.all(poses[below, 0] >= poses[0, 0]-allowance-1e-12)
        path = np.concatenate([reference["pose"][first:branch["exit_step"]+1], poses[1:]])
        # Flat ground inferred from the entry pose is available without terrain
        # data, and bounds the stroke's top when the minimum lift is active.
        ground = reference["pose"][first, 1]-dig.START_ABOVE_M
        assert dig.plate_intrusion(path, config, ground).max() <= dig.PLATE_INTRUSION_LIMIT_M
        assert 0 <= branch["cut_fraction"] < 1
        if branch["shape"] == "lift":
            assert 0 <= branch["closing_fraction"] <= 1
            assert branch["lift_pitch_rad"] >= poses[0, 2]-1e-12
    assert any(b["shape"] == "arc" for b in plan["branches"])
    print("BRANCHES", len(plan["branches"]), "REJECTED", len(plan["rejected"]),
          "BUILD_SECONDS", plan["build_seconds"], "MAX_CANDIDATE_GAP_M", np.diff(distance[np.asarray(candidates)-first]).max())


@pytest.mark.parametrize("reason, retry", [
    ("Reference joint speed violation", True), ("Reference tool acceleration violation", True),
    ("Reference cylinder speed violation", True), ("Reference pitch rate violation", True),
    ("Unreachable pose", False),
])
def test_duration_retry_only_for_rate_limits_rebuilds_every_exit(monkeypatch, reason, retry):
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json")
    # This coarse first stroke builds at 3 s for every lift option, so the
    # injected failure is the only possible reason to retry at 4 s.
    action = dict(yaw_rad=0., end_radius_m=.7299999999999999, run_m=.26,
                  bottom_z_m=.14908067156576366)
    reference = motion.build(dig.cycle_without_dump(config, action, .23322591400245035), config)
    build = motion.build
    durations = []
    rejected_pose = reference["pose"][reference["deadline_steps"][0]]
    def reject_one(phases, config, **kwargs):
        duration = phases[0]["duration_s"]
        durations.append(duration)
        pose = phases[0]["points"][0]
        if np.array_equal(pose, rejected_pose) and (duration == 3. or not retry):
            raise AssertionError(reason)
        return build(phases, config, **kwargs)
    monkeypatch.setattr(motion, "build", reject_one)
    plan = dig.early_curl_branches(reference, config)
    count = durations.count(3.)
    assert count > 2
    assert all(d == 3. for d in durations[:count])
    assert (set(durations[count:]) == {4.}) if retry else len(durations) == count
    assert bool(plan["branches"])
    assert len(plan["rejected"]) == (0 if retry else 1)
    assert {len(b["reference"]["times"]) for b in plan["branches"]} == {3201 if retry else 2401}


@pytest.mark.parametrize("lose_closing", [False, True])
def test_rate_retry_requires_lost_closing_after_selecting_other_lifts(monkeypatch, lose_closing):
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json")
    action = dict(yaw_rad=0., end_radius_m=.73, run_m=.26, bottom_z_m=.14908067156576366)
    reference = motion.build(dig.cycle_without_dump(config, action, .23322591400245035), config)
    baseline = dig.early_curl_branches(reference, config)
    assert baseline["curl_duration_s"] == 3.
    branch = (next(b for b in baseline["branches"] if b["shape"] == "lift" and b["closing_fraction"] > 0)
              if lose_closing else baseline["branches"][0])
    exit_pose = reference["pose"][branch["exit_step"]]
    build, failures = motion.build, []
    def reject_one_option(phases, config, **kwargs):
        phase = phases[0]
        points = phase["points"]
        lift = np.all(points[:4, 0] == points[0, 0])
        selected = (points[1, 2] >= branch["lift_pitch_rad"]-1e-12 if lose_closing
                    else points[1, 1] == reference["pose"][reference["deadline_steps"][0], 1])
        if phase["duration_s"] == 3. and lift and selected and np.array_equal(points[0], exit_pose):
            failures.append(phase)
            raise AssertionError("Reference pitch rate violation")
        return build(phases, config, **kwargs)
    monkeypatch.setattr(motion, "build", reject_one_option)
    plan = dig.early_curl_branches(reference, config)
    assert failures and not plan["rejected"]
    assert plan["curl_duration_s"] == (4. if lose_closing else 3.)
    assert {b["reference"]["times"][-1] for b in plan["branches"]} == {plan["curl_duration_s"]}
    chosen = next(b for b in plan["branches"] if b["exit_step"] == branch["exit_step"])
    assert chosen["closing_fraction"] == branch["closing_fraction"]


def test_arc_lip_allowance_never_permits_crossing_inner_end():
    poses = np.array([[.7, .1, 0., 0.], [.691, .11, 0., 0.], [.6, .3, 0., 0.]])
    assert dig.escape_lip_clear(poses, .2, .65, dig.EARLY_CURL_ARC_INWARD_LIMIT_M)
    assert not dig.escape_lip_clear(poses, .2, .65, 0.)
    poses[1, 0] = .689
    assert not dig.escape_lip_clear(poses, .2, .65, dig.EARLY_CURL_ARC_INWARD_LIMIT_M)
    poses[1, 0] = .691
    assert not dig.escape_lip_clear(poses, .2, .695, dig.EARLY_CURL_ARC_INWARD_LIMIT_M)


def test_export_keeps_nominal_samples_before_backward_jump():
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json")
    # Deep cycle 31 needs the longer retry; verify that it reaches the metrics.
    action = dict(yaw_rad=0., end_radius_m=.8, run_m=.26, bottom_z_m=.04621502880341148)
    reference = motion.build(dig.cycle_without_dump(config, action, .2543451270142837,
        entry_rad=np.radians(45.)), config)
    plan = dig.early_curl_branches(reference, config)
    branch = plan["branches"][5]
    branch["offset"] = len(reference["times"])
    exit_step, offset = branch["exit_step"], branch["offset"]
    progress = np.array([exit_step-1., exit_step+1., exit_step+2., offset, offset+1.])[:, None]
    pose = np.column_stack([np.interp(progress[:, 0], np.arange(len(reference["times"])), reference["pose"][:, j])
                            for j in range(4)])[:, None]
    history = np.zeros((4, 1, WIDTH), dtype=np.float32)
    history[:, 0, 22] = [-900., -1201., -1250., -1500.]
    record = {"reference_progress": progress.copy(), "reference_pose": pose.copy(),
              "times": np.arange(4)*.00125, "history": history}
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
    assert record["early_curl"][0]["early_curl_duration_s"] == plan["curl_duration_s"] == 4.
    assert record["early_curl"][0]["early_curl_shape"] == branch["shape"]
    assert record["early_curl"][0]["early_curl_peak_stick_before_trip_nm"] == 1250.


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
        # The lowered trip threshold is calibrated to this coarse 40 mm fixture.
        "simulation": {"device": "cpu", "grid_spacing_m": .04, "particle_spacing_m": .04, "mpm_iterations": 10},
        "episode": {"maximum_cycles": 2 if request.param == 260. else 1}, "visualization": {"record_particles": False},
        "motion": {"early_curl_stick_torque_nm": request.param}})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(episode.Episode, "make_soil_buffers", namespace["make_soil_buffers"])
        result = cylinder_episode.run_episode(config, output)
    return output, result, request.param == 260.


def test_real_coarse_cycle_is_feasible_valid_and_exports_branch_and_soil_ledger(coarse_episode):
    from matplotlib.image import imread
    output, result, tripped = coarse_episode
    assert result["cycles_run"] == (2 if tripped else 1)
    assert result["feasible"] and result["valid_physics"]
    row = result["cycles"][0]
    assert row["early_curl"] is tripped
    assert json.loads((output/"cycles/001.json").read_text()) == row
    movement = row["motion"]["dig"]
    for field in ("early_curl", "early_curl_trip_time_s", "early_curl_filtered_stick_torque_nm",
                  "early_curl_exit_step", "early_curl_exit_pose", "early_curl_cut_fraction",
                  "early_curl_duration_s", "early_curl_peak_stick_before_trip_nm", "early_curl_shape"):
        assert row[field] == movement[field]
    assert all(a["arrived"] for a in movement["arrival"])
    assert movement["maximum_tracking_error_m"] < .05
    assert movement["phase_durations"][2]["nominal_duration_s"] == 3.
    assert row["early_curl_duration_s"] == 3.
    if tripped:
        assert row["early_curl_shape"] == "arc"
        assert row["removed_mass_kg"] > 0
        assert row["stop_reason"] is None
        next_row = result["cycles"][1]
        assert next_row["load_limit_l_m"] == row["next_load_limit_l_m"]
        assert next_row["load_l_m"] <= row["next_load_limit_l_m"] < row["load_l_m"]
        assert 2.5 < row["early_curl_trip_time_s"] < 4.
        assert row["early_curl_filtered_stick_torque_nm"] >= 260.
        assert 0 < row["early_curl_cut_fraction"] < .5
        assert row["early_curl_jump_m"] <= .010
        assert row["early_curl_exit_step"]*.00125 <= row["early_curl_trip_clock_s"]
        assert movement["arrival"][1]["time_s"] == row["early_curl_trip_time_s"]
        assert row["next_load_limit_l_m"] == pytest.approx(cylinder_episode.update_load_limit(
            .7, row["load_l_m"], 1500.))
    else:
        assert row["early_curl_shape"] is None
        assert row["removed_mass_kg"] > 0
        assert row["early_curl_trip_time_s"] is None
        assert row["early_curl_peak_stick_before_trip_nm"] is None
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
            peak_before = np.abs(episode.joint_field(saved["history"][:trip, 0], "delivered_torque")[:, 2]).max()
            assert row["early_curl_peak_stick_before_trip_nm"] == float(peak_before)
            assert peak_before < row["peak_stick_torque_nm"]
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


def test_empty_tripped_cycle_continues_and_real_chooser_shrinks_next_stroke(tmp_path, monkeypatch):
    from newton_demo.earth_hole import removal, simulate
    from newton_demo.earth_hole.synthetic import bed_particles
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json", {
        "simulation": {"device": "cpu"}, "episode": {"maximum_cycles": 2}})
    points, masses = bed_particles(config, .02)
    particles = points[None]
    stub = SimpleNamespace(worlds=1, particles_per_world=len(points), graph=None, device="cpu", statics=[],
        settle=lambda seconds: {"positions": particles, "velocities": np.zeros_like(particles), "mass": masses[0]},
        mpm=SimpleNamespace(check_sparse_grid_rebuild_status=lambda: None))
    monkeypatch.setattr(episode, "Episode", lambda *args: stub)
    monkeypatch.setattr(removal, "settled_surfaces", lambda *args: [.26])
    def empty_trip(simulator, references, removed):
        reference = references[0]
        history = np.zeros((1, 1, WIDTH))
        history[0, 0, :4] = reference["q"][-1]
        record = {"history": history, "final_q": reference["q"][-1:], "particles": particles}
        records = {key: record for key in ("dig", "rest_before", "rest_after")}
        records["hold_references"] = references
        movement = {"early_curl": True, "peak_delivered_torque_nm": [0., 0., 700., 0.]}
        metrics = [{"dig": movement, "rests": [movement, movement], "feasible": True,
                    "estimated_pump_energy_j": 1.}]
        return records, metrics, [{"settled": True, "valid_physics": True}], [0.]
    monkeypatch.setattr(removal, "dig_step", empty_trip)
    monkeypatch.setattr(simulate, "save_cycle", lambda *args, **kwargs: None)
    # Real chooser, stop decision, load update, terrain measurements and ledger.
    result = cylinder_episode.run_episode(config, tmp_path)
    assert result["cycles_run"] == 2 and result["stop_reason"] == "cycle_budget"
    first, second = result["cycles"]
    assert first["removed_mass_kg"] == second["removed_mass_kg"] == 0.
    assert first["early_curl"] and first["stop_reason"] is None
    assert second["load_limit_l_m"] == first["next_load_limit_l_m"]
    assert second["load_l_m"] <= first["next_load_limit_l_m"] < first["load_l_m"]
    assert second["action"] != first["action"]
    assert cylinder_episode.stop_reason({"passed": False}, True, 1, 2, removed_kg=0.) == "no_soil_removed"


def test_empty_yaw_zero_plan_view_renders(tmp_path):
    from matplotlib.image import imread
    from newton_demo.earth_hole.simulate import plot_cycle
    config = load_config("configs/earth_hole_v2/heuristic_shallow.json")
    park = config["motion"]["park_pose"]
    reference = motion.build([{"name": "hold", "duration_s": .01, "points": [park, park]}], config)
    history = np.zeros((len(reference["times"])-1, 1, WIDTH))
    history[:, 0, :4] = reference["q"][:-1]
    lip = world_point(reference["pose"], config)[:, None]
    lip[:, 0, 1] += np.linspace(0., 1e-24, len(lip))
    record = {"times": reference["times"][:-1], "history": history, "lip_path": lip,
              "final_q": reference["q"][-1:]}
    metrics = {"estimated_pump_energy_j": 0., "estimated_pump_energy_by_actuator_j": [0.]*4}
    path = tmp_path/"empty_yaw_zero.png"
    plot_cycle(record, reference, metrics, config, path, "Empty bucket at yaw zero")
    assert imread(path).shape[0] > 0
