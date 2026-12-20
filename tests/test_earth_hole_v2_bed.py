"""Fixed deeper bed, shared removal cycle, and floor/benchmark diagnostics."""

import json
import subprocess
import sys
import numpy as np
import pytest

from newton_demo.common import ROOT
from newton_demo.earth_hole.config import load_config

CONFIG = ROOT/"configs/earth_hole_v2/scene.json"


def cpu_bed_run(output):
    """Called in an optimized child: Newton's MPM CPU path needs -O. Assertions run in the parent."""
    from newton_demo.earth_hole import dig, motion
    from newton_demo.earth_hole.episode import Episode
    from newton_demo.earth_hole.removal import dig_step, settled_surfaces
    from newton_demo.earth_hole.scene import site_walls
    # Keep the original one-particle-per-cell coarse fixture at 40 mm.
    override = {"simulation": {"device": "cpu", "world_count": 1, "grid_spacing_m": .04,
                               "particle_spacing_m": .04, "mpm_iterations": 10},
                "visualization": {"record_particles": False}}
    old = load_config(ROOT/"configs/earth_hole/pilot.json", override)
    old_episode = Episode(old, old["motion"]["park_pose"], 1.)
    old_episode.settle(old["simulation"]["settle_s"])
    old_surface = settled_surfaces(old_episode).copy()
    del old_episode
    config = load_config(CONFIG, override)
    episode = Episode(config, config["motion"]["park_pose"], 9.)
    initial = episode.settle(config["simulation"]["settle_s"])
    initial_points = initial["positions"].copy()
    surface = settled_surfaces(episode).copy()
    reference = motion.build(dig.cycle_without_dump(config,
        {"yaw_rad": 0., "end_radius_m": .81, "run_m": .23, "bottom_z_m": float(surface[0])-.06}, float(surface[0])), config)
    removed = np.zeros((1, episode.particles_per_world), dtype=bool)
    records, metrics, checks, removed_kg = dig_step(episode, [reference], removed)
    final = episode.particles()["positions"].copy()
    repeated_kg = episode.remove_particles(removed)
    after_repeat = episode.particles()["positions"].copy()
    np.savez_compressed(output, initial=initial_points, before=records["rest_before"]["particles"], final=final,
        after_repeat=after_repeat, removed=removed, active=episode.active_particles(), removed_kg=removed_kg,
        repeated_kg=repeated_kg, particle_mass=initial["mass"], surface=surface, old_surface=old_surface,
        statics=np.array(site_walls(config)),
        dig_duration=metrics[0]["dig"]["duration_s"], duration=metrics[0]["duration_s"],
        hold_durations=[m["duration_s"] for m in metrics[0]["rests"]],
        checks_json=json.dumps(checks), dig_final=records["dig"]["final_q"],
        reference_final=reference["q"][-1], dig_particles=records["dig"]["particles"])

    from newton_demo.earth_hole.bed import pit_bounds, pit_selection
    bounds = pit_bounds(config, float(surface[0]))
    pit = pit_selection(final, bounds) & episode.active_particles()
    mass_before = initial["mass"]*episode.active_particles().sum()
    pit_kg = episode.remove_particles(pit)
    active_after = episode.active_particles()
    np.savez_compressed(str(output)+".pit.npz", points=final, bounds=bounds, selected=pit,
        active_before=~removed, active_after=active_after, removed_kg=pit_kg,
        before_kg=mass_before, remaining_kg=initial["mass"]*active_after.sum(), particle_mass=initial["mass"])


@pytest.fixture(scope="module")
def cpu_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("bed")/"cpu.npz"
    code = f"import runpy; runpy.run_path({__file__!r})['cpu_bed_run']({str(output)!r})"
    run = subprocess.run([sys.executable, "-O", "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout+run.stderr
    with np.load(output) as archive, np.load(str(output)+".pit.npz") as pit:
        return {**dict(archive), "pit": dict(pit)}


def test_new_scene_builds_at_original_surface_with_lowered_floor(cpu_run):
    from newton_demo.earth_hole.metrics import make_grid
    from newton_demo.earth_hole.scene import soil_points
    config = load_config(CONFIG)
    points, mass, spacing = soil_points(config)
    assert len(points) == 160*160*50 == 1280000
    assert len(points)*mass == pytest.approx(2048.)
    np.testing.assert_allclose(spacing, [.01, .01, .01])
    floor = cpu_run["statics"][-1]
    assert floor[0, 2]+floor[1, 2] == pytest.approx(-.24)
    # Compare settled beds at the same coarse resolution. Their height estimator
    # is not a full-resolution surface measurement; the configured top stays exact.
    np.testing.assert_allclose(cpu_run["surface"], cpu_run["old_surface"], atol=.02)
    assert config["site"]["floor_z_m"]+config["site"]["bed_height_m"] == pytest.approx(.26)
    grid = make_grid(config)
    assert grid["shape"] == (80, 80, 52)
    assert grid["lo"][2] == -.24
    assert grid["lo"][2]+grid["shape"][2]*grid["spacing"] == pytest.approx(.8)


def test_dig_step_removes_only_high_soil_and_conserves_mass(cpu_run):
    data = cpu_run
    expected = data["before"][..., 2] > data["surface"][:, None]+.15
    assert expected.any(), "The test stroke must lift soil to test removal"
    np.testing.assert_array_equal(data["removed"], expected)
    np.testing.assert_array_equal(data["active"], ~expected)
    np.testing.assert_allclose(data["final"][expected], data["before"][expected]+[0., 0., 10.], atol=1e-6)
    initial_kg = data["particle_mass"]*expected.shape[1]
    remaining_kg = data["particle_mass"]*data["active"].sum(axis=1)
    np.testing.assert_allclose(remaining_kg+data["removed_kg"], initial_kg)
    np.testing.assert_array_equal(data["repeated_kg"], [0.])
    np.testing.assert_array_equal(data["after_repeat"], data["final"])
    assert float(data["dig_duration"]) == pytest.approx(8.5)
    assert float(data["duration"]) == pytest.approx(10.5)
    np.testing.assert_array_equal(data["hold_durations"], [1., 1.])
    assert not np.array_equal(data["dig_particles"], data["final"]), "The dig record must survive the subsequent holds"


def test_soil_checks_excludes_removed_mass_from_gravity():
    from newton_demo.earth_hole.simulate import soil_checks
    config = load_config(CONFIG)
    dt = config["simulation"]["coupling_dt_s"]
    # Two worlds, ten 1 kg particles each, six removed in total. Stationary active
    # soil: its weight is balanced by 1 Ns on the machine and the rest on the tray.
    impulse = np.zeros((3, 6))
    impulse[:, 2] = -1.
    impulse[:, 5] = -14.*9.81*dt+1.
    record = {"particle_mass": 1., "particles": np.zeros((2, 10, 3)), "particle_velocities": np.zeros((2, 10, 3)),
              "floor_event": np.zeros((2, 10)), "passage_series": np.zeros((3, 2, 5)),
              "passage_depth": np.zeros((3, 2)), "soil_momentum": np.zeros((3, 3)),
              "collider_impulse": impulse, "history": np.zeros((2, 2, 1))}
    for world in (0, 1):
        checks = soil_checks(record, config, world, removed_mass_kg=6.)
        assert checks["valid_physics"] and checks["momentum_residual_fraction"] < 1e-12
        assert "unaccounted_soil_momentum" in soil_checks(record, config, world)["invalid_reasons"]


def test_lowered_floor_monitor_counts_only_particles_below_site_floor():
    import warp as wp
    from newton_demo.common import initialize
    from newton_demo.earth_hole.contact import monitor_floor
    config = load_config(CONFIG)
    device = initialize("cpu")
    with wp.ScopedDevice(device):
        boundary = config["site"]["floor_z_m"]-.5*config["simulation"]["grid_spacing_m"]
        points = wp.array([[0., 0., -.01], [0., 0., boundary+.001], [0., 0., boundary-.001]], dtype=wp.vec3)
        event = wp.zeros(3, dtype=int)
        wp.launch(monitor_floor, dim=3, inputs=[wp.zeros(1, dtype=int), points,
            wp.array([wp.transform_identity()], dtype=wp.transform), 1, 0, 3,
            .5*config["simulation"]["grid_spacing_m"]-config["site"]["floor_z_m"], event,
            wp.zeros((3, 2), dtype=wp.vec3)])
        np.testing.assert_array_equal(event.numpy(), [0, 0, 1])


def test_rigid_ground_plane_is_lowered_with_the_soil_floor():
    import newton
    from newton_demo.common import initialize
    from newton_demo.earth_hole.machine import inverse
    from newton_demo.earth_hole.scene import make_machine
    device = initialize("cpu")
    for path, floor in ((CONFIG, -.24), (ROOT/"configs/earth_hole/pilot.json", 0.)):
        config = load_config(path, {"simulation": {"world_count": 1}})
        model = make_machine(config, inverse(config["motion"]["park_pose"], config)[0], device)
        planes = model.shape_type.numpy() == int(newton.GeoType.PLANE)
        assert planes.sum() == 1
        np.testing.assert_allclose(model.shape_transform.numpy()[planes, 2], floor)


def test_cylinder_metric_and_replay_use_new_bounds_and_floor(cpu_run):
    from newton_demo.earth_hole.metrics import cylinder_fill
    from newton_demo.earth_hole.recording import target_overlays
    from newton_demo.earth_hole.target import make_target
    config = load_config(CONFIG)
    initial = cpu_run["initial"][0]
    mass = float(cpu_run["particle_mass"])
    result, fields = cylinder_fill(initial, initial, np.full(len(initial), mass), config)
    assert result["target"]["bottom_z_m"] < .02
    assert result["target"]["bottom_z_m"] >= -.24
    assert fields["initial_surface"].shape == (80, 80)
    overlays = target_overlays(config, initial, mass)
    assert [item[0] for item in overlays] == ["/target_bottom", "/target_top"]
    np.testing.assert_allclose(overlays[0][1][:, 2], result["target"]["bottom_z_m"]+.004)
    # The legacy target is already floor-relative. Its old spoil zone needs its old bounds.
    legacy = load_config(ROOT/"configs/earth_hole/target.json", {"site": {"floor_z_m": -.24, "bed_height_m": .5},
                                                               "target": {"depth_m": .25}})
    assert make_target(legacy, .26)["bottom_z_m"] == pytest.approx(.01)


def test_deepest_floor_reference_reaches_requested_depth_with_valid_kinematics():
    from newton_demo.earth_hole.bed import floor_reference
    from newton_demo.earth_hole.machine import bucket_world_corners
    config = load_config(CONFIG)
    reference = floor_reference(config, .255, .055)
    from newton_demo.earth_hole import dig
    assert dig.plate_intrusion(reference["pose"], config, .055).max() <= dig.PLATE_INTRUSION_LIMIT_M
    assert reference["pose"][reference["deadline_steps"][1], 1] == pytest.approx(.255-.25-.04)
    assert bucket_world_corners(reference["pose"], config)[..., 2].min() > -.24+.12
    assert reference["times"][-1] == pytest.approx(8.5)


def test_benchmark_selects_smallest_count_near_best_and_never_selects_partial_cpu(tmp_path):
    from newton_demo.earth_hole.benchmark import report
    rows = [{"worlds": worlds, "world_seconds_per_wall_second": .2, "stepping_seconds": 10., "setup_seconds": 2.,
             "gpu_mempool_high_bytes": worlds*10**9, "seconds_per_cycle_per_world": cost,
             "timed_span": "dig_step", "captured_graph_used": True, "feasible": [True]*worlds,
             "valid_physics": [True]*worlds} for worlds, cost in ((1, 60.), (2, 51.), (3, 50.))]
    assert report(tmp_path, rows, complete=False)["chosen_world_count"] is None
    assert report(tmp_path, rows)["chosen_world_count"] == 2
    rows[-1]["feasible"][-1] = False
    assert report(tmp_path, rows)["chosen_world_count"] is None
    rows[-1]["feasible"][-1] = True
    rows[0]["valid_physics"][0] = False
    assert report(tmp_path, rows)["chosen_world_count"] is None
    rows[0]["valid_physics"][0] = True
    for row in rows:
        row["captured_graph_used"] = False
        row["gpu_mempool_high_bytes"] = None
    assert report(tmp_path, rows)["chosen_world_count"] is None


@pytest.mark.parametrize("failure", [None, "CUDA error: out of memory",
    "Warp error: Failed to allocate 80000000 bytes on device 'cuda:0'", "Sparse grid overflow"])
def test_world_count_benchmark_preserves_completed_counts_and_stops_on_failure(tmp_path, monkeypatch, failure):
    import ast
    from pathlib import Path
    from newton_demo.earth_hole import bed
    calls = []

    def measure(command, *, cwd, stdout, stderr):
        # Exercise the real reporting path with isolated measurements replaced by small rows.
        call = ast.parse(command[-1]).body[-1].value
        worlds, graph, path, config_path, overrides = [ast.literal_eval(arg) for arg in call.args]
        assert graph and config_path == str(CONFIG) and overrides is None
        saved = json.loads((tmp_path/"benchmark.json").read_text())
        assert len(saved["rows"]) == len(calls)
        calls.append(worlds)
        if worlds == 3 and failure:
            stdout.write(failure)
            return 1
        row = {"worlds": worlds, "world_seconds_per_wall_second": .2,
               "stepping_seconds": 10., "setup_seconds": 2., "gpu_mempool_high_bytes": worlds*10**9,
               "seconds_per_cycle_per_world": 60./worlds, "timed_span": "dig_step",
               "captured_graph_used": True, "feasible": [True]*worlds, "valid_physics": [True]*worlds}
        Path(path).write_text(json.dumps(row))
        return 0

    monkeypatch.setattr(bed.subprocess, "call", measure)
    if failure == "Sparse grid overflow":
        with pytest.raises(RuntimeError, match="Benchmark failed at 3 worlds"):
            bed.world_count_benchmark(tmp_path)
    else:
        bed.world_count_benchmark(tmp_path)
    result = json.loads((tmp_path/"benchmark.json").read_text())
    assert calls == ([1]*3+[2]*3+[3] if failure else [w for w in (1, 2, 3, 4, 6, 8) for _ in range(3)])
    assert result["complete"] is (failure is None)
    assert [row["worlds"] for row in result["table"]] == ([1, 2] if failure else [1, 2, 3, 4, 6, 8])
    assert all(row["repeats"] == 3 for row in result["table"])
    assert result["table"][1]["seconds_per_cycle_per_world_median"] == 30.
    assert result["table"][1]["gpu_mempool_high_gb"] == 2.
    assert result["chosen_world_count"] == (None if failure else 8)
    if failure:
        reason = "measurement_failed" if failure == "Sparse grid overflow" else "out_of_memory"
        assert result["stop_reason"] == reason
        assert result["failures"] == [{"worlds": 3, "repeat": 0, "exit_code": 1,
                                       "reason": reason, "log": "w003_graph_r0.log"}]


def test_floor_pit_selection_is_floor_independent_and_conserves_mass(cpu_run):
    from newton_demo.earth_hole.bed import pit_bounds, pit_selection
    config = load_config(CONFIG)
    data = cpu_run["pit"]
    bounds = pit_bounds(config, float(cpu_run["surface"][0]))
    np.testing.assert_allclose(bounds, data["bounds"])
    np.testing.assert_allclose(bounds[:, :2], [[-.39, -.45], [1.10, .45]])
    np.testing.assert_allclose(bounds[:, 2], cpu_run["surface"][0]+np.array([-.20, .10]))
    expected = np.all((data["points"] >= bounds[0]) & (data["points"] <= bounds[1]), axis=-1) & data["active_before"]
    assert expected.any()
    np.testing.assert_array_equal(data["selected"], expected)
    config["site"]["floor_z_m"] -= .12
    config["site"]["bed_height_m"] += .12
    np.testing.assert_array_equal(pit_bounds(config, float(cpu_run["surface"][0])), bounds)
    np.testing.assert_array_equal(pit_selection(data["points"], bounds) & data["active_before"], expected)
    np.testing.assert_array_equal(data["active_after"], data["active_before"] & ~expected)
    assert data["removed_kg"].sum() == pytest.approx(expected.sum()*data["particle_mass"])
    assert data["remaining_kg"]+data["removed_kg"].sum() == pytest.approx(data["before_kg"])


def test_floor_comparison_rejects_different_ground_and_failed_strokes(tmp_path):
    from newton_demo.earth_hole.bed import check_floor, GROUND_TOLERANCE_M
    rows = [{"passed": True, "captured_graph_used": True, "ground_profile_m": [[.8, .05], [1.2, .05]],
             "metrics": {"estimated_pump_energy_j": energy, "peak_delivered_torque_nm": [1., 2., 3., 4.]}}
            for energy in (100., 101.)]

    def result():
        for name, row in zip(("base", "lowered"), rows):
            (tmp_path/f"floor_{name}.json").write_text(json.dumps(row))
        return check_floor(tmp_path)

    assert result()["valid_comparison"]
    rows[1]["ground_profile_m"][1][1] += GROUND_TOLERANCE_M+.001
    comparison = result()
    assert not comparison["valid_comparison"]
    assert comparison["ground_difference_max_m"] == pytest.approx(.006)
    rows[1]["ground_profile_m"][1][1] = .05
    rows[1]["passed"] = False
    assert not result()["valid_comparison"]
