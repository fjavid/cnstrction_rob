"""Removed-soil checkpoints, candidate isolation and cylinder CEM accounting."""

import json
import inspect
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from newton_demo.earth_hole import branching, cylinder_planning, motion, planning
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.continuation import validate_removed
from newton_demo.earth_hole.metrics import cylinder_score


def coarse_config():
    return load_config("configs/earth_hole_v2/cem_shallow.json", {
        "simulation": {"device": "cpu", "world_count": 2, "cuda_graph": False,
                       "particle_spacing_m": .08, "grid_spacing_m": .16,
                       "cells_per_world": 4096, "settle_s": .02, "mpm_iterations": 10},
        "metric": {"grid_spacing_m": .04},
        "search": {"cylinder_fill_penalty_weight": 8., "generations": 1, "elite_count": 1},
        "episode": {"maximum_cycles": 2, "final_settle_s": .05}})


@pytest.fixture
def cpu_mpm(monkeypatch):
    # Same test-only device-gate bypass as test_earth_hole_v2_early_curl.
    # Keep every numerical and flag-consistency assertion enabled.
    from newton_demo.earth_hole import episode
    source = textwrap.dedent(inspect.getsource(episode.Episode.make_soil_buffers))
    needle = 'assert self.device.is_cuda, "Coupled MPM uses CUDA"'
    assert needle in source
    namespace = dict(vars(episode))
    exec(compile(source.replace(needle, "pass"), episode.__file__, "exec"), namespace)
    monkeypatch.setattr(episode.Episode, "make_soil_buffers", namespace["make_soil_buffers"])


def test_removed_soil_restore_and_branch_are_bit_identical_on_cpu(tmp_path, cpu_mpm):
    result = validate_removed(coarse_config(), tmp_path/"continuation")
    assert result["passed"], result
    assert len(result["flag_arrays"]) == 3
    assert all(result["removed_particles_per_world"])
    assert json.loads((tmp_path/"continuation"/"continuation_removed.json").read_text())["passed"]


def test_cem_freeze_and_explicit_weight(tmp_path):
    config = load_config("configs/earth_hole_v2/cem_shallow.json")
    freeze = json.loads(open("configs/earth_hole_v2/freeze.json").read())
    assert config["search"]["cylinder_fill_penalty_weight"] == 100.
    config["search"]["cylinder_fill_penalty_weight"] = None
    assert config["simulation"]["world_count"] == freeze["study_world_count"] == 8
    assert config["episode"]["maximum_cycles"] == freeze["maximum_cycles_0.3x0.10_m"] == 20
    assert config["target"]["footprint"]["center_xy_m"] == freeze["default_center_xy_m"]
    assert config["simulation"]["execution"] == "flow_elastic_time"
    with pytest.raises(ValueError, match="user-approved pilot"):
        planning.Planner(config, tmp_path)
    with pytest.raises(ValueError, match="user-approved pilot"):
        cylinder_planning.run_episode(config, tmp_path)
    assert not (tmp_path/"episode.json").exists()
    config["search"]["cylinder_fill_penalty_weight"] = 8.
    assert cylinder_score(5000., .25, config) == 3.
    target = {"footprint": config["target"]["footprint"], "bottom_z_m": .16, "surface_z_m": .26}
    bounds = planning.unit_bounds(config, target)
    np.testing.assert_allclose(bounds[3], [.12, .25])
    assert bounds[0, 0] == pytest.approx(-np.arcsin(.15/.9))


def test_reexecute_keeps_worlds_and_particle_fps(tmp_path, monkeypatch):
    from newton_demo.earth_hole import episode, simulate
    config = load_config("configs/earth_hole_v2/cem_shallow.json")
    assert config["search"]["horizon_cycles"] == 2
    assert config["visualization"]["particle_fps"] == 15
    run, output = tmp_path/"source", tmp_path/"recorded"
    run.mkdir()
    output.mkdir()
    saved_config = json.dumps(config)
    (run/"config.json").write_text(saved_config)
    expected = {"cylinder_fill_fraction": .25, "removed_mass_kg": 2., "estimated_pump_energy_j": 100.}
    decisions = [{"executed_action": {"yaw_rad": yaw}, "executed": expected} for yaw in (0., .1)]
    (run/"summary.json").write_text(json.dumps({"decisions": [*decisions, {"executed": None}]}))

    # Exercise the real allocation sizes without allocating the study's GPU arrays.
    particles = 160*160*50
    soil = SimpleNamespace(particle_count=8*particles, particle_q=None)
    monkeypatch.setattr(episode, "make_soil", lambda *args: (soil, None, None, particles, None, None))
    monkeypatch.setattr(episode.wp, "zeros", lambda shape, **kw: SimpleNamespace(shape=shape, dtype=kw["dtype"]))
    monkeypatch.setattr(episode.wp, "zeros_like", lambda *args: None)
    monkeypatch.setattr(episode.wp, "clone", lambda *args: None)
    monkeypatch.setattr(episode.wp, "array", lambda *args, **kw: None)

    def buffers(cfg):
        value = SimpleNamespace(config=cfg, device=SimpleNamespace(is_cuda=True), worlds=8,
            model=SimpleNamespace(body_count=32), rigid=None, state0=SimpleNamespace(body_qd=None), statics=[],
            maximum_couplings=round(cfg["motion"]["maximum_cycle_s"]/cfg["simulation"]["coupling_dt_s"]))
        episode.Episode.make_soil_buffers(value)
        return value

    calls, recordings = [], []
    pool_high_bytes = 123_456_789

    class Stub:
        def __init__(self, cfg, folder):
            assert folder == output
            assert cfg == {**config, "visualization": {**config["visualization"], "record_particles": True}}
            self.episode = buffers(cfg)
            assert self.episode.snapshot_stride == 13
            assert self.episode.snapshots.shape == (370, particles)
            assert self.episode.snapshots.dtype is episode.wp.vec3
            assert np.prod(self.episode.snapshots.shape)*12 == 5_683_200_000
            self.bed, self.ledger = np.zeros((1, 3)), {"world_cycles": 0}

        def commit(self, action):
            calls.append(action)
            self.ledger["world_cycles"] += 8
            self.last = {"references": [None], "movements": [{"dig": None, "rests": [None, None]}],
                         "records": {"hold_references": [None], "dig": None, "rest_before": None, "rest_after": None}}
            return expected

    monkeypatch.setattr(planning, "Planner", Stub)
    monkeypatch.setattr(planning, "pool_high", lambda planner: pool_high_bytes)
    monkeypatch.setattr(simulate, "save_cycle", lambda folder, name, *args, **kw: recordings.append((folder, name)))
    result = cylinder_planning.reexecute(run, output)
    assert result["identical"] and result["ledger"]["world_cycles"] == 16
    assert result["pool_high_bytes"] == pool_high_bytes
    assert calls == [decision["executed_action"] for decision in decisions]
    assert recordings == [(output, f"cycle_{cycle:03d}_{step}_{key}") for cycle in (1, 2)
                          for step, key in enumerate(("dig", "rest_before", "rest_after"))]
    saved_result = json.loads((output/"reexecution.json").read_text())
    assert saved_result["identical"] and saved_result["pool_high_bytes"] == pool_high_bytes
    assert (run/"config.json").read_text() == saved_config
    assert {path.name for path in run.iterdir()} == {"config.json", "summary.json"}


def test_commit_releases_old_snapshot_before_saving(monkeypatch):
    planner = planning.Planner.__new__(planning.Planner)
    planner.saved = object()
    planner.episode = object()
    planner.ledger = {"save_seconds": 2.}
    planner.last = {"fields": [object()], "holes": [object()]}
    planner.masks = {0: object()}
    action, row, snapshot = {"yaw_rad": .1}, {"removed_mass_kg": 2.}, object()

    def run(plans, horizon, source):
        assert planner.saved is not None
        assert plans == [[action]] and horizon == 1 and source == "execute"
        return [row]

    def save(episode):
        assert planner.saved is None
        assert episode is planner.episode
        return snapshot, .5

    monkeypatch.setattr(planner, "run", run)
    monkeypatch.setattr(branching, "save", save)
    assert planner.commit(action) is row
    assert planner.saved is snapshot
    assert planner.ledger["save_seconds"] == 2.5
    assert planner.fields is planner.last["fields"][0]
    assert planner.hole is planner.last["holes"][0]
    assert planner.carried is planner.masks[0]


def test_cylinder_stroke_uses_current_yaw_and_only_approach_cut_curl():
    from newton_demo.earth_hole.metrics import make_grid
    config = load_config("configs/earth_hole_v2/cem_shallow.json")
    grid = make_grid(config)
    fields = {"grid": grid, "final_surface": np.full(grid["shape"][:2], .254)}
    target = {"surface_z_m": .254, "bottom_z_m": .154}
    action = {"yaw_rad": 0., "end_radius_m": .81, "run_m": .23, "bottom_z_m": .2}
    reference, details = cylinder_planning.stroke(action, fields, target, config, .1)
    assert reference["phase_names"] == ["approach", "cut", "curl"]
    assert reference["pose"][0, 3] == .1 and reference["pose"][-1, 3] == 0.
    assert details["entry_angle_deg"] == 35.
    # A deep action is sampled, then screened on the terrain at its own cycle.
    deeper = dict(action, bottom_z_m=.12)
    planning.screen([deeper], config, .254)
    with pytest.raises(AssertionError, match="bite exceeds"):
        cylinder_planning.stroke(deeper, fields, target, config, .1)


def test_each_candidate_removes_its_own_soil_and_execution_restores_flags(tmp_path, monkeypatch, cpu_mpm):
    """Real CPU MPM and dig_step, with short park references and deliberately raised loads.

    This checks plumbing/identity, not digging feasibility at the coarse spacing.
    """
    from newton_demo.earth_hole.removal import dig_step
    config = coarse_config()
    planner = planning.Planner(config, tmp_path)
    park = config["motion"]["park_pose"]
    reference = motion.build([{"name": "hold", "duration_s": .05, "points": [park, park]}], config)
    planner.hold = reference
    monkeypatch.setattr(cylinder_planning, "stroke", lambda action, *args: (reference, action))
    removed_at_start = []

    def short_step(episode, references, removed):
        removed_at_start.append(removed.copy())
        points = episode.particles()["positions"].copy()
        # Different particle IDs and counts in each candidate, above the removal plane.
        for world in range(episode.worlds):
            available = np.flatnonzero(~removed[world])[:world+1]
            points[world, available, 2] = .65
        episode.soil_state.particle_q.assign(points.reshape(-1, 3))
        return dig_step(episode, references, removed, rest_s=.05)

    monkeypatch.setattr(cylinder_planning, "dig_step", short_step)
    action = planning.actions_of(np.full(4, .5), planning.unit_bounds(config, planner.target))[0]
    first = planner.run([[action], [action]], horizon=1)
    assert all(row["removed_mass_kg"] > 0 for row in first)
    assert first[1]["removed_mass_kg"] == pytest.approx(2*first[0]["removed_mass_kg"])
    flags_after = {key: array.numpy().copy() for key, array in branching.particle_flags(planner.episode).items()}
    committed = planner.commit(action)
    assert not removed_at_start[1].any()  # candidates did not remove execution-state soil
    for key in ("cylinder_fill_fraction", "estimated_pump_energy_j", "removed_mass_kg"):
        assert committed[key] == first[0][key]
    for key, array in branching.particle_flags(planner.episode).items():
        np.testing.assert_array_equal(array.numpy(), flags_after[key])
    planner.run([[action], [action]], horizon=1)
    # The second decision branches the committed source mask, replacing world 1's different mask.
    np.testing.assert_array_equal(removed_at_start[2][0], removed_at_start[2][1])
    assert removed_at_start[2][0].sum() == 1
    assert planner.ledger["world_cycles"] == 6
    assert planner.ledger["candidate_world_cycles"] == 4
    assert planner.ledger["execution_world_cycles"] == 2
    row = first[0]
    expected = cylinder_score(row["estimated_pump_energy_j"], row["cylinder_fill_fraction"], config)
    assert row["merit"] == expected+(0 if row["completed"] else planning.FAILED)
    planner.finish()  # hold-based final settling accepts the restored flags


@pytest.mark.parametrize("invalid_physics", [False, True])
def test_cylinder_cem_episode_shortens_horizon_and_reports_all_compute(tmp_path, monkeypatch, invalid_physics):
    config = coarse_config()
    config["simulation"]["world_count"] = 8
    config["episode"]["maximum_cycles"] = 3
    config["search"]["generations"] = 3
    target = {"footprint": config["target"]["footprint"], "surface_z_m": .26, "bottom_z_m": .16}
    seen = []

    class Stub:
        def __init__(self, cfg, output):
            self.config, self.worlds, self.target, self.output = cfg, 8, target, output
            self.ledger = {"world_cycles": 0, "candidate_world_cycles": 0, "execution_world_cycles": 0}
            self.hole = {"passed": False, "cylinder_fill_fraction": 1., "removed_mass_kg": 0.}
            self.bed = np.zeros((2, 3))
            self.output.mkdir(parents=True, exist_ok=True)

        def run(self, plans, source):
            horizon = self.config["search"]["horizon_cycles"]
            seen.append(horizon)
            self.ledger["world_cycles"] += self.worlds*horizon
            self.ledger["candidate_world_cycles"] += self.worlds*horizon
            return [{"actions": plan, "merit": float(i), "completed": True} for i, plan in enumerate(plans)]

        def commit(self, action):
            self.ledger["world_cycles"] += self.worlds
            self.ledger["execution_world_cycles"] += self.worlds
            self.hole = dict(self.hole, removed_mass_kg=self.hole["removed_mass_kg"]+1.)
            self.last = {"record": {"particles": np.zeros((1, 2, 3)), "particle_mass": 1.},
                         "removed": np.zeros((1, 2), bool)}
            (self.output/"planning_ledger.json").write_text(json.dumps(self.ledger))
            # Continue after infeasibility, but final task success must remain false.
            return {"hole": self.hole, "estimated_pump_energy_j": 100.,
                    "cycles": [{"feasible": False, "valid_physics": not invalid_physics, "settled": True}]}

        def finish(self):
            assert not invalid_physics, "An invalid simulation must not advance through another hold"
            self.final_rest = {"motion": {"estimated_pump_energy_j": 0.}, "feasible": True, "valid_physics": True}
            return dict(self.hole, passed=True), None, 0., {
                "positions": np.zeros((1, 2, 3)), "removed": np.zeros((1, 2), bool), "mass": 1.}

    monkeypatch.setattr(planning, "Planner", Stub)
    result = cylinder_planning.run_episode(config, tmp_path)
    horizons = [2] if invalid_physics else [2, 2, 1]
    assert seen == [h for h in horizons for _ in range(3)]
    assert result["executed_cycles"] == len(horizons) and result["complete"]
    assert result["stop_reason"] == ("invalid_physics" if invalid_physics else "cycle_budget")
    assert result["ledger"]["candidate_world_cycles"] == 3*8*sum(horizons)
    assert result["ledger"]["world_cycles"] == 3*8*sum(horizons)+len(horizons)*8
    assert not result["task_success"] and not result["feasible"]
    assert result["estimated_energy_per_kg_removed_j"] == 100.
