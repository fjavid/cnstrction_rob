"""Removed-soil checkpoints, candidate isolation and cylinder CEM accounting."""

import json
import inspect
import textwrap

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
