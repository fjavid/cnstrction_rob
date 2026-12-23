"""Cylinder dataset schema, persistent policies, collection and trajectory splits."""

import inspect
import json
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from newton_demo.earth_hole import cli, cylinder_collection, cylinder_episode, cylinder_planning, dig, motion, planning
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.metrics import make_grid


def terrain(config, change=0.):
    grid = make_grid(config)
    surface = np.full(grid["shape"][:2], .26)
    return {"grid": grid, "initial_surface": surface, "final_surface": surface+change,
            "final_ratio": np.full((*surface.shape, 1), .5)}


def hole(config, fill=1., removed=0.):
    return {"target": {**config["target"], "surface_z_m": .26, "bottom_z_m": .26-config["target"]["depth_m"]},
            "cylinder_fill_fraction": fill, "removed_mass_kg": removed}


def sample(config, run=0, world=0, cycle=0, held=False, valid=True):
    action = dict(zip((*dig.ACTION, "top_z_m"), [.1, .8, .1, .2, .26]))
    movement = {"estimated_pump_energy_j": 123., "peak_delivered_torque_nm": [11., -22., 33., 44.], "feasible": not held}
    return planning.transition(terrain(config), terrain(config, -.01), hole(config), hole(config, .5, 2.),
        movement, {"valid_physics": valid}, action, held,
        "noisy_heuristic" if world % 2 == 0 else "uniform_random", run, world, cycle,
        cylinder=True, scene_seed=config["simulation"]["seed"])


def test_saved_cylinder_transition_reloads_every_array_and_keeps_legacy_schema(tmp_path):
    config = load_config("configs/earth_hole_v2/collect_d10.json")
    row = sample(config)
    path = tmp_path/"transitions.npz"
    planning.save_transitions([row], path, cylinder=True)
    with np.load(path) as saved:
        assert set(saved.files) == (set(row)-{"labels"}) | {"labels", "label_names"}
        for name, value in row.items():
            if name == "labels":
                assert saved["label_names"].tolist() == list(value)
                np.testing.assert_array_equal(saved[name], [list(value.values())])
            else:
                np.testing.assert_array_equal(saved[name], [value])
        assert saved["height_before"].shape == saved["height_after"].shape == (1, 80, 80)
        assert saved["height_after"].dtype == np.float32
        np.testing.assert_array_equal(saved["height_before"], 0.)
        np.testing.assert_allclose(saved["height_after"], -.01)
        assert row["labels"]["peak_boom_torque_nm"] == 22.
        assert row["labels"]["removed_mass_kg"] == 2.

    # The default shared functions still write precisely the first-study fields/labels.
    old_hole = {"spoil_net_gain_kg": 1., "missing_volume_m3": .1, "over_excavation_volume_m3": .2,
                "limits": {"material_outside_spoil_zone": {"value": 3.}}}
    metrics = {"estimated_pump_energy_j": 123., "peak_delivered_torque_nm": [1., 2., 3., 4.],
               "maximum_tracking_error_m": .01, "feasible": True}
    action = dict(zip((*dig.ACTION, "top_z_m"), row["action"]))
    legacy = planning.transition(terrain(config), terrain(config), old_hole, old_hole, metrics,
                                  {"valid_physics": True}, action, False, "collect", 0, 0, 0)
    planning.save_transitions([legacy], path, {"scene_seed": 42})
    with np.load(path) as saved:
        assert set(saved.files) == {"source", "run", "world", "cycle", "held", "action", "thickness_before",
            "thickness_after", "surface_before", "surface_after", "labels", "label_names", "scene_seed"}
        assert saved["labels"].shape == (1, 11) and saved["scene_seed"].shape == ()


def test_collection_check_counts_valid_actions_and_splits_files_runs_worlds(tmp_path, monkeypatch, capsys):
    paths = []
    for file, depth in enumerate(("d05", "d15")):
        config = load_config(f"configs/earth_hole_v2/collect_{depth}.json")
        rows = [sample(config, run, world, cycle, held=(cycle == 0), valid=(cycle != 1))
                for run in range(5) for world in range(4) for cycle in (0, 1, 19)]
        paths.append(tmp_path/f"{file}.npz")
        planning.save_transitions(rows, paths[-1], cylinder=True)
    result = cylinder_collection.check_collection(paths)
    assert result["total"] == 120 and result["valid_physics"] == 80 and result["valid_transitions"] == 40
    assert result["valid_by_source"] == {"noisy_heuristic": 20, "uniform_random": 20}
    assert result["valid_by_hole_depth_m"] == {"0.05": 20, "0.15": 20}
    assert result["valid_by_cycle"] == {"0": 0, "1": 0, "19": 40}
    sets = [{(row["file"], row["run"], row["world"]) for row in split["trajectories"]}
            for split in result["splits"].values()]
    assert list(map(len, sets)) == [28, 6, 6]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    assert len(set.union(*sets)) == 40
    assert cylinder_collection.check_collection(paths) == result
    monkeypatch.setattr(sys, "argv", ["cli", "validate", "--check", "collection",
        "--dataset", str(paths[0]), "--dataset", str(paths[1])])
    cli.main()
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize("depth", [.05, .10, .15])
def test_collection_configs_keep_the_freeze(depth):
    config = load_config(f"configs/earth_hole_v2/collect_d{round(depth*100):02d}.json")
    frozen = json.loads(open("configs/earth_hole_v2/freeze.json").read())
    for key in ("bounds_xy_m", "floor_z_m", "wall_height_m"):
        assert config["site"][key] == frozen[key]
    assert config["site"]["bed_height_m"] == frozen["bed_size_m"][2]
    for key in ("grid_spacing_m", "particle_spacing_m", "cells_per_world"):
        assert config["simulation"][key] == frozen[key]
    assert config["simulation"]["world_count"] == frozen["study_world_count"] == 8
    assert config["target"]["footprint"]["center_xy_m"] == frozen["default_center_xy_m"]
    assert config["target"]["footprint"]["size_m"] == [.3, .3]
    assert config["target"]["depth_m"] == depth
    assert config["search"]["lip_above_bottom_m"] == pytest.approx([-.04, depth-.01])
    assert config["episode"]["maximum_cycles"] == frozen[f"maximum_cycles_0.3x{depth:.2f}_m"]
    assert config["search"]["collection_cycles"] == 20
    assert config["search"]["collection_spread_unit"] == .15
    assert config["visualization"]["record_particles"] is False
    assert make_grid(config)["shape"][:2] == (80, 80) and make_grid(config)["spacing"] == .02
    assert config["simulation"]["execution"] == "flow_elastic_time"
    assert config["motion"]["early_curl_stick_torque_nm"] == frozen["early_curl_stick_torque_nm"]
    assert config["tolerances"]["cylinder_fill_fraction"] == frozen["cylinder_fill_fraction"]
    assert config["excavator"].get("lip_bevel") is None


def test_noisy_policies_have_private_limits_retry_and_use_executed_load(monkeypatch):
    config = load_config("configs/earth_hole_v2/collect_d10.json")
    target = hole(config)
    bounds = planning.unit_bounds(config, target["target"])
    chosen = planning.actions_of(np.full(4, .5), bounds)[0]
    limits = []

    def choose(fields, hole, config, yaw, load_limit):
        limits.append(load_limit)
        if load_limit < .8:
            return None, [{"reason": "load_limit"}], "no_feasible_stroke"
        return {"action": chosen, "load_l_m": .2}, [], None

    monkeypatch.setattr(cylinder_episode, "choose_stroke", choose)
    monkeypatch.setattr(cylinder_episode, "stroke_load_l_m", lambda *args: .6)
    a, b = [cylinder_collection.NoisyHeuristic(config, bounds, np.random.default_rng(seed)) for seed in (1, 2)]
    action = a(0, {}, target)
    np.testing.assert_allclose(limits, [.7, .77, .847])
    assert action != chosen
    values = np.array([action[key] for key in dig.ACTION])
    assert np.all(values >= bounds[:, 0]) and np.all(values <= bounds[:, 1])
    a.observe({"dig": {"peak_delivered_torque_nm": [0., 0., 1200., 0.], "early_curl": True}})
    assert a.load_limit == pytest.approx(cylinder_episode.update_load_limit(.847, .6, 1200., early_curl=True))
    assert b.load_limit == .7


def test_collection_continues_rejections_and_infeasibility_but_never_revives_invalid_world(tmp_path, monkeypatch):
    config = load_config("configs/earth_hole_v2/collect_d10.json", {"simulation": {"world_count": 2}})
    planner = planning.Planner.__new__(planning.Planner)
    planner.config, planner.output, planner.cylinder, planner.worlds = config, tmp_path, True, 2
    planner.fields, planner.hole = terrain(config), hole(config)
    planner.target = planner.hole["target"]
    planner.settled_thickness = planning.column_thickness(planner.fields)
    planner.bed, planner.masses = np.zeros((2, 3)), np.ones(2)
    planner.transitions, planner.masks = [], {}
    planner.ledger = dict.fromkeys(("cycles_run", "world_cycles", "cycle_wall_seconds", "world_simulated_seconds", "metric_seconds"), 0)
    planner.restore = lambda branch: None
    planner.episode = SimpleNamespace(active_particles=lambda: np.ones((2, 2), bool),
        state0=SimpleNamespace(joint_q=SimpleNamespace(numpy=lambda: np.zeros((2, 4)))),
        mpm=SimpleNamespace(check_sparse_grid_rebuild_status=lambda: None))
    planner.hold = {"times": np.array([0., .05])}
    monkeypatch.setattr(motion, "build", lambda *args: planner.hold)
    monkeypatch.setattr(cylinder_planning, "joint_field", lambda *args: np.zeros((1, 4)))
    monkeypatch.setattr(cylinder_planning, "forward", lambda *args: np.zeros((1, 4)))
    monkeypatch.setattr(cylinder_planning, "outline_clearance", lambda *args: {"clear": True})
    turn, builds = [-1], []

    def stroke(action, *args):
        builds.append(action)
        if len(builds) == 1:
            raise AssertionError("rejected first action")
        return planner.hold, dict(action, top_z_m=.26)

    def step(*args):
        turn[0] += 1
        record = {"history": np.zeros((1, 2, 4)), "final_q": np.zeros((2, 4)), "particles": np.zeros((2, 2, 3))}
        movement = {"feasible": turn[0] != 1, "estimated_pump_energy_j": 123.,
                    "peak_delivered_torque_nm": [1., 2., 3., 4.]}
        checks = [{"valid_physics": turn[0] != 0, "settled": True, "rest_valid_physics": True,
                   "dig": {"invalid_reasons": ["unaccounted_soil_momentum"] if turn[0] == 0 else []}},
                  {"valid_physics": turn[0] != 1, "settled": True}]
        return {"dig": record, "rest_before": record, "rest_after": record, "stepping_seconds": 1.}, [movement]*2, checks, [0., 0.]

    monkeypatch.setattr(cylinder_planning, "stroke", stroke)
    monkeypatch.setattr(cylinder_planning, "dig_step", step)
    monkeypatch.setattr(cylinder_planning, "cylinder_fill", lambda *args: (hole(config), terrain(config, -.01*(turn[0]+1))))
    called = [[], []]

    def policy(world):
        def choose(index, fields, hole):
            called[world].append(index)
            return dict(zip(dig.ACTION, [float(index), .8, .1, .2]))
        return choose

    rows = planner.run([policy(0), policy(1)], horizon=4, source=["noisy_heuristic", "uniform_random"], keep_going=True)
    assert called == [[0, 1, 2, 3], [0, 1]]
    assert [len(row["cycles"]) for row in rows] == [4, 2]
    assert not any(row["completed"] for row in rows)
    assert len(planner.transitions) == 6
    world0 = [t for t in planner.transitions if t["world"] == 0]
    assert [t["action"][0] for t in world0] == [0., 1., 2., 3.]
    assert [t["held"] for t in world0] == [True, False, False, False]
    assert [t["labels"]["feasible"] for t in world0] == [0., 0., 1., 1.]
    for before, after in zip(world0, world0[1:]):
        np.testing.assert_array_equal(before["height_after"], after["height_before"])
    with np.load(tmp_path/"transitions.npz") as saved:
        assert len(saved["cycle"]) == 6 and saved["cycle"].max() == 3
    planner.run([policy(0), policy(1)], horizon=1, source="next", keep_going=True)
    assert planner.transitions[-1]["run"] == 1


def test_tiny_cpu_collection_cli(tmp_path, monkeypatch):
    """Real two-world MPM, branching, removal, metrics and I/O with 50 ms park references.

    Short references bound CPU cost; this tests plumbing, not digging physics.
    Their zero soil impulse can mark the coarse dig invalid; retain that label.
    Only the existing CUDA device gate is bypassed, as in the branching tests.
    """
    from newton_demo.earth_hole import episode
    from newton_demo.earth_hole.removal import dig_step
    source = textwrap.dedent(inspect.getsource(episode.Episode.make_soil_buffers))
    needle = 'assert self.device.is_cuda, "Coupled MPM uses CUDA"'
    assert needle in source
    namespace = dict(vars(episode))
    exec(compile(source.replace(needle, "pass"), episode.__file__, "exec"), namespace)
    monkeypatch.setattr(episode.Episode, "make_soil_buffers", namespace["make_soil_buffers"])
    override = {"simulation": {"device": "cpu", "world_count": 2, "cuda_graph": False,
        "particle_spacing_m": .08, "grid_spacing_m": .16, "cells_per_world": 4096,
        "settle_s": .02, "mpm_iterations": 10}, "search": {"collection_cycles": 1, "collection_spread_unit": 0.}}

    def choose(fields, hole, config, *args):
        action = planning.actions_of(np.full(4, .5), planning.unit_bounds(config, hole["target"]))[0]
        return {"action": action}, [], None

    def stroke(action, fields, target, config, yaw):
        park = config["motion"]["park_pose"]
        reference = motion.build([{"name": "hold", "duration_s": .05, "points": [park, park]}], config)
        return reference, dict(action, top_z_m=target["surface_z_m"])

    monkeypatch.setattr(cylinder_episode, "choose_stroke", choose)
    monkeypatch.setattr(cylinder_planning, "stroke", stroke)
    monkeypatch.setattr(cylinder_planning, "dig_step", lambda episode, refs, removed: dig_step(episode, refs, removed, rest_s=.05))
    monkeypatch.setattr(sys, "argv", ["cli", "collect", "--config", "configs/earth_hole_v2/collect_d10.json",
        "--runs", "1", "--seed", "4", "--override", json.dumps(override), "--output", str(tmp_path)])
    cli.main()
    result = json.loads((tmp_path/"collection.json").read_text())
    assert result["worlds"] == 2 and result["runs"] == 1 and result["transitions"] == 2
    assert result["ledger"]["world_cycles"] == 2
    with np.load(tmp_path/"transitions.npz") as saved:
        assert saved["height_before"].shape == (2, 80, 80)
        assert set(saved["source"]) == {"noisy_heuristic", "uniform_random"}
        np.testing.assert_array_equal(saved["height_before"][:2], 0.)
        assert not saved["held"][0]
        assert np.isfinite(saved["action"][0]).all()
        assert saved["grid_spacing"] == .02
        assert saved["settled_surface"].shape == (80, 80)
