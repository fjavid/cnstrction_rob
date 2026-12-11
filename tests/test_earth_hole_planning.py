"""Batch 8: action bounds, the analytic screen, the merit and the CEM loop."""

import numpy as np

from newton_demo.common import ROOT
from newton_demo.earth_hole import dig, planning
from newton_demo.earth_hole.config import load_config


def setup():
    from newton_demo.earth_hole.target import make_target
    config = load_config(ROOT/"configs/earth_hole/search_pilot.json")
    surface = config["site"]["floor_z_m"]+config["site"]["bed_height_m"]
    return config, make_target(config, surface), surface


def test_middle_of_the_action_box_is_a_buildable_stroke_inside_the_allowed_area():
    config, target, surface = setup()
    bounds = planning.unit_bounds(config, target)
    assert bounds.shape == (len(dig.ACTION), 2) and np.all(bounds[:, 1] > bounds[:, 0])
    actions = planning.actions_of(np.full(2*len(dig.ACTION), .5), bounds)
    assert len(actions) == 2 and actions[0] == actions[1]
    planning.screen(actions, config, surface)                              # raises if the reference builder rejects it
    assert target["bottom_z_m"] < actions[0]["bottom_z_m"] < surface
    # The near end of every run stays far enough inside the allowed top footprint for the soil it pushes.
    axis = np.asarray(config["excavator"]["swing_axis_xy_m"])
    middle = np.hypot(*(np.asarray(target["footprint"]["center_xy_m"])-axis))
    assert bounds[1, 0] >= middle-target["footprint"]["size_m"][0]/2-target["top_margin_m"]+.15-1e-9


def test_merit_ranks_completed_plans_by_hole_error_and_never_prefers_a_failed_one():
    search = load_config(ROOT/"configs/earth_hole/search_pilot.json")["search"]
    row = {"missing_volume_m3": .003, "over_excavation_volume_m3": 0., "required_volume_m3": .007, "required_mass_kg": 11.,
           "material_outside_spoil_zone_kg": 2., "estimated_pump_energy_j": 9000., "completed": True}
    better = dict(row, missing_volume_m3=.002)
    failed = dict(better, missing_volume_m3=0., material_outside_spoil_zone_kg=0., completed=False)
    assert planning.merit(better, search) < planning.merit(row, search) < planning.merit(failed, search)


def test_cem_finds_the_minimum_of_a_simple_objective_and_keeps_failed_candidates_out():
    """Deterministic check of the loop with a planner stub: merit is the distance to a known plan."""
    config, target, surface = setup()
    config["search"].update(generations=8, elite_count=3)
    bounds = planning.unit_bounds(config, target)
    goal = planning.actions_of(np.full(2*len(dig.ACTION), .3), bounds)
    scale = np.diff(bounds, axis=1)[:, 0]

    class Stub:
        worlds, target = 12, None

        def run(self, plans, source="plan"):
            rows = []
            for plan in plans:
                error = sum(float(np.sum(((np.array([a[k] for k in dig.ACTION])-np.array([g[k] for k in dig.ACTION]))/scale)**2))
                            for a, g in zip(plan, goal))
                failed = plan[0]["run_m"] > bounds[2, 0]+.8*scale[2]     # long first runs "fail" in the stub
                rows.append({"merit": error+(planning.FAILED if failed else 0.), "completed": not failed, "actions": plan})
            return rows

    stub = Stub()
    stub.config, stub.target = config, target
    first, history, rejected = planning.cem_open(stub, seed=4)
    again, _, _ = planning.cem_open(stub, seed=4)
    assert first["merit"] == again["merit"]                                 # same seed, same result
    assert first["completed"] and first["merit"] < .02
    assert len(history) == 8*stub.worlds and all(row["completed"] or row["merit"] >= planning.FAILED for row in history)


def test_planner_candidates_start_from_one_bed_and_world_0_executes_exactly_gpu(tmp_path):
    """Two worlds at 8 particles per cell, one CEM generation of one cycle, then the heuristic and a commit."""
    import pytest
    from newton_demo.common import initialize
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for Newton implicit MPM")
    config = load_config(ROOT/"configs/earth_hole/search_pilot.json", {
        "simulation": {"world_count": 2, "particle_spacing_m": .02},
        "search": {"horizon_cycles": 1, "generations": 1, "elite_count": 1}})
    planner = planning.Planner(config, tmp_path)
    selected, history, _ = planning.cem_open(planner, seed=0)
    assert len(history) == 2 and planner.ledger["cycles_run"] == 1 and planner.ledger["world_cycles"] == 2
    # The first sample of the first generation is the centre of the box, run in world 0, which restores exactly:
    # running it again from the saved bed gives the same numbers.
    centre = history[0]
    again, = planner.run([[{key: a[key] for key in dig.ACTION} for a in centre["actions"]]])
    for key in ("merit", "missing_volume_m3", "spoil_net_gain_kg", "estimated_pump_energy_j"):
        assert again[key] == centre[key]
    assert len(planner.transitions) == 2+1 and all(t["thickness_before"].shape == t["thickness_after"].shape for t in planner.transitions)
    # Committing a cycle moves the decision state: the next plan starts from the dug terrain.
    before = planner.hole["missing_volume_m3"]
    row = planner.commit({key: centre["actions"][0][key] for key in dig.ACTION})
    assert row["missing_volume_m3"] == planner.hole["missing_volume_m3"] < before
