"""Cylinder heuristic choices, reach, stopping, and the durable episode ledger."""

import copy
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from newton_demo.common import ROOT, write_json
from newton_demo.earth_hole import cylinder_episode, dig, heuristic, motion
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.cylinder_episode import (choose_stroke, outline_clearance, report,
    stop_interpretation, stop_reason, stroke_load_l_m, terrain_diagnostics, update_load_limit,
    STICK_TORQUE_TARGET_NM, UNLOADED_STICK_TORQUE_NM, INITIAL_LOAD_LIMIT_L_M, TEMPLATE_LIMIT)
from newton_demo.earth_hole.metrics import cylinder_fill
from newton_demo.earth_hole.synthetic import bed_particles

CONFIG = ROOT/"configs/earth_hole_v2/heuristic_shallow.json"
DEEP = ROOT/"configs/earth_hole_v2/heuristic_deep.json"


def test_second_study_centre_and_unchanged_first_study_and_lip_pilot():
    for path in (CONFIG, DEEP, ROOT/"configs/earth_hole_v2/scene.json"):
        config = load_config(path)
        centre = config["target"]["footprint"]["center_xy_m"]
        assert centre == ([.25, 0.] if path == DEEP else [.1, 0.])
        radius = 1.05 if path == DEEP else .9
        assert np.linalg.norm(np.array(centre)-config["excavator"]["swing_axis_xy_m"]) == pytest.approx(radius)
    for path in (ROOT/"configs/earth_hole/pilot.json", ROOT/"configs/earth_hole_v2/lip_pilot.json"):
        assert load_config(path)["target"]["footprint"]["center_xy_m"] == [.1, 0.]


def test_load_limit_drops_immediately_rises_slowly_clips_and_ignores_tiny_loads():
    assert UNLOADED_STICK_TORQUE_NM == 490.
    expected = min(.6*(STICK_TORQUE_TARGET_NM-490)/(900-490), .7*1.10)
    assert update_load_limit(.7, .6, 900.) == pytest.approx(expected)
    assert update_load_limit(.7, .9, 500.) == pytest.approx(.77)
    assert update_load_limit(.7, .72, STICK_TORQUE_TARGET_NM) == pytest.approx(.72)
    assert update_load_limit(.7, .15, 1500.) == .2
    assert update_load_limit(1.35, 1., 490.) == 1.4
    assert update_load_limit(.7, .149, 1500.) == .7


@pytest.fixture(scope="module")
def terrain():
    config = load_config(CONFIG)
    initial, masses = bed_particles(config, .02)
    hole, fields = cylinder_fill(initial, initial, masses, config)
    return config, initial, masses, hole, fields


def test_floor_region_has_near_lateral_and_far_margins(terrain):
    config, _, _, hole, _ = terrain
    # Scene centre (0.10, 0), swing axis (-0.8, 0), radius 0.15.
    # Cell centres lie on the four exact boundaries of the enlarged floor.
    grid = {"lo": np.array([-.2005, -.2205, 0.]), "spacing": .001, "shape": (522, 442, 1)}
    weights = heuristic.cylinder_floor_weights(grid, hole["target"], config)
    assert weights[20, 220] == pytest.approx(.5)   # near x=-0.18, 0.13 beyond -0.05
    assert weights[500, 220] == pytest.approx(.5)  # far x=0.30, 0.05 beyond 0.25
    assert weights[300, 20] == pytest.approx(.5)   # lateral y=-0.20
    assert weights[300, 420] == pytest.approx(.5)  # lateral y=+0.20
    assert weights[10, 220] == weights[510, 220] == 0
    assert weights[30, 220] == weights[490, 220] == 1
    # The sweep makes a capsule with a straight lateral edge between its centres.
    assert weights[260, 420] == pytest.approx(.5)


def synthetic_floor(flat, hole, height):
    fields = dict(flat, final_surface=height)
    fields["cylinder_surface_height"] = np.clip(height-hole["target"]["bottom_z_m"], 0, hole["target"]["depth_m"])
    fields["cylinder_occupied_height"] = fields["cylinder_surface_height"].copy()
    return fields


@pytest.mark.parametrize("path", [CONFIG, DEEP])
def test_yaw_set_stays_in_true_cylinder_span_and_keeps_zero(path):
    config = load_config(path)
    initial, masses = bed_particles(config, .02)
    hole, fields = cylinder_fill(initial, initial, masses, config)
    centre = np.asarray(hole["target"]["footprint"]["center_xy_m"])-config["excavator"]["swing_axis_xy_m"]
    half = np.arcsin(hole["target"]["footprint"]["size_m"][0]/(2*np.linalg.norm(centre)))
    yaws = {a["yaw_rad"] for a, _, _ in heuristic.cylinder_actions(fields, hole["target"], config)}
    assert 0. in yaws and len(yaws) == 9
    assert max(abs(yaw) for yaw in yaws) <= half


def test_score_prefers_cylinder_cut_over_larger_dilated_ring_cut(terrain, monkeypatch):
    config, _, _, hole, flat = terrain
    grid = flat["grid"]
    x = grid["lo"][0]+(np.arange(grid["shape"][0])+.5)*grid["spacing"]
    bottom = hole["target"]["bottom_z_m"]
    height = np.broadcast_to(np.where(x[:, None] < -.06, bottom+.1, bottom+.01), flat["final_surface"].shape)
    fields = synthetic_floor(flat, hole, height)
    ring = dict(yaw_rad=0., end_radius_m=.60, run_m=.14, bottom_z_m=bottom+.025)
    inside = dict(ring, end_radius_m=.80)
    profile = np.array([[.3, .26], [1.9, .26]])
    monkeypatch.setattr(heuristic, "next_actions", lambda *args: [(ring, .26, profile), (inside, .26, profile)])
    monkeypatch.setattr(motion, "build", lambda *args: {"pose": np.zeros((1, 4))})
    monkeypatch.setattr(dig, "plate_intrusion", lambda *args: np.zeros(1))
    monkeypatch.setattr(cylinder_episode, "outline_clearance", lambda *args: {"clear": True})
    chosen, _, reason = choose_stroke(fields, hole, config, load_limit=np.inf)
    assert reason is None and chosen["action"] == inside and chosen["built_candidates"] == 2
    monkeypatch.setattr(heuristic, "next_actions", lambda *args: [(ring, .26, profile)])
    other, _, _ = choose_stroke(fields, hole, config, load_limit=np.inf)
    assert other["predicted_floor_cut_volume_m3"] > chosen["predicted_floor_cut_volume_m3"]
    assert other["predicted_cut_volume_m3"] < chosen["predicted_cut_volume_m3"]


def test_load_uses_local_maximum_over_run_and_unchanged_forward_litres():
    config = load_config(DEEP)
    target = {"surface_z_m": .26, "bottom_z_m": .01}
    fields = {"grid": {"lo": np.array([-.05, -.025, 0.]), "spacing": .05, "shape": (3, 1, 1)},
              "final_surface": np.array([[.20], [.10], [.14]]), "cylinder_occupied_height": np.zeros((3, 1))}
    action = dict(yaw_rad=0., end_radius_m=.8, run_m=.1, bottom_z_m=.08)
    underside = .08-config["excavator"]["wall_thickness_m"]
    litres = ((.20-underside)+(.10-underside)+(.14-underside))*.05**2*1000
    expected = (.14-.08)*litres
    assert stroke_load_l_m(action, fields, target, config) == pytest.approx(expected)
    assert stroke_load_l_m(action, fields, dict(target, surface_z_m=.4), config) == pytest.approx(expected)
    assert stroke_load_l_m(dict(action, bottom_z_m=.15), fields, target, config) == 0.


@pytest.mark.parametrize("failed_builds,plate_failure,angles", [
    (0, False, [35.]), (1, False, [35., 45.]), (2, False, [35., 45., 50.]),
    (3, False, [35., 45., 50.]), (0, True, [35.])])
def test_entry_fallback_only_follows_build_failure(terrain, monkeypatch, failed_builds, plate_failure, angles):
    config, _, _, hole, fields = terrain
    action = dict(yaw_rad=0., end_radius_m=.8, run_m=.26, bottom_z_m=.20)
    profile = np.array([[.3, .26], [1.9, .26]])
    monkeypatch.setattr(heuristic, "next_actions", lambda *args: [(action, .26, profile)])
    original = dig.cycle_without_dump
    attempted = []

    def phases(*args, entry_rad):
        attempted.append(round(float(np.degrees(entry_rad))))
        return original(*args, entry_rad=entry_rad)

    def build(*args):
        if len(attempted) <= failed_builds:
            raise AssertionError("Unreachable or near-singular tool path")
        return {"pose": np.zeros((1, 4))}

    monkeypatch.setattr(dig, "cycle_without_dump", phases)
    monkeypatch.setattr(motion, "build", build)
    monkeypatch.setattr(dig, "plate_intrusion", lambda *args: np.array([.01 if plate_failure else 0.]))
    monkeypatch.setattr(cylinder_episode, "outline_clearance", lambda *args: {"clear": True})
    chosen, rejected, reason = choose_stroke(fields, hole, config)
    assert attempted == angles
    if failed_builds == 3 or plate_failure:
        assert chosen is None and reason == "no_feasible_stroke"
    else:
        assert reason is None and chosen["entry_angle_deg"] == angles[-1]
    assert [row["entry_angle_deg"] for row in rejected] == (angles if chosen is None else angles[:-1])


def test_clean_cylinder_with_near_heap_selects_apron_run(terrain):
    config, _, _, hole, flat = terrain
    grid = flat["grid"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*grid["spacing"] for a in (0, 1)]
    heap = (x[:, None] >= -.18) & (x[:, None] < -.07) & (np.abs(y[None, :]) <= .10)
    bottom = hole["target"]["bottom_z_m"]
    fields = synthetic_floor(flat, hole, np.where(heap, bottom+.06, bottom-.02))
    assert not (fields["footprint_weights"]*fields["cylinder_surface_height"]).any()
    chosen, _, reason = choose_stroke(fields, hole, config)
    assert reason is None
    near = .90-.15
    assert chosen["action"]["end_radius_m"] < near-.10
    assert chosen["predicted_cut_volume_m3"] == 0
    assert chosen["predicted_floor_cut_volume_m3"] > 0
    assert_bounded_choice(chosen, fields, hole, config)


def test_lateral_ledges_choose_yawed_stroke_below_ledge(terrain):
    config, _, _, hole, flat = terrain
    grid = flat["grid"]
    y = grid["lo"][1]+(np.arange(grid["shape"][1])+.5)*grid["spacing"]
    bottom = hole["target"]["bottom_z_m"]
    height = np.broadcast_to(np.where(np.abs(y) <= .15, bottom-.02, bottom+.08), flat["final_surface"].shape).copy()
    fields = synthetic_floor(flat, hole, height)
    chosen, _, reason = choose_stroke(fields, hole, config)
    assert reason is None
    assert abs(chosen["action"]["yaw_rad"]) > .05
    assert chosen["action"]["bottom_z_m"] < bottom+.08
    assert_bounded_choice(chosen, fields, hole, config)


def test_bite_reference_ignores_one_outlier_and_clips_grade():
    surface = np.full((10, 12), .10)
    wide = np.ones(surface.shape, dtype=bool)
    interior = wide.copy()
    interior[:, [0, -1]] = False
    expected = heuristic.cylinder_bite_ground(surface, interior, wide, .25)
    surface[4, 5] = .24
    assert heuristic.cylinder_bite_ground(surface, interior, wide, .25) == expected
    surface[:, :3] = .40
    median, shoulder = heuristic.cylinder_bite_ground(surface, interior, wide, .25)
    assert median == .10 and shoulder == .25


def test_choices_follow_untouched_half_dug_empty_and_unreachable_cylinders(terrain):
    config, initial, masses, hole, fields = terrain
    first, _, reason = choose_stroke(fields, hole, config)
    assert reason is None and first["action"]["end_radius_m"] >= .65
    centre = config["target"]["footprint"]["center_xy_m"]
    radius = np.linalg.norm(initial[:, :2]-centre, axis=1)
    cleared = (radius <= .18) & (initial[:, 2] > hole["target"]["bottom_z_m"]-.025)
    half = cleared & (initial[:, 0] > centre[0])
    remaining, half_fields = cylinder_fill(initial, initial, masses, config, half)
    second, _, reason = choose_stroke(half_fields, remaining, config)
    assert reason is None and 0 < remaining["cylinder_fill_fraction"] < 1
    assert second["action"]["end_radius_m"] < first["action"]["end_radius_m"]
    empty, empty_fields = cylinder_fill(initial, initial, masses, config, cleared)
    assert empty["passed"] and stop_reason(empty, True, 2, 8) == "hole_passes"
    # Passing belongs to the true cylinder, even while the apron has work.
    assert heuristic.next_actions(empty_fields, empty["target"], config)
    fully_dug = dict(empty_fields, cylinder_surface_height=np.zeros_like(fields["final_surface"]),
                     cylinder_occupied_height=np.zeros_like(fields["final_surface"]))
    assert heuristic.next_actions(fully_dug, empty["target"], config) == []
    unreachable = copy.deepcopy(config)
    unreachable["target"]["footprint"]["center_xy_m"] = [.9, 0.]
    outside, outside_fields = cylinder_fill(initial, initial, masses, unreachable)
    chosen, rejected, reason = choose_stroke(outside_fields, outside, unreachable)
    assert chosen is None and rejected and reason == "no_feasible_stroke"


@pytest.mark.parametrize("fill,expected", [(0., "hole_passes"), (.02, "hole_passes"), (.02000001, None)])
def test_stopping_uses_pass_metric_per_world_and_requires_settled(fill, expected):
    # The same <= comparison as cylinder_fill. Each call is one world's reading.
    hole = {"passed": fill <= .02, "cylinder_fill_fraction": fill}
    assert stop_reason(hole, True, 1, 8) == expected
    assert stop_reason(hole, False, 1, 8) == "soil_not_settled"
    assert stop_reason(hole, True, 1, 8, valid=False) == "cycle_failed"
    if not hole["passed"]:
        assert stop_reason(hole, True, 8, 8) == "cycle_budget"
        assert stop_reason(hole, True, 1, 8, removed_kg=0) == "no_soil_removed"


def test_no_predicted_removal_ends_instead_of_running_an_air_stroke(terrain, monkeypatch):
    config, _, _, hole, fields = terrain
    action = dict(yaw_rad=0., end_radius_m=.8, run_m=.25, bottom_z_m=.5)
    monkeypatch.setattr(heuristic, "next_actions", lambda *args: [(action, .26, np.array([[.5, .26], [1.5, .26]]))])
    chosen, rejected, reason = choose_stroke(fields, hole, config)
    assert chosen is None and reason == "no_removable_soil"
    assert rejected[0]["reason"] == "no_predicted_removal"


def assert_bounded_choice(chosen, fields, hole, config):
    action = chosen["action"]
    grid = fields["grid"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*grid["spacing"] for a in (0, 1)]
    arm = config["excavator"]
    wide = dict(config, excavator=dict(arm, bucket_size_m=[arm["bucket_size_m"][0],
        arm["bucket_size_m"][1]+2*arm["wall_thickness_m"], arm["bucket_size_m"][2]]))
    band, along = heuristic.strip({"weights": {"x": x, "y": y}}, action["yaw_rad"], wide)
    run = band & (along >= action["end_radius_m"]) & (along <= action["end_radius_m"]+action["run_m"])
    grade = hole["target"]["surface_z_m"]
    interior, _ = heuristic.strip({"weights": {"x": x, "y": y}}, action["yaw_rad"], config)
    ground, shoulder = heuristic.cylinder_bite_ground(fields["final_surface"], run & interior, run, grade)
    bound = np.interp(grade-ground, [0., heuristic.DEEP_BITE_REFERENCE_DEPTH_M], [.075, heuristic.DEEP_BITE_MAX_M])
    assert action["bottom_z_m"] >= ground-bound-1e-12
    assert action["bottom_z_m"] >= shoulder-.075-1e-12
    assert hole["target"]["bottom_z_m"]-.04-1e-12 <= action["bottom_z_m"]
    assert action["bottom_z_m"] <= hole["target"]["bottom_z_m"]+config["search"]["lip_above_bottom_m"][1]+1e-12
    reference = chosen["reference"]
    cut0 = reference["pose"][reference["deadline_steps"][0]]
    profile = np.array(chosen["ground_profile_m"])
    assert cut0[1] >= np.interp(cut0[0], profile[:, 0], profile[:, 1])+.01-1e-12
    assert chosen["planned_plate_intrusion_m"] <= dig.PLATE_INTRUSION_LIMIT_M
    assert outline_clearance(reference["pose"], config)["clear"]
    assert chosen["built_candidates"] > 0


@pytest.mark.parametrize("path", [CONFIG, DEEP])
def test_untouched_bite_is_not_forced_down_by_search_ceiling(path):
    config = load_config(path)
    initial, masses = bed_particles(config, .02)
    hole, fields = cylinder_fill(initial, initial, masses, config)
    chosen, _, reason = choose_stroke(fields, hole, config, load_limit=np.inf)
    assert reason is None
    assert chosen["action"]["bottom_z_m"] == pytest.approx(hole["target"]["surface_z_m"]-.075)
    assert_bounded_choice(chosen, fields, hole, config)


@pytest.fixture(scope="module", params=[.3, .4])
def cone_base(request):
    # Test both diameters while there is still soil down to the deepest bottom.
    config = load_config(DEEP, {"target": {"footprint": {"size_m": [request.param]*2}}})
    initial, masses = bed_particles(config, .02)
    hole, fields = cylinder_fill(initial, initial, masses, config)
    return config, hole, fields


def test_rim_heap_does_not_raise_bite_reference_but_remains_in_clearance_profile(terrain):
    config, _, _, hole, flat = terrain
    grid = flat["grid"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*grid["spacing"] for a in (0, 1)]
    rim = (x[:, None] >= -.05) & (x[:, None] <= .25) & (np.abs(y[None, :]) >= .09) & (np.abs(y[None, :]) <= .13)
    surface = flat["final_surface"].copy()
    grade = hole["target"]["surface_z_m"]
    surface[rim] = grade+.075
    action, _, profile = heuristic.cylinder_actions(dict(flat, final_surface=surface), hole["target"], config)[0]
    assert action["bottom_z_m"] == pytest.approx(grade-.075)
    assert profile[:, 1].max() == pytest.approx(grade+.075)


@pytest.mark.parametrize("depth,bite,ladder", [(0., .075, [.075, .05, .03, .01, -.02, -.05]),
    (.06, .046, [.046, .03, .01, -.02, -.05]), (.15, .017, [.017, .01, -.02, -.05])])
def test_maximum_bite_tapers_with_ground_depth(depth, bite, ladder):
    config = load_config(DEEP)
    initial, masses = bed_particles(config, .02)
    hole, fields = cylinder_fill(initial, initial, masses, config)
    highest = hole["target"]["surface_z_m"]-depth
    fields["final_surface"][:] = highest
    fields["cylinder_surface_height"][:] = highest-hole["target"]["bottom_z_m"]
    fields["cylinder_occupied_height"][:] = fields["cylinder_surface_height"]
    candidates = heuristic.cylinder_actions(fields, hole["target"], config)
    assert candidates[0][0]["bottom_z_m"] == pytest.approx(highest-bite)
    attempted_bites = sorted({round(highest-action["bottom_z_m"], 8) for action, _, _ in candidates}, reverse=True)
    assert attempted_bites == pytest.approx(ladder)


def test_deep_guarded_ladder_offers_lips_above_median():
    config = load_config(DEEP)
    initial, masses = bed_particles(config, .02)
    hole, flat = cylinder_fill(initial, initial, masses, config)
    grid = flat["grid"]
    y = grid["lo"][1]+(np.arange(grid["shape"][1])+.5)*grid["spacing"]
    median = hole["target"]["surface_z_m"]-.16
    height = np.broadcast_to(np.where(np.abs(y) > .11, median+.06, median), flat["final_surface"].shape)
    fields = synthetic_floor(flat, hole, height)
    candidates = heuristic.cylinder_actions(fields, hole["target"], config)
    centred = [action for action, _, _ in candidates if abs(action["yaw_rad"]) < 1e-12]
    first = centred[0]
    lips = {action["bottom_z_m"] for action in centred
            if (action["end_radius_m"], action["run_m"]) == (first["end_radius_m"], first["run_m"])}
    assert first["bottom_z_m"] == pytest.approx(median+.06-.075)
    assert hole["target"]["surface_z_m"]-first["bottom_z_m"] > .12
    assert any(lip == pytest.approx(median+.02) for lip in lips)
    assert any(lip == pytest.approx(median+.05) for lip in lips)


def test_load_gate_rejects_heavy_deep_run_and_selects_light_retry(monkeypatch):
    config = load_config(DEEP)
    initial, masses = bed_particles(config, .02)
    hole, flat = cylinder_fill(initial, initial, masses, config)
    fields = synthetic_floor(flat, hole, np.full_like(flat["final_surface"], .10))
    heavy = dict(yaw_rad=0., end_radius_m=.8, run_m=.26, bottom_z_m=.02)
    light = dict(heavy, bottom_z_m=.09)
    profile = np.array([[.3, .10], [1.9, .10]])
    monkeypatch.setattr(heuristic, "next_actions", lambda *args: [(heavy, .10, profile), (light, .10, profile)])
    chosen, rejected, reason = choose_stroke(fields, hole, config)
    assert reason is None and chosen["action"] == light
    assert chosen["predicted_cut_volume_m3"] > 0
    assert hole["target"]["surface_z_m"]-light["bottom_z_m"] > .12
    assert len(rejected) == 1 and rejected[0]["action"] == heavy
    assert rejected[0]["reason"] == "load_limit"
    assert rejected[0]["load_l_m"] > .70


def test_load_gate_applies_at_shallow_depth_and_uses_episode_limit(terrain, monkeypatch):
    config, _, _, hole, fields = terrain
    heavy = dict(yaw_rad=0., end_radius_m=.8, run_m=.26, bottom_z_m=.185)
    light = dict(heavy, bottom_z_m=.23)
    profile = np.array([[.3, .26], [1.9, .26]])
    monkeypatch.setattr(heuristic, "next_actions", lambda *args: [(heavy, .26, profile), (light, .26, profile)])
    assert hole["target"]["surface_z_m"]-heavy["bottom_z_m"] < .12
    chosen, rejected, reason = choose_stroke(fields, hole, config, load_limit=.3)
    assert reason is None and chosen["action"] == light
    assert chosen["load_limit_l_m"] == .3
    assert chosen["load_l_m"] == stroke_load_l_m(light, fields, hole["target"], config)
    assert rejected[0]["reason"] == "load_limit" and rejected[0]["load_l_m"] > .3
    chosen, _, reason = choose_stroke(fields, hole, config, load_limit=1.4)
    assert reason is None and chosen["action"] == heavy


@pytest.mark.parametrize("angle", [27, 30, 34])
@pytest.mark.parametrize("depth", [.05, .10, .15, .20, .25])
def test_hole_shaped_cones_build_or_report_rejections(cone_base, angle, depth, tmp_path):
    config, hole, flat = cone_base
    fields = dict(flat)
    grid = fields["grid"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*grid["spacing"] for a in (0, 1)]
    xx, yy = np.meshgrid(x, y, indexing="ij")
    centre = config["target"]["footprint"]["center_xy_m"]
    radius = config["target"]["footprint"]["size_m"][0]/2
    surface, bottom = hole["target"]["surface_z_m"], hole["target"]["bottom_z_m"]
    fields["final_surface"] = np.minimum(surface, surface-depth+
        np.maximum(np.hypot(xx-centre[0], yy-centre[1])-radius, 0)*np.tan(np.radians(angle)))
    fields["cylinder_surface_height"] = np.clip(fields["final_surface"]-bottom, 0, .25)
    fields["cylinder_occupied_height"] = fields["cylinder_surface_height"].copy()
    chosen, rejected, reason = choose_stroke(fields, hole, config)
    if chosen:
        assert reason is None
        assert_bounded_choice(chosen, fields, hole, config)
    else:
        assert reason == "no_feasible_stroke" and rejected
        write_json(tmp_path/"episode.json", {"config": config, "initial_hole": hole, "captured_graph_used": False})
        write_json(tmp_path/"terminal.json", {"stop_reason": reason, "rejected_candidates": rejected})
        result = report(tmp_path)
        assert result["stop_interpretation"]
        assert sum(result["rejected_candidate_counts"].values()) == len(rejected)



# Millimetre heights sampled every six 20 mm cells from the reviewer's full
# resolution cycle-1 surfaces. Interpolation makes equivalent trenches with
# standing shoulders and spoil heaps; no test reads local simulation outputs.
SAVED_TRENCHES_MM = [
    (DEEP, [
        [247, 252, 295, 307, 309, 317, 280, 250, 248],
        [251, 253, 298, 273, 261, 276, 293, 255, 250],
        [252, 256, 280, 54, 38, 39, 280, 253, 252],
        [250, 255, 255, 59, 46, 57, 260, 255, 250],
        [252, 254, 237, 95, 94, 85, 245, 253, 251],
        [253, 253, 246, 149, 152, 209, 250, 252, 251],
        [250, 252, 253, 241, 231, 240, 255, 252, 251],
        [250, 252, 254, 252, 253, 253, 253, 251, 250],
        [250, 252, 252, 252, 252, 253, 253, 250, 250]]),
    (CONFIG, [
        [247, 251, 250, 254, 259, 253, 249, 249, 248],
        [251, 250, 264, 319, 318, 301, 259, 252, 250],
        [252, 253, 292, 278, 263, 285, 293, 250, 252],
        [250, 254, 280, 135, 138, 135, 277, 253, 250],
        [252, 254, 257, 138, 125, 123, 258, 252, 251],
        [253, 252, 256, 181, 159, 195, 255, 252, 251],
        [250, 252, 253, 242, 240, 246, 254, 252, 251],
        [250, 252, 254, 252, 253, 253, 253, 251, 250],
        [250, 252, 252, 252, 252, 253, 253, 250, 250]])]


@pytest.mark.parametrize("path,heights", SAVED_TRENCHES_MM)
def test_saved_full_resolution_trenches_have_bounded_buildable_choices(path, heights):
    config = load_config(path)
    initial, masses = bed_particles(config, .02)
    hole, fields = cylinder_fill(initial, initial, masses, config)
    nx, ny = fields["final_surface"].shape
    along_y = np.array([np.interp(np.arange(ny), np.arange(16, 65, 6), row) for row in heights])*.001
    fields["final_surface"] = np.array([np.interp(np.arange(nx), np.arange(12, 61, 6), col) for col in along_y.T]).T
    hole["target"]["surface_z_m"] = .253
    hole["target"]["bottom_z_m"] = .253-config["target"]["depth_m"]
    fields["cylinder_surface_height"] = np.clip(fields["final_surface"]-hole["target"]["bottom_z_m"], 0, config["target"]["depth_m"])
    fields["cylinder_occupied_height"] = fields["cylinder_surface_height"].copy()
    chosen, _, reason = choose_stroke(fields, hole, config)
    assert reason is None
    assert_bounded_choice(chosen, fields, hole, config)


@pytest.mark.parametrize("heap", [0., .04])
def test_choice_compares_covered_volume_instead_of_returning_first_build(terrain, monkeypatch, heap):
    config, _, _, hole, fields = terrain
    fields = dict(fields, final_surface=fields["final_surface"]+heap)
    small = dict(yaw_rad=0., end_radius_m=.79, run_m=.24, bottom_z_m=.24)
    large = dict(yaw_rad=0., end_radius_m=.78, run_m=.25, bottom_z_m=.185+heap)
    profile = np.array([[.3, .26+heap], [1.9, .26+heap]])
    monkeypatch.setattr(heuristic, "next_actions", lambda *args: [(small, .26+heap, profile), (large, .26+heap, profile)])
    chosen, _, reason = choose_stroke(fields, hole, config, load_limit=np.inf)
    assert reason is None and chosen["action"] == large
    assert chosen["built_candidates"] == 2
    # The primary score covers the true footprint, clipped vertically at grade.
    grid = fields["grid"]
    x = grid["lo"][0]+(np.arange(grid["shape"][0])+.5)*grid["spacing"]
    y = grid["lo"][1]+(np.arange(grid["shape"][1])+.5)*grid["spacing"]
    radius = x-config["excavator"]["swing_axis_xy_m"][0]
    covered = (radius[:, None] >= .78) & (radius[:, None] <= 1.03) & (np.abs(y[None, :]) <= .125)
    cut_height = min(.10, .075+config["excavator"]["wall_thickness_m"]-heap)
    weights = fields["footprint_weights"]
    expected = float(weights[covered].sum()*cut_height*grid["spacing"]**2)
    assert chosen["predicted_cut_volume_m3"] == pytest.approx(expected)


def test_optimized_reference_checks_match_asserts_on(tmp_path):
    code = '''
import json
import numpy as np
from newton_demo.earth_hole import dig, motion
from newton_demo.earth_hole.config import load_config
c = load_config("configs/earth_hole_v2/heuristic_deep.json")
rows = []
for end, lip, ground in [(0.7, .1, .26), (.85, .1, .26), (.81, -.03, .045), (.05, .1, .26)]:
    a = dict(yaw_rad=0., end_radius_m=end, run_m=.25, bottom_z_m=lip)
    try:
        r = motion.build(dig.cycle_without_dump(c, a, ground), c)
        rows.append(dict(q=r["q"].tolist(), pose=r["pose"].tolist()))
    except AssertionError as e:
        rows.append(str(e))
print(json.dumps(rows))
'''
    outputs = []
    for flags in ([], ["-O"]):
        run = subprocess.run([sys.executable, *flags, "-c", code], cwd=ROOT, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout+run.stderr
        outputs.append(run.stdout)
    assert outputs[0] == outputs[1]


def test_partial_report_sums_each_saved_cycle_once_and_retains_failure(tmp_path, terrain):
    config, _, _, hole, _ = terrain
    write_json(tmp_path/"episode.json", {"config": config, "initial_hole": hole, "captured_graph_used": False})
    (tmp_path/"cycles").mkdir()
    for i, (kg, energy) in enumerate(((2., 10.), (3., 30.)), 1):
        write_json(tmp_path/"cycles"/f"{i:03d}.json", {"removed_mass_kg": kg, "estimated_pump_energy_j": energy,
            "hole": hole, "stop_reason": None, "valid_physics": True, "feasible": True,
            "terrain": {"minimum_soil_depth_under_path_m": .2}})
    first = report(tmp_path)
    assert not first["complete"] and first["stop_reason"] == "partial_saved_cycles"
    assert first["cycles_run"] == 2 and first["removed_mass_kg"] == 5
    assert first["estimated_pump_energy_j"] == 40 and first["estimated_energy_per_kg_removed_j"] == 8
    # A partial temporary file cannot be mistaken for a completed cycle.
    (tmp_path/"cycles"/"003.json.tmp").write_text('{"incomplete":')
    assert report(tmp_path) == first
    write_json(tmp_path/"terminal.json", {"stop_reason": "no_feasible_stroke", "rejected_candidates": [{"reason": "reach"}]})
    result = report(tmp_path)
    assert result["stop_reason"] == "no_feasible_stroke"
    assert result["stop_interpretation"] == TEMPLATE_LIMIT
    assert result["rejected_candidate_counts"] == {"reach": 1}


def test_stop_interpretation_uses_rejection_mix_and_executed_failures():
    assert stop_interpretation("no_feasible_stroke", {"Unreachable or near-singular tool path": 3,
        "Cylinder near toggle/singular transmission": 3, "no_predicted_removal": 4}) == TEMPLATE_LIMIT
    for gate in ("lip_above_search_ceiling", "no_predicted_removal"):
        text = stop_interpretation("no_feasible_stroke", {gate: 99, "reach": 1})
        assert gate in text and "reach limit" not in text
    cycle = {"feasible": False, "valid_physics": True,
             "motion": {"dig": {"failure_reasons": ["deadline_missed"]}, "rests": []},
             "soil_checks": {"dig": {"invalid_reasons": []}, "rests": []},
             "actual_clearance": {"clear": True}}
    assert stop_interpretation("cycle_failed", {}, cycle) == (
        "the executed stroke was infeasible: deadline_missed; "
        "a limit of the heuristic's stroke on this machine, not a soil result")
    cycle["feasible"] = True
    cycle["valid_physics"] = False
    cycle["motion"]["dig"]["failure_reasons"] = []
    cycle["soil_checks"]["dig"]["invalid_reasons"] = ["bucket_wall_passage"]
    assert stop_interpretation("cycle_failed", {}, cycle) == (
        "the executed stroke was physically invalid: bucket_wall_passage; "
        "a simulation validity failure, not a soil result")
    cycle["feasible"] = False
    assert "a simulation validity failure, not a soil result" in stop_interpretation("cycle_failed", {}, cycle)
    for reason in ("soil_not_settled", "hole_passes", "no_soil_removed", "cycle_budget",
                   "no_removable_soil", "partial_saved_cycles"):
        assert stop_interpretation(reason, {})


def test_cone_runout_and_floor_cover_ignore_disconnected_lowering(terrain):
    config, _, _, _, fields = terrain
    fields = copy.deepcopy(fields)
    fields["final_surface"] = fields["initial_surface"].copy()
    # Connected trench from the cylinder to the machine-side wall.
    fields["final_surface"][:34, 35:45] -= .2
    fields["final_surface"][70:75, 70:75] -= .3
    path = np.zeros((80, 80), dtype=bool)
    path[:34, 35:45] = True
    result = terrain_diagnostics(fields, config, path)
    assert result["meets_machine_side_wall"]
    assert result["machine_side_wall_gap_m"] == pytest.approx(0.)
    assert result["machine_side_runout_m"] == pytest.approx(.45)
    assert result["cone_extent_xy_m"][0][1] < .2
    assert result["minimum_soil_depth_under_path_m"] == pytest.approx(.3)


def test_cpu_episode_cli_writes_recomputable_cycle_and_report(tmp_path):
    # This coarse fixture keeps one particle per 40 mm MPM cell.
    override = {"simulation": {"device": "cpu", "grid_spacing_m": .04, "particle_spacing_m": .04, "mpm_iterations": 10},
                "episode": {"maximum_cycles": 1}, "visualization": {"record_particles": False}}
    run = subprocess.run([sys.executable, "-O", "-m", "newton_demo.earth_hole.cylinder_episode",
        "--config", str(CONFIG), "--output", str(tmp_path), "--override", json.dumps(override)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout+run.stderr
    result = report(tmp_path)
    assert result["cycles_run"] == 1
    row = result["cycles"][0]
    assert row["motion"]["duration_s"] == 10.5
    assert row["removed_mass_kg"] > 0 and row["feasible"] and row["valid_physics"]
    assert row["estimated_pump_energy_j"] == sum(m["estimated_pump_energy_j"] for m in [row["motion"]["dig"], *row["motion"]["rests"]])
    with np.load(tmp_path/"initial_state.npz") as initial, np.load(tmp_path/"state_001.npz") as final:
        masses = np.full(initial["particles"].shape[1], float(initial["particle_mass"]))
        measured, _ = cylinder_fill(initial["particles"][0], final["particles"][0], masses, load_config(CONFIG, override), final["removed"][0])
        assert measured == row["hole"]
        assert masses.sum() == pytest.approx(masses[~final["removed"][0]].sum()+row["removed_mass_kg"])


@pytest.mark.parametrize("passes", [True, False])
def test_episode_continues_after_infeasible_cycle_and_cli_retains_failure(tmp_path, monkeypatch, passes):
    from newton_demo.earth_hole import episode, removal, simulate

    config = load_config(CONFIG, {"episode": {"maximum_cycles": 2}})
    points = np.zeros((1, 1, 3))
    stub = SimpleNamespace(worlds=1, particles_per_world=1, graph=None, device="cpu", statics=[],
        settle=lambda seconds: {"positions": points, "velocities": points, "mass": 1.},
        mpm=SimpleNamespace(check_sparse_grid_rebuild_status=lambda: None))
    monkeypatch.setattr(episode, "Episode", lambda *args: stub)
    monkeypatch.setattr(removal, "settled_surfaces", lambda *args: [.26])
    count, limits = [], []
    fields = {"final_surface": np.zeros((1, 1)), "initial_surface": np.zeros((1, 1))}

    def fill(*args):
        passed = passes and len(count) == 2
        return {"passed": passed, "cylinder_fill_fraction": 0. if passed else .5,
                "removed_mass_kg": float(len(count))}, fields

    reference = {"pose": np.zeros((1, 4))}

    def choose(fields, hole, config, yaw, load_limit):
        limits.append(load_limit)
        return {"action": {"yaw_rad": .1}, "reference": reference,
                "load_l_m": .4, "load_limit_l_m": load_limit}, [], None

    def dig_step(*args):
        count.append(1)
        record = {"particles": points, "history": np.zeros((1, 1, 1)), "final_q": np.zeros((1, 4))}
        records = {key: record for key in ("dig", "rest_before", "rest_after")}
        records["hold_references"] = [reference]
        movement = {"estimated_pump_energy_j": 10., "feasible": len(count) != 1,
                    "dig": {"peak_delivered_torque_nm": [10., 20., 900., 40.]}, "rests": [{}, {}]}
        return records, [movement], [{"settled": True, "valid_physics": True}], [1.]

    monkeypatch.setattr(cylinder_episode, "cylinder_fill", fill)
    monkeypatch.setattr(cylinder_episode, "choose_stroke", choose)
    monkeypatch.setattr(removal, "dig_step", dig_step)
    monkeypatch.setattr(episode, "joint_field", lambda *args: np.zeros((1, 4)))
    monkeypatch.setattr(cylinder_episode, "forward", lambda *args: np.zeros((2, 4)))
    monkeypatch.setattr(cylinder_episode, "outline_clearance", lambda *args: {"clear": True})
    monkeypatch.setattr(cylinder_episode, "path_columns", lambda *args: np.zeros((1, 1), dtype=bool))
    monkeypatch.setattr(cylinder_episode, "terrain_diagnostics", lambda *args: {"minimum_soil_depth_under_path_m": .2})
    monkeypatch.setattr(simulate, "save_cycle", lambda *args, **kwargs: None)
    result = cylinder_episode.run_episode(config, tmp_path)
    assert len(count) == result["cycles_run"] == 2
    assert result["stop_reason"] == ("hole_passes" if passes else "cycle_budget")
    assert result["complete"] and not result["task_success"] and result["valid_physics"]
    assert result["infeasible_cycle_count"] == 1 and result["infeasible_cycles"] == [1]
    assert "cycle 1 was infeasible" in result["stop_interpretation"]
    assert "episode counts as failed" in result["terminal"]["stop_interpretation"]
    assert result["cycles"][0]["stop_reason"] is None
    after_first = update_load_limit(INITIAL_LOAD_LIMIT_L_M, .4, 900.)
    assert limits == [INITIAL_LOAD_LIMIT_L_M, after_first]
    assert result["load_limit_history_l_m"] == [INITIAL_LOAD_LIMIT_L_M, after_first, update_load_limit(after_first, .4, 900.)]
    assert result["cycles"][0]["peak_stick_torque_nm"] == 900.
    assert result["cycles"][0]["load_l_m"] == .4
    assert result["cycles"][0]["load_limit_l_m"] == INITIAL_LOAD_LIMIT_L_M
    monkeypatch.setattr(sys, "argv", ["cylinder_episode", "--report-only", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as status:
        cylinder_episode.main()
    assert status.value.code == 1


@pytest.fixture
def stubbed_cylinder_episode(monkeypatch):
    from newton_demo.earth_hole import episode, removal, simulate

    config = load_config(CONFIG, {"episode": {"maximum_cycles": 2}})
    points, executed = np.zeros((1, 1, 3)), []
    stub = SimpleNamespace(worlds=1, particles_per_world=1, graph=None, device="cpu", statics=[],
        settle=lambda seconds: {"positions": points, "velocities": points, "mass": 1.},
        mpm=SimpleNamespace(check_sparse_grid_rebuild_status=lambda: None))
    monkeypatch.setattr(episode, "Episode", lambda *args: stub)
    monkeypatch.setattr(removal, "settled_surfaces", lambda *args: [.26])
    fields = {"final_surface": np.zeros((1, 1)), "initial_surface": np.zeros((1, 1))}
    monkeypatch.setattr(cylinder_episode, "cylinder_fill", lambda *args: (
        {"passed": False, "cylinder_fill_fraction": .5, "removed_mass_kg": float(len(executed))}, fields))

    def dig_step(episode, references, removed):
        executed.append(references[0])
        record = {"particles": points, "history": np.zeros((1, 1, 1)), "final_q": np.zeros((1, 4))}
        records = {key: record for key in ("dig", "rest_before", "rest_after")}
        records["hold_references"] = references
        movement = {"estimated_pump_energy_j": 10., "feasible": True,
                    "dig": {"peak_delivered_torque_nm": [0., 0., 490., 0.]}, "rests": [{}, {}]}
        return records, [movement], [{"settled": True, "valid_physics": True}], [1.]

    monkeypatch.setattr(removal, "dig_step", dig_step)
    monkeypatch.setattr(episode, "joint_field", lambda *args: np.zeros((1, 4)))
    monkeypatch.setattr(cylinder_episode, "forward", lambda *args: np.zeros((2, 4)))
    monkeypatch.setattr(cylinder_episode, "outline_clearance", lambda *args: {"clear": True})
    monkeypatch.setattr(cylinder_episode, "path_columns", lambda *args: np.zeros((1, 1), dtype=bool))
    monkeypatch.setattr(cylinder_episode, "terrain_diagnostics", lambda *args: {"minimum_soil_depth_under_path_m": .2})
    monkeypatch.setattr(simulate, "save_cycle", lambda *args, **kwargs: None)
    return config, executed


@pytest.mark.parametrize("threshold, expected_limits, expected_retries", [
    (.4, [.7, .77], [0, 0]),
    (.8, [.7, .77, .847, .9317], [2, 0]),
])
def test_episode_retries_load_limit_before_stroke(tmp_path, monkeypatch, stubbed_cylinder_episode,
                                                 threshold, expected_limits, expected_retries):
    config, executed = stubbed_cylinder_episode
    limits, execution_counts = [], []

    def choose(fields, hole, config, yaw, load_limit):
        limits.append(load_limit)
        execution_counts.append(len(executed))
        if load_limit < threshold:
            return None, [{"reason": "load_limit"}], "no_feasible_stroke"
        return {"action": {"yaw_rad": .1}, "reference": {"pose": np.zeros((1, 4))},
                "load_l_m": threshold, "load_limit_l_m": load_limit}, [], None

    monkeypatch.setattr(cylinder_episode, "choose_stroke", choose)
    result = cylinder_episode.run_episode(config, tmp_path)
    assert result["cycles_run"] == len(executed) == 2
    assert result["stop_reason"] == "cycle_budget"
    assert limits == pytest.approx(expected_limits)
    assert execution_counts == [0]*(expected_retries[0]+1)+[1]
    assert [row["load_limit_retries"] for row in result["cycles"]] == expected_retries
    for row, limit in zip(result["cycles"], expected_limits[-2:]):
        assert row["planned_load_limit_l_m"] == row["load_limit_l_m"] == pytest.approx(limit)
        assert row["next_load_limit_l_m"] == pytest.approx(limit*1.1)
    assert result["terminal"]["load_limit_retries"] == 0
    assert result["terminal"]["planned_load_limit_l_m"] == pytest.approx(expected_limits[-1])
    assert report(tmp_path) == result


@pytest.mark.parametrize("threshold, retries, final_limit", [(0., 0, .7), (.8, 2, .847), (np.inf, 8, 1.4)])
def test_episode_stops_when_load_limit_cannot_help(tmp_path, monkeypatch, stubbed_cylinder_episode,
                                                 threshold, retries, final_limit):
    config, executed = stubbed_cylinder_episode
    limits = []

    def choose(fields, hole, config, yaw, load_limit):
        limits.append(load_limit)
        gate = "load_limit" if load_limit < threshold else "reach"
        return None, [{"reason": gate}], "no_feasible_stroke"

    monkeypatch.setattr(cylinder_episode, "choose_stroke", choose)
    result = cylinder_episode.run_episode(config, tmp_path)
    assert result["stop_reason"] == "no_feasible_stroke"
    assert result["cycles_run"] == len(executed) == 0
    assert len(limits) == retries+1
    assert limits[-1] == pytest.approx(final_limit)
    assert all(limit <= cylinder_episode.MAX_LOAD_LIMIT_L_M for limit in limits)
    terminal = json.loads((tmp_path/"terminal.json").read_text())
    assert result["terminal"] == terminal
    assert terminal["load_limit_retries"] == retries
    assert terminal["planned_load_limit_l_m"] == pytest.approx(final_limit)
