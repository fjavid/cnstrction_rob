"""Guard the 2026-12-20 study freeze without loading historical results."""

import json
import math

import numpy as np
import pytest

from newton_demo.common import ROOT
from newton_demo.earth_hole import cylinder_episode, dig, episode, heuristic
from newton_demo.earth_hole.config import load_config


def test_configs_and_heuristic_constants_match_freeze():
    directory = ROOT / "configs/earth_hole_v2"
    frozen = json.loads((directory / "freeze.json").read_text())
    for key in frozen:
        if not key.endswith(("_source", "_reason")):
            assert frozen[key + "_source"], key

    scene, shallow, deep = [load_config(directory / name) for name in (
        "scene.json", "heuristic_shallow.json", "heuristic_deep.json")]
    for config in (scene, shallow, deep):
        site, simulation = config["site"], config["simulation"]
        assert site["bounds_xy_m"] == frozen["bounds_xy_m"]
        size = np.diff(site["bounds_xy_m"], axis=1).ravel().tolist()
        assert [*size, site["bed_height_m"]] == frozen["bed_size_m"]
        for name in ("floor_z_m", "wall_height_m"):
            assert site[name] == frozen[name], name
        for name in ("grid_spacing_m", "particle_spacing_m", "cells_per_world"):
            assert simulation[name] == frozen[name], name
        assert simulation["world_count"] == frozen["heuristic_world_count"] == 1
        assert frozen["lip"] == "blunt" and config["excavator"].get("lip_bevel") is None
        assert config["tolerances"]["cylinder_fill_fraction"] == frozen["cylinder_fill_fraction"]

    for config in (scene, shallow):
        assert config["target"]["footprint"]["center_xy_m"] == frozen["default_center_xy_m"] == [.1, 0.]
    assert deep["target"]["footprint"]["center_xy_m"] == frozen["deep_center_xy_m"] == [.25, 0.]
    for config, diameter, depth, radius in ((shallow, .3, .10, .90), (deep, .4, .25, 1.05)):
        target = config["target"]
        assert target["depth_m"] == depth
        assert target["footprint"]["size_m"] == [diameter, diameter]
        centre = np.array(target["footprint"]["center_xy_m"])
        assert np.linalg.norm(centre-config["excavator"]["swing_axis_xy_m"]) == pytest.approx(radius)
        assert config["search"]["lip_above_bottom_m"] == pytest.approx([
            -frozen["lip_below_bottom_m"], depth-frozen["lip_under_original_surface_m"]])
        assert config["motion"]["early_curl_stick_torque_nm"] == frozen["early_curl_stick_torque_nm"]
        assert config["episode"]["maximum_cycles"] == frozen[f"maximum_cycles_{diameter:.1f}x{depth:.2f}_m"]
    assert shallow["episode"]["maximum_cycles"] == 20
    assert deep["episode"]["maximum_cycles"] == 114

    # R8 upper masses, independent of observed episode stopping counts.
    for diameter, depth, upper_mass in (
        (.3, .05, 10), (.3, .10, 33), (.3, .15, 74), (.3, .20, 137),
        (.3, .25, 227), (.4, .05, 16), (.4, .25, 281),
    ):
        assert frozen[f"maximum_cycles_{diameter:.1f}x{depth:.2f}_m"] == max(20, 2*math.ceil(upper_mass/5))
    assert frozen["study_world_count"] == 8  # Future study jobs; episodes above remain one world.
    planner_target = load_config(directory / "target.json")
    assert planner_target["search"]["energy_reference_j"] == frozen["energy_reference_j"]
    assert planner_target["tolerances"]["cylinder_fill_fraction"] == frozen["cylinder_fill_fraction"]
    assert frozen["cylinder_fill_penalty_weight"] is None
    assert "provisional" in planner_target["search"]["note"]
    # Deliberately do not pin the provisional numeric penalty to 1.0.

    for module, names in (
        (cylinder_episode, "STICK_TORQUE_TARGET_NM UNLOADED_STICK_TORQUE_NM INITIAL_LOAD_LIMIT_L_M "
         "MIN_LOAD_LIMIT_L_M MAX_LOAD_LIMIT_L_M MIN_UPDATE_LOAD_L_M LOAD_LIMIT_GROWTH LOAD_FORWARD_MARGIN_M"),
        (heuristic, "RUN_MAX_M RUN_MIN_M LIP_DEPTH_MAX_M GROUND_BELOW_LIP_M PUSH_MARGIN_M MINIMUM_VOLUME_M3 "
         "SHIFTS_M BIN_M WINDOW_SHARE DEEP_BITE_REFERENCE_DEPTH_M DEEP_BITE_MAX_M "
         "CYLINDER_FLOOR_SWEEP_M CYLINDER_FLOOR_DILATION_M"),
        (episode, "EARLY_CURL_FILTER_S"),
        (dig, "EARLY_CURL_EXIT_SPACING_M"),
    ):
        for name in names.split():
            value = getattr(module, name)
            assert (list(value) if isinstance(value, tuple) else value) == frozen[name], name

    # The early-curl feedback torque is an inline rule, not a named constant.
    load = frozen["INITIAL_LOAD_LIMIT_L_M"]
    baseline = frozen["UNLOADED_STICK_TORQUE_NM"]
    expected = load*(frozen["STICK_TORQUE_TARGET_NM"]-baseline)/(
        frozen["early_curl_feedback_stick_torque_nm"]-baseline)
    assert cylinder_episode.update_load_limit(load, load, 1200., early_curl=True) == pytest.approx(expected)
