"""Resolved SI configuration using the repository's existing JSON convention."""

import copy
import json
from pathlib import Path

import numpy as np

from newton_demo.common import ROOT


def merge(base, changes):
    result = copy.deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path=None, overrides=None):
    path = Path(path or ROOT/"configs/earth_articulated/nominal.json")
    values = json.loads(path.read_text())
    if "extends" in values:
        parent = values.pop("extends")
        values = merge(load_config(path.parent/parent), values)
    if overrides:
        values = merge(values, overrides)
    return validate(values)


def validate(config):
    sim, soil, arm, hyd, traj, obj = [config[k] for k in
                                      ["simulation", "soil", "excavator", "hydraulics", "trajectory", "objective"]]
    assert arm["asset"] == "procedural", "External assets are not imported/approved; see assets/ASSET_SOURCES.md"
    assert sim["world_count"] > 0 and sim["grid_spacing_m"] > 0 and sim["rigid_dt_s"] > 0
    assert sim.get("collider_mobility", "articulated_effective") in ("articulated_effective", "zero")
    sim.setdefault("proxy_rewind", False)  # Explicit legacy setting for saved pre-correction configs.
    assert isinstance(sim["proxy_rewind"], bool)
    sim.setdefault("maximum_closed_wall_crossing_mass_kg", 0.)
    assert sim["maximum_closed_wall_crossing_mass_kg"] >= 0
    sim.setdefault("maximum_bucket_wall_penetration_m", min(.25*arm["wall_thickness_m"], .25*sim["grid_spacing_m"]))
    assert sim["maximum_bucket_wall_penetration_m"] >= 0
    ratio = sim["mpm_dt_s"]/sim["rigid_dt_s"]
    assert ratio >= 1 and np.isclose(ratio, round(ratio)), "Coupling step must be an integer number of rigid steps"
    assert sim["particles_per_cell"] in (1, 8, 27)
    assert sim["mpm_iterations"] > 0 and sim["cells_per_world"] > 0
    assert np.all(np.array(soil["bed_size_m"]) > 0) and soil["density_kg_m3"] > 0
    assert soil["young_modulus_pa"] > 0 and -1 < soil["poisson_ratio"] < .5
    assert np.all(np.array(arm["link_masses_kg"]) > 0)
    assert np.all(np.array(arm["bucket_size_m"]) > 2*arm["wall_thickness_m"])
    arm["joint_limits_rad"] = np.deg2rad(arm["joint_limits_deg"]).tolist()
    assert np.all(np.diff(arm["joint_limits_rad"], axis=1) > 0)
    assert np.all(np.array(arm["torque_limits_nm"]) > 0)
    assert 0 < hyd["pump_efficiency"] <= 1 and not hyd["regeneration"]
    bore, rod = np.array(hyd["bore_diameter_m"]), np.array(hyd["rod_diameter_m"])
    assert np.all((bore > rod) & (rod > 0))
    assert hyd["pressure_limit_pa"] > hyd["minimum_inlet_pressure_pa"]+hyd["valve_margin_pa"]
    assert hyd["return_pressure_pa"] >= 0 and hyd["total_flow_limit_m3_s"] > 0
    assert hyd["pump_architecture"] in ("shared_load_sensing_approx", "independent_ideal")
    assert hyd["mode"] in ("quasistatic_limited", "postprocess")
    assert np.all(np.diff(hyd["stroke_bounds_m"], axis=1) > 0)
    assert traj["degree"] == 3 and traj["num_control_points"] > traj["degree"]
    assert traj["duration_s"] > 0 and traj["type"] in ("spline", "five_parameter")
    for seconds in [traj["duration_s"], sim["settle_s"], sim["hold_s"]]:
        assert seconds >= 0 and np.isclose(seconds/sim["mpm_dt_s"], round(seconds/sim["mpm_dt_s"]))
    assert all(obj[k] > 0 for k in ["mass_ref_kg", "energy_ref_j", "force_ref_n", "force_limit_n"])
    return config


def bucket_config(config):
    arm = config["excavator"]
    return {"bucket_size": arm["bucket_size_m"], "plate_thickness": arm["wall_thickness_m"]}
