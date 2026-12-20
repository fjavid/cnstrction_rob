"""CPU-only case resolution and a small saved-particle report, without MPM."""

import json

import numpy as np
import pytest

from newton_demo.common import write_json
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.motion import build
from newton_demo.earth_hole.numerics_v2 import (
    CASES, CASE_SETS, CONFIG, FROZEN_CONFIG, NOMINAL, REPEAT, bed_cell_capacity,
    case_overrides, case_plan, merge, report,
)
from newton_demo.earth_hole.metrics import cylinder_fill, make_grid


@pytest.mark.parametrize("case_set", ["default", "grid30"])
def test_case_overrides_and_partial_particle_report(tmp_path, case_set):
    original = load_config(CONFIG)
    nominal = load_config(CONFIG, case_overrides(NOMINAL))
    assert nominal == merge(original, {"visualization": {"record_particles": False}, "simulation": {
        "grid_spacing_m": .04, "particle_spacing_m": .0133333, "cells_per_world": 65536}})
    assert case_overrides(NOMINAL) == case_overrides(REPEAT)
    assert list(CASES) == [NOMINAL, REPEAT, "dt_2p5ms", "iterations_100", "grid_30mm",
                           "ppc_64", "seed_1", "seed_2", "graph_off", "refined_30mm"]
    assert list(CASE_SETS["grid30"]) == ["grid30_nominal", "grid30_repeat", "grid30_seed_1",
                                        "grid30_seed_2", "grid30_dt_2p5ms", "grid_25mm"]
    assert case_overrides("grid30_nominal", "grid30") == case_overrides("grid_30mm")
    assert case_overrides("grid30_repeat", "grid30") == case_overrides("grid_30mm")
    nominal_name, repeat_name = list(CASE_SETS[case_set])[:2]
    prefix = "grid30_" if case_set == "grid30" else ""
    seed_name, dt_name = prefix+"seed_1", prefix+"dt_2p5ms"
    nominal = load_config(CONFIG, case_overrides(nominal_name, case_set))
    reference = None
    for row in case_plan(case_set):
        config = load_config(FROZEN_CONFIG, case_overrides(row["case"], case_set))
        sim = config["simulation"]
        dims = np.r_[np.diff(config["site"]["bounds_xy_m"]).ravel(), config["site"]["bed_height_m"]]
        assert sim["cells_per_world"] >= np.prod(np.ceil(dims/sim["grid_spacing_m"])+4)
        assert sim["cells_per_world"] == bed_cell_capacity(config) == row["cells_per_world"]
        assert sim["cells_per_world"] == (65536 if sim["grid_spacing_m"] == .04 else 131072)
        if case_set == "grid30":
            assert sim["grid_spacing_m"] == (.025 if row["case"] == "grid_25mm" else .03)
            assert sim["particle_spacing_m"] == pytest.approx(sim["grid_spacing_m"]/3)
            assert sim["coupling_dt_s"] == (.0025 if row["case"] == dt_name else .005)
            assert sim["rigid_dt_s"] == original["simulation"]["rigid_dt_s"]
            assert sim["mpm_iterations"] == 50
            assert sim["seed"] == ({"grid30_seed_1": 1, "grid30_seed_2": 2}.get(row["case"], 42))
        assert sim["execution"] == "flow_elastic_time" and config["motion"]["early_curl_stick_torque_nm"] == 1200
        assert config["episode"]["maximum_cycles"] == 20 and sim["world_count"] == 1
        ratios = [sim["coupling_dt_s"]/sim["rigid_dt_s"], sim["coupling_dt_s"]/sim["control_dt_s"],
                  sim["control_dt_s"]/sim["rigid_dt_s"]]
        assert all(r >= 1 and np.isclose(r, round(r)) for r in ratios)
        assert round(ratios[0]) % 2 == 0
        make_grid(config)
        current = build(config["numerics_frozen"]["phases"], config)
        if reference is not None:
            assert np.array_equal(current["pose"], reference["pose"])
        reference = current
    assert load_config(CONFIG) == original

    # A small particle box with a known cleared cylinder, on the actual v2 bed.
    axes = [np.arange(-.05, .26, .025), np.arange(-.15, .16, .025), np.arange(-.2275, .26, .025)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    mass = .025**3*nominal["site"]["bulk_density_kg_m3"]
    masses = np.full(len(points), mass)
    inside = np.linalg.norm(points[:, :2]-[.1, 0.], axis=1) < .15
    for name, bottom in ((nominal_name, .15), (repeat_name, .152), (seed_name, .19)):
        folder = tmp_path/name
        stroke, episode = folder/"stroke", folder/"episode"
        stroke.mkdir(parents=True)
        (episode/"cycles").mkdir(parents=True)
        removed = inside & (points[:, 2] > bottom)
        final = points.copy()
        if name == repeat_name:
            final[~removed, 2] += .001
        hole, _ = cylinder_fill(points, final, masses, nominal, removed)
        initial_hole, _ = cylinder_fill(points, points, masses, nominal)
        kg = float(masses[removed].sum())
        write_json(stroke/"config.json", nominal)
        np.savez_compressed(stroke/"state.npz", initial=points[None], particles=final[None], removed=removed[None], particle_mass=mass)
        write_json(stroke/"stroke.json", {"removed_mass_kg": kg, "estimated_pump_energy_j": 100.,
                   "peak_torques_nm": [30., 40., 50.], "cut_deadline_error_m": .001,
                   "motion": {"dig": {"early_curl": name == seed_name, "early_curl_cut_fraction": .75 if name == seed_name else 1.}},
                   "feasible": True, "valid_physics": True, "settled": True, "hole": hole})
        write_json(episode/"episode.json", {"config": nominal, "initial_hole": initial_hole})
        np.savez_compressed(episode/"initial_state.npz", particles=points[None], particle_mass=mass)
        np.savez_compressed(episode/"state_001.npz", particles=final[None], removed=removed[None])
        write_json(episode/"cycles/001.json", {"cycle": 1, "cylinder_fill_fraction": hole["cylinder_fill_fraction"],
                   "removed_mass_kg": kg, "estimated_pump_energy_j": 100., "feasible": True,
                   "valid_physics": True, "soil_checks": {"settled": True}, "stop_reason": "cycle_budget"})
    result = report(tmp_path, case_set=case_set)
    by = {row["case"]: row for row in result["rows"]}
    assert not result["complete"] and by[dt_name]["episode"] is None
    assert result["nominal"] == nominal_name and result["repeat"] == repeat_name
    assert by[seed_name]["stroke"]["fill_change_pp"] > 2
    assert f"{seed_name}/stroke" in result["unresolved_comparisons"]
    assert by["metric_10mm"]["stroke"]["hole"]["metric_grid_spacing_m"] == .01
    assert by[seed_name]["stroke"]["surface_difference_m"]["signed_mean"] > .02
    assert result["nominal_repeat_spread_pp"]["stroke"] == pytest.approx(
        abs(by[repeat_name]["stroke"]["fill_change_pp"]))
    assert result["nominal_repeat_spread_pp"]["stroke"] > 0
    assert by[nominal_name]["episode"]["energy_per_kg_j"] == pytest.approx(100/by[nominal_name]["episode"]["removed_mass_kg"])
    text = (tmp_path/"numerics.md").read_text()
    assert "FLAG" in text and "True / 0.750" in text and "Early curl / cut fraction" in text
    assert json.loads((tmp_path/"numerics.json").read_text())["rows"] == result["rows"]
    # Slurm can stop after committing a cycle and while compressing its state.
    (tmp_path/nominal_name/"episode/state_001.npz").write_bytes(b"PK\x03\x04")
    path = tmp_path/nominal_name/"episode/cycles/001.json"
    row = json.loads(path.read_text())
    row["stop_reason"] = None
    write_json(path, row)
    # Keep the real failure name in both closing summaries, excluding the allowed hold diagnostic.
    for path in (tmp_path/seed_name/"stroke/stroke.json", tmp_path/seed_name/"episode/cycles/001.json"):
        row = json.loads(path.read_text())
        row.update(valid_physics=False, soil_checks={"settled": True,
                   "dig": {"invalid_reasons": ["bucket_wall_passage"]},
                   "rests": [{"invalid_reasons": ["unaccounted_soil_momentum"]}]})
        write_json(path, row)
    partial = report(tmp_path, case_set=case_set)
    by = {row["case"]: row for row in partial["rows"]}
    assert by[nominal_name]["episode"]["passed"] is None
    assert by["metric_10mm"]["episode"]["final_fill_fraction"] is None
    assert partial["nominal_repeat_spread_pp"]["episode"] is None
    closing = (tmp_path/"numerics.md").read_text().split("Unqualified cases: ")[1]
    for measurement in ("stroke", "episode"):
        assert f"{seed_name}/{measurement} (invalid physics: bucket_wall_passage)" in closing
    assert f"{nominal_name}/episode (partial: episode incomplete)" in closing
    assert f"{dt_name}/stroke (partial: missing stroke data)" in closing
    assert "unaccounted_soil_momentum" not in closing
