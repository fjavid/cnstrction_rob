from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.cylinder_check import PARTICLE_SPACING_M, cylinder_scenarios
from newton_demo.earth_hole.metrics import cylinder_fill, cylinder_score
from newton_demo.earth_hole.synthetic import bed_particles, hole_mask
from newton_demo.earth_hole.target import footprint_distance

CONFIG = Path(__file__).resolve().parents[1]/"configs/earth_hole_v2/target.json"


def flat_floor_scene(depth=.1, surface=.25456, floor_above_bottom=0.):
    """An unjittered lattice with a wide cut and a floor at a known height."""
    config = load_config(CONFIG)
    spacing = load_config(CONFIG.parent.parent/"earth_hole/pilot.json")["simulation"]["particle_spacing_m"]
    config["site"]["bed_height_m"] = 19*spacing
    config["target"]["depth_m"] = depth
    initial, masses = bed_particles(config, spacing)
    initial[:, 2] += surface-19*spacing
    floor = surface-depth+floor_above_bottom
    wide = footprint_distance(initial[:, :2], config["target"]["footprint"]) < .06
    removed = wide & (initial[:, 2]+.5*spacing > floor)
    final = initial.copy()
    # Translate the remaining stack so its flat top is exactly the chosen floor.
    kept = wide & ~removed
    final[kept, 2] += floor-(initial[kept, 2]+.5*spacing).max()
    return config, initial, masses, final, removed


@pytest.mark.parametrize("depth", [.05, .10, .15])
def test_empty_cylinder_with_flush_floor_between_grid_planes(depth):
    config, initial, masses, final, removed = flat_floor_scene(depth)
    metrics, _ = cylinder_fill(initial, final, masses, config, removed)
    assert metrics["target"]["bottom_z_m"]/.02 != pytest.approx(round(metrics["target"]["bottom_z_m"]/.02))
    assert metrics["cylinder_fill_fraction"] == pytest.approx(0., abs=1e-10)
    assert metrics["passed"]


@pytest.mark.parametrize("surface", [.25456, .266666])
def test_undug_bed_between_grid_planes_is_full(surface):
    config, initial, masses, _, _ = flat_floor_scene(surface=surface)
    metrics, _ = cylinder_fill(initial, initial, masses, config)
    assert metrics["target"]["surface_z_m"] == pytest.approx(surface)
    assert metrics["cylinder_fill_fraction"] == pytest.approx(1., abs=1e-10)


def test_floor_and_bottom_in_same_cell_match_hand_volume():
    shortfall = .0133333/2
    config, initial, masses, final, removed = flat_floor_scene(surface=.266666, floor_above_bottom=shortfall)
    config["metric"]["surface_change_dead_band_m"] = 0.  # Include every lowered column in the volume balance.
    metrics, fields = cylinder_fill(initial, final, masses, config, removed)
    bottom = metrics["target"]["bottom_z_m"]
    assert int(bottom/.02) == int((bottom+shortfall)/.02)
    expected = shortfall/config["target"]["depth_m"]
    assert metrics["cylinder_fill_fraction"] == pytest.approx(expected, abs=1e-10)
    for key in ("filled_volume_below_surface_m3", "filled_volume_occupied_m3"):
        assert metrics[key]/metrics["cylinder_volume_m3"] == pytest.approx(expected, abs=1e-10)
    total_lowered = np.maximum(fields["initial_surface"]-fields["final_surface"], 0).sum()*.02**2
    cleared_inside = (1-expected)*metrics["cylinder_volume_m3"]
    assert metrics["extra_excavation_volume_m3"] == pytest.approx(total_lowered-cleared_inside, abs=1e-10)


@pytest.fixture(scope="module")
def scenes():
    config = load_config(CONFIG)
    initial, masses, cases = cylinder_scenarios(config)
    return config, initial, masses, {case["name"]: case for case in cases}


@pytest.mark.parametrize("xy_offset,depth_offset", [(0., 0.), (.005, .005), (.01, .01), (.015, .015), (0., .018), (.02, .02)])
def test_clear_cylinder_passes_at_grid_offsets(scenes, xy_offset, depth_offset):
    config, initial, masses, _ = scenes
    config = deepcopy(config)
    config["target"]["footprint"]["center_xy_m"] = [0.1+xy_offset, xy_offset]
    config["target"]["depth_m"] += depth_offset
    target = cylinder_fill(initial, initial, masses, config)[0]["target"]
    removed = hole_mask(initial, target, margin=PARTICLE_SPACING_M, extra_depth=.5*PARTICLE_SPACING_M)
    final = initial.copy()
    final[removed, 2] += 10
    metrics, fields = cylinder_fill(initial, final, masses, config, removed)
    assert metrics["cylinder_fill_fraction"] <= .02 and metrics["passed"]
    edge = fields["footprint_weights"]
    assert ((edge > 0) & (edge < 1)).any()
    assert metrics["cylinder_volume_m3"] == pytest.approx(metrics["analytic_cylinder_volume_m3"], rel=.01)
    assert metrics["removed_mass_kg"] == pytest.approx(masses[removed].sum())
    json.dumps(metrics, allow_nan=False)


def test_cone_passes_and_reports_extra_volume(scenes):
    config, initial, masses, cases = scenes
    case = cases["wide_deep_cone"]
    metrics, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"])
    assert metrics["passed"]
    # No rim deposit: bulk volume removed minus the cylinder is extra digging.
    expected = masses[case["removed"]].sum()/config["site"]["bulk_density_kg_m3"]-metrics["cylinder_volume_m3"]
    assert metrics["extra_excavation_volume_m3"] == pytest.approx(expected, rel=.02)


def test_known_shortfall_fails(scenes):
    config, initial, masses, cases = scenes
    case = cases["short_hole"]
    metrics, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"])
    assert not metrics["passed"]
    assert case["fill_fraction_resolution"] == .005
    assert metrics["cylinder_fill_fraction"] == pytest.approx(case["expected_fill_fraction"], abs=case["fill_fraction_resolution"])


def test_loose_soil_counts_above_supported_surface(scenes):
    config, initial, masses, cases = scenes
    case = cases["loose_soil"]
    metrics, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"])
    assert metrics["filled_volume_occupied_m3"] > metrics["filled_volume_below_surface_m3"]
    assert metrics["filled_volume_m3"] == metrics["filled_volume_occupied_m3"]
    assert metrics["filled_volume_m3"] > .8*case["returned_soil_mass_kg"]/config["site"]["bulk_density_kg_m3"]
    assert not metrics["passed"]
    assert metrics["rim_soil_mass_kg"] == 0


def cube_sum_fill(points, masses, target, density):
    """Grid-free cube volume, with 16 by 16 samples across each cube's face."""
    side = np.cbrt(masses/density)
    height = np.maximum(np.minimum(points[:, 2]+side/2, target["surface_z_m"])
                        - np.maximum(points[:, 2]-side/2, target["bottom_z_m"]), 0)
    xy = points[:, :2]-target["footprint"]["center_xy_m"]
    radius = target["footprint"]["size_m"][0]/2
    keep = (height > 0) & (np.linalg.norm(xy, axis=1) < radius+side)
    offsets = (np.arange(16)+.5)/16-.5
    samples = np.stack(np.meshgrid(offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 2)
    inside = np.linalg.norm(xy[keep, None]+side[keep, None, None]*samples, axis=2) <= radius
    volume = np.sum(inside.mean(axis=1)*height[keep]*side[keep]**2)
    return volume/(np.pi*radius**2*target["depth_m"])


def test_same_loose_soil_counts_when_floor_is_lowered(scenes):
    config, initial, masses, _ = scenes
    target = cylinder_fill(initial, initial, masses, config)[0]["target"]
    bottom = target["bottom_z_m"]
    wide = footprint_distance(initial[:, :2], target["footprint"]) <= PARTICLE_SPACING_M
    slab = np.flatnonzero(wide & (initial[:, 2] >= bottom-.09) & (initial[:, 2] <= bottom+.04))
    loose = slab[np.random.default_rng(7).random(len(slab)) < .25]
    readings, references = [], []
    for overdig in (.0067, .06, .09):
        removed = wide & (initial[:, 2] >= bottom-overdig)
        removed[loose] = False
        # All retained particles stay in place, representing sparse soil at rest.
        metrics, _ = cylinder_fill(initial, initial, masses, config, removed)
        reference = cube_sum_fill(initial[~removed], masses[~removed], target, config["site"]["bulk_density_kg_m3"])
        assert metrics["cylinder_fill_fraction"] == pytest.approx(reference, abs=.005)
        assert not metrics["passed"]
        readings.append(metrics["cylinder_fill_fraction"])
        references.append(reference)
    assert readings == pytest.approx([readings[0]]*3, abs=1e-10)
    assert references == pytest.approx([references[0]]*3, abs=1e-10)


def test_soil_above_surface_beside_and_overhanging_cylinder_does_not_count():
    config = load_config(CONFIG)
    spacing = config["metric"]["grid_spacing_m"]
    config["site"]["bed_height_m"] = 13*spacing
    initial, masses = bed_particles(config, spacing)
    target = cylinder_fill(initial, initial, masses, config)[0]["target"]
    distance = footprint_distance(initial[:, :2], target["footprint"])
    # Whole metric columns leave supported ground in fractional edge columns.
    removed = (distance <= 0) & (initial[:, 2] >= target["bottom_z_m"]-.04)
    before, _ = cylinder_fill(initial, initial, masses, config, removed)
    cx, cy = target["footprint"]["center_xy_m"]
    radius = target["footprint"]["size_m"][0]/2
    block = ((np.abs(initial[:, 0]-(cx+radius)) < 2*spacing)
             & (np.abs(initial[:, 1]-cy) < 2*spacing) & (initial[:, 2] < 6*spacing))
    pile = initial[block]+[0, 0, target["surface_z_m"]-config["site"]["floor_z_m"]]
    assert (pile[:, 2]-spacing/2 >= target["surface_z_m"]-1e-12).all()
    pile_distance = footprint_distance(pile[:, :2], target["footprint"])
    assert (pile_distance < 0).any() and (pile_distance > 0).any()
    final = initial.copy()
    moved = np.flatnonzero(removed)[:len(pile)]
    final[moved] = pile
    removed[moved] = False
    after, fields = cylinder_fill(initial, final, masses, config, removed)
    edge = (fields["footprint_weights"] > 0) & (fields["footprint_weights"] < 1)
    assert (fields["final_surface"][edge] > target["surface_z_m"]+.04).any()
    for key in ("cylinder_fill_fraction", "filled_volume_below_surface_m3", "filled_volume_occupied_m3"):
        assert after[key] == pytest.approx(before[key], abs=1e-10)


def test_removed_particle_parking_changes_nothing(scenes):
    config, initial, masses, cases = scenes
    results = [cylinder_fill(initial, cases[name]["final"], masses, config, cases[name]["removed"])
               for name in ("clear_cylinder", "one_removed_particle_unparked")]
    assert results[0][0] == results[1][0]
    for key in ("initial_surface", "final_surface", "final_ratio"):
        np.testing.assert_array_equal(results[0][1][key], results[1][1][key])


def test_rim_soil_tracks_origin_and_counts_all_unremoved_soil_in_grid(scenes):
    config, initial, masses, cases = scenes
    case = cases["rim_soil"]
    metrics, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"])
    assert metrics["rim_soil_mass_kg"] == pytest.approx(case["expected_rim_soil_mass_kg"])
    assert metrics["passed"]
    # Unmoved soil outside the footprint has not been counted as rim soil.
    moved = ~case["removed"] & np.any(case["final"] != initial, axis=1)
    masked, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"] | moved)
    assert masked["rim_soil_mass_kg"] == 0
    flying = case["final"].copy()
    flying[moved, 2] += .3
    metrics, _ = cylinder_fill(initial, flying, masses, config, case["removed"])
    assert metrics["rim_soil_mass_kg"] == pytest.approx(case["expected_rim_soil_mass_kg"])
    flying[moved, 2] += 10
    metrics, _ = cylinder_fill(initial, flying, masses, config, case["removed"])
    assert metrics["rim_soil_mass_kg"] == 0


def test_soil_from_below_cylinder_bottom_does_not_count_as_rim(scenes):
    config, initial, masses, cases = scenes
    case = cases["below_bottom_to_rim"]
    metrics, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"])
    moved = np.any(case["final"] != initial, axis=1) & ~case["removed"]
    assert moved.sum() == 20
    assert (initial[moved, 2] < metrics["target"]["bottom_z_m"]).all()
    assert metrics["rim_soil_mass_kg"] == 0


def test_initial_surface_sets_cylinder_and_only_fill_controls_pass(scenes):
    config, initial, masses, cases = scenes
    config = deepcopy(config)
    config["site"]["bed_height_m"] = .24  # Metadata cannot replace the actual initial surface.
    # Legacy disposal limits need not even be present for this metric.
    config["tolerances"] = {"cylinder_fill_fraction": .02}
    undug, _ = cylinder_fill(initial, initial, masses, config)
    assert undug["target"]["surface_z_m"] == pytest.approx(20*PARTICLE_SPACING_M, abs=.001)
    assert undug["cylinder_fill_fraction"] == pytest.approx(1., abs=.01)
    assert not undug["passed"]
    case = cases["short_hole"]
    measured, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"])
    config["tolerances"]["cylinder_fill_fraction"] = measured["cylinder_fill_fraction"]
    at_limit, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"])
    assert at_limit["passed"]


def test_score_uses_config_and_grows_with_fill_and_energy(scenes):
    config = deepcopy(scenes[0])
    config["search"].update(energy_reference_j=2000., cylinder_fill_penalty_weight=3.)
    score = cylinder_score(1000., .1, config)
    assert score == pytest.approx(.8)
    assert cylinder_score(2000., .1, config) > score
    assert cylinder_score(1000., .2, config) > score


def test_validate_cylinder_cli_writes_cpu_report(tmp_path):
    command = [sys.executable, "-m", "newton_demo.earth_hole.cli", "validate", "--check", "cylinder",
               "--config", str(CONFIG), "--output", str(tmp_path)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    report = json.loads((tmp_path/"cylinder_check.json").read_text())
    assert report["passed"] and all(report["checks"].values())
    deep_loose = next(row for row in report["scenarios"] if row["name"] == "loose_soil_deep_floor")
    assert deep_loose["floor_below_bottom_m"] == .09
    assert deep_loose["cylinder_fill_fraction"] == pytest.approx(deep_loose["expected_fill_fraction"], abs=.005)
    spacing = load_config(CONFIG.parent.parent/"earth_hole/pilot.json")["simulation"]["particle_spacing_m"]
    assert report["construction"]["particle_spacing_m"] == spacing
    assert len(report["offsets"]) == 120
    assert len(report["skipped_offsets"]) == 5
    assert [row["base_depth_m"] for row in report["measurement_floor"]] == [.05, .10, .15, .20, .25]
    assert all(row["clear_passed"] for row in report["offsets"])
    assert all(row["wall_at_radius_passed"] and row["wall_half_particle_clearance_passed"] for row in report["offsets"])
    assert all(not np.isclose(row["surface_z_m"]/.02, round(row["surface_z_m"]/.02)) for row in report["offsets"])
    # Keep the centre-cut numerical sensitivity visible instead of claiming
    # every particle-centre deletion constructs an empty cylinder.
    assert any(not row["center_cut_passed"] for row in report["offsets"])
