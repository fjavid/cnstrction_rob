import numpy as np
import pytest

from newton_demo.earth_articulated.config import merge
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.metrics import evaluate_hole, gap_cells, make_grid, occupancy, supported_surface
from newton_demo.earth_hole.synthetic import bed_particles, hole_mask, pile_positions, scenarios
from newton_demo.earth_hole.target import (coverage, ellipse_distance, footprint_area_perimeter, footprint_distance,
                                           make_target, region_weights)
from newton_demo.earth_hole.validation import SHAPE_CASES, validate_target

SPACING = 0.02


def test_footprints_match_analytic_area_and_reject_bad_targets():
    config = load_config()
    surface = config["site"]["bed_height_m"]
    for name, footprint in SHAPE_CASES.items():
        case = merge(config, {"target": {"footprint": footprint}})
        target = make_target(case, surface)
        weights = region_weights(make_grid(case), target)
        area = weights["bottom_footprint"].sum()*SPACING**2
        assert abs(area/footprint_area_perimeter(case["target"]["footprint"])[0]-1) < 0.01, name
        assert np.all(weights["required"] <= weights["allowed"]+1e-12), "C must lie inside A"
        centre = np.asarray(case["target"]["footprint"]["center_xy_m"])
        assert footprint_distance(centre, case["target"]["footprint"]) < 0 < footprint_distance(centre+5., case["target"]["footprint"])
    # Signed distance in metres: a 0.3 m round footprint, 0.05 m outside and at the centre.
    round_footprint = config["target"]["footprint"]
    centre = np.asarray(round_footprint["center_xy_m"])
    np.testing.assert_allclose(footprint_distance(centre+[.2, 0], round_footprint), .05)
    np.testing.assert_allclose(footprint_distance(centre, round_footprint), -.15)
    np.testing.assert_allclose(ellipse_distance(np.array([[.3, 0.], [0., .05]]), .2, .1), [.1, -.05], atol=1e-9)
    assert coverage(0., SPACING) == .5 and coverage(SPACING, SPACING) == 0 and coverage(-SPACING, SPACING) == 1
    # Rotation is counter-clockwise: the major axis of an ellipse turned by +0.5 rad points along (cos, sin).
    ellipse = SHAPE_CASES["ellipse"] | {"center_xy_m": [0., 0.]}
    assert footprint_distance(.19*np.array([np.cos(.5), np.sin(.5)]), ellipse) < 0
    assert footprint_distance(.19*np.array([np.cos(.5), -np.sin(.5)]), ellipse) > 0
    with pytest.raises(AssertionError, match="Empty removal volume"):
        make_target(merge(config, {"target": {"depth_m": 0.}}), surface)
    with pytest.raises(AssertionError, match="floor clearance"):
        make_target(merge(config, {"target": {"depth_m": .22}}), surface)
    with pytest.raises(AssertionError, match="overlaps"):
        make_target(merge(config, {"target": {"spoil": {"center_xy_m": [.1, .4]}}}), surface)
    with pytest.raises(AssertionError, match="leaves the site"):
        make_target(merge(config, {"target": {"footprint": {"center_xy_m": [.5, 0.]}}}), surface)


def test_occupancy_and_surface_on_filled_empty_and_partial_cells():
    config = load_config()
    density, top = config["site"]["bulk_density_kg_m3"], config["site"]["bed_height_m"]
    points, masses = bed_particles(config, SPACING)
    grid = make_grid(config, 0.025)  # Not aligned with the 20 mm particle lattice.
    ratio, outside = occupancy(points, masses, grid, density)
    analytic = np.clip((top-np.arange(grid["shape"][2])*.025)/.025, 0, 1)
    np.testing.assert_allclose(ratio, np.broadcast_to(analytic, ratio.shape), atol=1e-9)
    assert 0 < analytic[10] < 1 and abs(outside) < 1e-9
    np.testing.assert_allclose(ratio.sum()*.025**3*density, masses.sum())
    gap = gap_cells(masses, density, .025)
    surface, unsupported = supported_surface(ratio, grid, .5, gap)
    assert gap == 2 and np.abs(surface-top).max() < 1e-9 and unsupported == 0
    flying = np.vstack([points, [0., 0., top+.2]])
    lifted, unsupported = supported_surface(occupancy(flying, np.r_[masses, masses[0]], grid, density)[0], grid, .5, gap)
    np.testing.assert_array_equal(lifted, surface)
    np.testing.assert_allclose(unsupported, SPACING**3)
    # A one-cell void under the surface (real particle disorder) must not cut the soil stack short.
    holed = ratio.copy()
    holed[5, 5, 4] = .2
    np.testing.assert_array_equal(supported_surface(holed, grid, .5, gap)[0], surface)
    assert supported_surface(holed, grid, .5, 1)[0][5, 5] < top-.1


def test_scenarios_fail_for_the_right_reasons_and_mass_is_conserved():
    config = load_config()
    initial, masses, target, cases = scenarios(config, SPACING, np.random.default_rng(2))
    results = {}
    for case in cases:
        metrics, _ = evaluate_hole(initial, case["final"], masses, config, case.get("in_bucket"))
        results[case["name"]] = metrics
        reasons = set(metrics["failure_reasons"])
        assert set(case["must_fail"]) <= reasons and (reasons == set(case["must_fail"]) or not case["exact"]), case["name"]
        assert abs(metrics["ledger_residual_kg"]) < 1e-9
        np.testing.assert_allclose(metrics["required_volume_m3"], target["flat_surface_required_volume_m3"], rtol=0.01)
    filled, correct = results["filled"], results["correct_vertical_walls"]
    np.testing.assert_allclose(filled["missing_volume_m3"], filled["required_volume_m3"], rtol=1e-6)
    assert filled["excavation_net_loss_kg"] == 0 and filled["spoil_net_gain_kg"] == 0
    # Jittered particles under the hole floor reach up to 2 mm into C: a real particle-scale residual.
    assert correct["geometry_disposal_success"] and correct["missing_volume_m3"] < .02*correct["required_volume_m3"]
    np.testing.assert_allclose(correct["required_origin_delivered_fraction"], 1.)
    np.testing.assert_allclose(correct["spoil_net_gain_kg"], correct["excavation_net_loss_kg"])
    assert abs(correct["bottom_error_mean_m"]) < 0.002
    # Three different wall slopes inside the envelope all pass: no single profile is required.
    slopes = [results[name]["side_slope_mean_deg"] for name in ("correct_mid_slope", "correct_shallow_slope")]
    assert slopes[0] > slopes[1] + 10 and results["correct_shallow_slope"]["geometry_disposal_success"]
    compacted = results["compacted_not_removed"]
    assert compacted["spoil_net_gain_kg"] == 0 and compacted["compaction_volume_m3"] > .5*compacted["required_volume_m3"]
    # Heaping the spoil on the rim leaves a correct hole but delivers nothing: it must not pass.
    rim = results["spoil_heaped_on_rim"]
    assert rim["missing_volume_m3"] < .02*rim["required_volume_m3"] and not rim["geometry_disposal_success"]
    bucket = results["last_load_in_bucket"]
    assert bucket["mass_ledger_kg"]["required"]["bucket"] > 0
    # The same held load with no mask from the caller is found as airborne, not counted as delivered.
    held = results["held_over_spoil_no_mask"]
    assert held["airborne_mass_kg"] == pytest.approx(bucket["bucket_mass_kg"], rel=.05)
    assert held["required_origin_delivered_fraction"] < .7
    # The ledger against the grid: the mass that arrived in the spoil zone fills the measured pile.
    np.testing.assert_allclose(correct["spoil_net_gain_kg"],
        correct["spoil_pile_volume_m3"]*config["site"]["bulk_density_kg_m3"], rtol=.02)


def test_mirrored_rotation_and_a_wide_vertical_hole_fail():
    """A hole dug with the wrong rotation sign, or too wide at depth, is not the target."""
    config = merge(load_config(), {"target": {"footprint": SHAPE_CASES["ellipse"]}})
    initial, masses = bed_particles(config, SPACING, np.random.default_rng(2))
    surface = config["site"]["bed_height_m"]
    target = make_target(config, surface)
    mirrored = make_target(merge(config, {"target": {"footprint": {"rotation_rad": -.5}}}), surface)
    results = {}
    for name, removed in [("right", hole_mask(initial, target, margin=SPACING)),
                          ("mirrored", hole_mask(initial, mirrored, margin=SPACING)),
                          ("wide", hole_mask(initial, target, margin=.1))]:
        final = initial.copy()
        final[removed] = pile_positions(target["spoil"]["center_xy_m"], int(removed.sum()), SPACING, surface)
        results[name] = evaluate_hole(initial, final, masses, config)[0]
    assert results["right"]["geometry_disposal_success"]
    assert "remaining_required_material" in results["mirrored"]["failure_reasons"]
    assert results["mirrored"]["bottom_coverage_fraction"] < .9
    # The envelope is 30 mm wide at the bottom: 100 mm of extra width at full depth is over-excavation.
    assert results["wide"]["failure_reasons"] == ["over_excavation"]


def test_validate_target_command_writes_passing_report(tmp_path):
    result = validate_target(load_config(), tmp_path)
    assert result["passed"], result["checks"]
    assert (tmp_path/"target_validation.json").exists() and (tmp_path/"scenarios.png").stat().st_size > 10000


def test_particle_noise_in_an_undug_bed_reads_as_no_change():
    """1 mm of random particle motion must not look like digging, dumping or compaction."""
    config = load_config()
    initial, masses = bed_particles(config, SPACING, np.random.default_rng(2))
    shaken = initial+np.random.default_rng(3).normal(0, .001, initial.shape)
    metrics, _ = evaluate_hole(initial, shaken, masses, config)
    required = metrics["required_volume_m3"]
    assert metrics["over_excavation_volume_m3"] == 0 and metrics["raised_outside_spoil_volume_m3"] == 0
    assert abs(metrics["compaction_volume_m3"]) < .01*required
    assert abs(metrics["other_ground_net_gain_kg"]) < .01*metrics["required_mass_kg"]
    assert set(metrics["failure_reasons"]) == {"remaining_required_material", "bottom_coverage"}


def test_loose_soil_above_the_measured_surface_is_not_read_as_compaction():
    """A dug hole whose rim soil was loosened upward has bulked, not compacted; pressing soil down still counts."""
    from newton_demo.earth_hole.synthetic import bed_particles, hole_mask, pile_positions
    from newton_demo.earth_hole.target import footprint_distance, make_target
    config = load_config()
    spacing = .02
    initial, masses = bed_particles(config, spacing)
    surface = config["site"]["floor_z_m"]+config["site"]["bed_height_m"]
    target = make_target(config, surface)
    removed = hole_mask(initial, target, margin=spacing)
    final = initial.copy()
    final[removed] = pile_positions(target["spoil"]["center_xy_m"], int(removed.sum()), spacing, surface)
    # Every second particle of the top layer around the hole is lifted by 1.5 spacings: a loose crust.
    rim = (~removed & (footprint_distance(initial[:, :2], target["footprint"]) <= target["top_margin_m"])
           & (initial[:, 2] > surface-spacing))
    lifted = np.flatnonzero(rim)[::2]
    final[lifted] += [0, 0, 1.5*spacing]
    loose, _ = evaluate_hole(initial, final, masses, config)
    assert loose["excavation_column_mass_above_surface_kg"]["final"] > .9*masses[lifted].sum()
    assert loose["compaction_volume_m3"] <= 0 and "compaction" not in loose["failure_reasons"]
    # The same mass pressed into the soil below instead of lifted is compaction.
    pressed = final.copy()
    pressed[lifted] -= [0, 0, 2.5*spacing]
    dense, _ = evaluate_hole(initial, pressed, masses, config)
    assert dense["compaction_volume_m3"] > .5*masses[lifted].sum()/config["site"]["bulk_density_kg_m3"]


def test_soil_left_in_the_ring_around_the_hole_counts_as_misplaced():
    """Side slopes may form inside the allowed top footprint, but soil dumped there is not disposal."""
    from newton_demo.earth_hole.synthetic import bed_particles, hole_mask, pile_positions
    from newton_demo.earth_hole.target import make_target
    config = load_config()
    spacing = .02
    initial, masses = bed_particles(config, spacing)
    surface = config["site"]["floor_z_m"]+config["site"]["bed_height_m"]
    target = make_target(config, surface)
    removed = hole_mask(initial, target, margin=spacing)
    centre = np.asarray(target["footprint"]["center_xy_m"])
    ring = centre+[.5*target["footprint"]["size_m"][0]+.1, 0.]        # inside the allowed top footprint
    final = initial.copy()
    part = np.flatnonzero(removed)[::4]
    rest = np.setdiff1d(np.flatnonzero(removed), part)
    final[part] = pile_positions(ring, len(part), spacing, surface)
    final[rest] = pile_positions(target["spoil"]["center_xy_m"], len(rest), spacing, surface)
    metrics, _ = evaluate_hole(initial, final, masses, config)
    # The same hole with all of its soil in the spoil zone: the dug slopes leave the ring lighter.
    clean = initial.copy()
    clean[removed] = pile_positions(target["spoil"]["center_xy_m"], int(removed.sum()), spacing, surface)
    reference, _ = evaluate_hole(initial, clean, masses, config)
    piled = masses[part].sum()
    assert reference["required_origin_in_ring_kg"] < .02*piled and "material_outside_spoil_zone" not in reference["failure_reasons"]
    # Soil of C left beside the hole counts even though the dug slopes leave the ring lighter on balance.
    from_required = masses[np.intersect1d(part, np.flatnonzero(hole_mask(initial, target)))].sum()
    assert metrics["required_origin_in_ring_kg"] > .8*from_required
    assert metrics["limits"]["material_outside_spoil_zone"]["value"] > .8*from_required
    assert "material_outside_spoil_zone" in metrics["failure_reasons"]


def test_loose_soil_left_in_the_hole_counts_as_missing():
    """A hole refilled with a loose layer must not read as dug, whatever the supported surface says."""
    from newton_demo.earth_hole.synthetic import bed_particles, hole_mask, pile_positions
    from newton_demo.earth_hole.target import make_target
    config = load_config()
    spacing = .02
    initial, masses = bed_particles(config, spacing)
    surface = config["site"]["floor_z_m"]+config["site"]["bed_height_m"]
    target = make_target(config, surface)
    removed = np.flatnonzero(hole_mask(initial, target, margin=spacing))
    final = initial.copy()
    final[removed] = pile_positions(target["spoil"]["center_xy_m"], len(removed), spacing, surface)
    clean, _ = evaluate_hole(initial, final, masses, config)
    # Every third removed particle back in its place, spread loosely at a third of the bed density.
    back = removed[::3]
    final[back] = initial[back]
    loose, _ = evaluate_hole(initial, final, masses, config)
    assert loose["missing_volume_occupied_m3"] > clean["missing_volume_m3"]+.2*masses[back].sum()/config["site"]["bulk_density_kg_m3"]
    assert loose["missing_volume_m3"] >= loose["missing_volume_occupied_m3"]
