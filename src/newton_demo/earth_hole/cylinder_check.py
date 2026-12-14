"""CPU particle scenes and the grid-offset check for the cylinder-fit rule."""

from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np

from newton_demo.common import write_json
from .metrics import cylinder_fill, cylinder_score
from .synthetic import bed_particles, hole_mask, pile_positions
from .target import footprint_distance

# Inherited by configs/earth_hole/pilot.json from single_cycle.json.
PARTICLE_SPACING_M = .0133333
SEED = 2


def cylinder_scenarios(config):
    """Hand-placed soil, with known fill, removed mass and origin-tracked rim mass."""
    bed_config = deepcopy(config)
    bed_config["site"]["bed_height_m"] = round(config["site"]["bed_height_m"]/PARTICLE_SPACING_M)*PARTICLE_SPACING_M
    initial, masses = bed_particles(bed_config, PARTICLE_SPACING_M, np.random.default_rng(SEED))
    target = cylinder_fill(initial, initial, masses, config)[0]["target"]
    cases = []

    def dig(name, passed, **shape):
        removed = hole_mask(initial, target, margin=PARTICLE_SPACING_M, **shape)
        final = initial.copy()
        final[removed, 2] += 10
        case = {"name": name, "final": final, "removed": removed, "expected_passed": passed}
        cases.append(case)
        return case

    # The horizontal margin follows synthetic.scenarios. Half a particle of
    # extra depth removes every cube that touches the bottom, not just centres
    # above it. Report centre-only cuts separately; they are not always clear.
    clear = dig("clear_cylinder", True, extra_depth=.5*PARTICLE_SPACING_M)
    dig("wide_deep_cone", True, run_per_rise=1.5, extra_depth=.04)
    short = dig("short_hole", False, extra_depth=-.02)
    # The cut keeps whole layers. Use their unjittered top for the hand value,
    # rather than assuming the particle-centre threshold is the soil surface.
    floor = config["site"]["floor_z_m"]
    layers = np.floor((target["bottom_z_m"]+.02-floor)/PARTICLE_SPACING_M+.5)
    short["expected_floor_z_m"] = float(floor+layers*PARTICLE_SPACING_M)
    short["expected_fill_fraction"] = (short["expected_floor_z_m"]-target["bottom_z_m"])/target["depth_m"]
    short["fill_fraction_resolution"] = .005

    origin = hole_mask(initial, target)
    loose = deepcopy(clear)
    loose.update(name="loose_soil", expected_passed=False)
    # Sparse returned soil above a shallow floor.
    back = np.flatnonzero(origin & (initial[:, 2] <= target["bottom_z_m"]+3*PARTICLE_SPACING_M))[::3]
    loose["final"][back] = initial[back]
    loose["removed"][back] = False
    loose["returned_soil_mass_kg"] = float(masses[back].sum())
    cases.append(loose)

    deep_loose = dig("loose_soil_deep_floor", False, extra_depth=.09)
    # Keep sparse soil from the deep floor to 40 mm above the cylinder bottom.
    # Stay away from the round edge so the clipped cube volumes give a hand value.
    slab = np.flatnonzero(deep_loose["removed"] & (initial[:, 2] <= target["bottom_z_m"]+.04)
                         & (footprint_distance(initial[:, :2], target["footprint"]) < -2*config["metric"]["grid_spacing_m"]))
    back = slab[np.random.default_rng(7).random(len(slab)) < .25]
    deep_loose["final"][back] = initial[back]
    deep_loose["removed"][back] = False
    height = np.maximum(np.minimum(initial[back, 2]+.5*PARTICLE_SPACING_M, target["surface_z_m"])
                        - np.maximum(initial[back, 2]-.5*PARTICLE_SPACING_M, target["bottom_z_m"]), 0)
    volume = np.pi*(.5*target["footprint"]["size_m"][0])**2*target["depth_m"]
    deep_loose.update(floor_below_bottom_m=.09, retained_slab_fraction=.25,
                      expected_fill_fraction=float(height.sum()*PARTICLE_SPACING_M**2/volume),
                      fill_fraction_resolution=.005)

    # Same removal mask, one excluded particle left at its old location. Its
    # later 10 m parking shift must change neither terrain nor reported mass.
    unparked = deepcopy(clear)
    unparked["name"] = "one_removed_particle_unparked"
    particle = np.flatnonzero(clear["removed"])[0]
    unparked["final"][particle] = initial[particle]
    cases.append(unparked)

    rim = deepcopy(clear)
    rim["name"] = "rim_soil"
    moved = np.flatnonzero(origin)[:20]
    centre = np.asarray(target["footprint"]["center_xy_m"])+[.3, 0.]
    rim["final"][moved] = pile_positions(centre, len(moved), PARTICLE_SPACING_M, target["surface_z_m"])
    rim["removed"][moved] = False
    rim["expected_rim_soil_mass_kg"] = float(masses[moved].sum())
    cases.append(rim)

    below = deepcopy(clear)
    below["name"] = "below_bottom_to_rim"
    moved = np.flatnonzero((footprint_distance(initial[:, :2], target["footprint"]) < 0)
                           & (initial[:, 2] < target["bottom_z_m"]))[:20]
    below["final"][moved] = pile_positions(centre, len(moved), PARTICLE_SPACING_M, target["surface_z_m"])
    below["removed"][moved] = False
    below["expected_rim_soil_mass_kg"] = 0.
    cases.append(below)
    return initial, masses, cases


def cube_cut(points, target, radial_clearance, bottom_clearance):
    """Remove every cube reaching into the cylinder grown by these clearances."""
    half = .5*PARTICLE_SPACING_M
    footprint = target["footprint"]
    nearest = np.maximum(np.abs(points[:, :2]-footprint["center_xy_m"])-half, 0)
    touches_wall = np.linalg.norm(nearest, axis=1) < .5*footprint["size_m"][0]+radial_clearance
    above_floor = points[:, 2]+half > target["bottom_z_m"]-bottom_clearance
    return touches_wall & above_floor


def validate_cylinder(config, output):
    """Write particle scenes and depth/offset sweeps, separating round-edge error."""
    initial, masses, cases = cylinder_scenarios(config)
    rows = []
    for case in cases:
        metrics, _ = cylinder_fill(initial, case["final"], masses, config, case["removed"])
        expected = {key: value for key, value in case.items() if key not in ("final", "removed")}
        rows.append({**expected, **metrics, "as_expected": metrics["passed"] == case["expected_passed"]})
    by_name = {row["name"]: row for row in rows}
    offsets = []
    dx = config["metric"]["grid_spacing_m"]
    skipped = []
    depths = (.05, .10, .15, .20, .25)
    for base_depth in depths:
        for xy_offset in np.linspace(0, dx, 5):
            shifted = deepcopy(config)
            shifted["target"]["footprint"]["center_xy_m"] = (
                np.asarray(config["target"]["footprint"]["center_xy_m"])+xy_offset).tolist()
            # Read the initial surface once per centre using the default depth.
            target = cylinder_fill(initial, initial, masses, shifted)[0]["target"]
            for depth_offset in np.linspace(0, dx, 5):
                depth = float(base_depth+depth_offset)
                row = {"base_depth_m": base_depth, "depth_m": depth,
                       "center_offset_xy_m": [float(xy_offset)]*2, "depth_offset_m": float(depth_offset),
                       "surface_z_m": target["surface_z_m"], "bottom_z_m": target["surface_z_m"]-depth}
                if row["bottom_z_m"] < config["site"]["floor_z_m"]:
                    skipped.append({**row, "reason": "Cylinder bottom is below the bed floor."})
                    continue
                shifted["target"]["depth_m"] = depth
                target.update(depth_m=depth, bottom_z_m=row["bottom_z_m"])
                cuts = {
                    "clear": hole_mask(initial, target, margin=PARTICLE_SPACING_M, extra_depth=.5*PARTICLE_SPACING_M),
                    "center_cut": hole_mask(initial, target, margin=PARTICLE_SPACING_M),
                    "wall_at_radius": cube_cut(initial, target, 0., .04),
                    "wall_half_particle_clearance": cube_cut(initial, target, .5*PARTICLE_SPACING_M, .04),
                }
                for name, removed in cuts.items():
                    final = initial.copy()
                    final[removed, 2] += 10
                    metrics, _ = cylinder_fill(initial, final, masses, shifted, removed)
                    row[f"{name}_fill_fraction"] = metrics["cylinder_fill_fraction"]
                    row[f"{name}_passed"] = metrics["passed"]
                offsets.append(row)

    measurement_floor = []
    for depth in depths:
        measured = [row for row in offsets if row["base_depth_m"] == depth]
        summary = {"base_depth_m": depth, "offset_count": len(measured),
                   "depth_range_m": [min(row["depth_m"] for row in measured), max(row["depth_m"] for row in measured)]}
        for name in ("clear", "wall_at_radius", "wall_half_particle_clearance", "center_cut"):
            values = [row[f"{name}_fill_fraction"] for row in measured]
            summary[f"{name}_fill_fraction_range"] = [min(values), max(values)]
        measurement_floor.append(summary)

    clear, loose, short, rim = [by_name[name] for name in ("clear_cylinder", "loose_soil", "short_hole", "rim_soil")]
    deep_loose = by_name["loose_soil_deep_floor"]
    score = cylinder_score(5000., .1, config)
    checks = {
        "clear_cylinder_passes_all_offsets": all(row["clear_passed"] for row in offsets),
        "empty_edge_cases_pass_all_offsets": all(row["wall_at_radius_passed"] and row["wall_half_particle_clearance_passed"] for row in offsets),
        "scenario_outcomes": all(row["as_expected"] for row in rows),
        "extra_excavation_reported": by_name["wide_deep_cone"]["extra_excavation_volume_m3"] > clear["extra_excavation_volume_m3"] > 0,
        "known_shortfall": abs(short["cylinder_fill_fraction"]-short["expected_fill_fraction"]) <= short["fill_fraction_resolution"],
        "loose_soil_counted": loose["filled_volume_occupied_m3"] > loose["filled_volume_below_surface_m3"] > clear["filled_volume_m3"],
        "deep_loose_soil_counted": abs(deep_loose["cylinder_fill_fraction"]-deep_loose["expected_fill_fraction"]) <= deep_loose["fill_fraction_resolution"],
        "removed_particle_parking_ignored": all(clear[key] == by_name["one_removed_particle_unparked"][key]
                                                for key in clear if key not in ("name",)),
        "known_rim_mass": bool(np.isclose(rim["rim_soil_mass_kg"], rim["expected_rim_soil_mass_kg"])),
        "loose_soil_inside_hole_is_not_rim": loose["rim_soil_mass_kg"] == 0,
        "soil_from_below_bottom_is_not_rim": by_name["below_bottom_to_rim"]["rim_soil_mass_kg"] == 0,
        "score_grows_with_fill_and_energy": cylinder_score(5000., .2, config) > score and cylinder_score(10000., .1, config) > score,
    }
    source = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ("cylinder_check.py", "metrics.py", "synthetic.py", "target.py")}
    result = {
        "check": "cylinder", "passed": all(checks.values()), "checks": checks,
        "scope": "Synthetic particle scenes only. No simulation or GPU. Energy in the score is a quasi-static estimate, not measured consumption.",
        "construction": {"particle_spacing_m": PARTICLE_SPACING_M, "jitter_fraction": .1, "seed": SEED,
                         "particle_spacing_source": "configs/earth_hole/pilot.json (inherited from single_cycle.json)",
                         "bed_layers": round(config["site"]["bed_height_m"]/PARTICLE_SPACING_M),
                         "nominal_bed_surface_z_m": config["site"]["floor_z_m"]+round(config["site"]["bed_height_m"]/PARTICLE_SPACING_M)*PARTICLE_SPACING_M,
                         "radial_clearance_m": PARTICLE_SPACING_M, "clear_bottom_clearance_m": .5*PARTICLE_SPACING_M,
                         "edge_wall_clearances_m": [0., .5*PARTICLE_SPACING_M], "edge_bottom_clearance_m": .04,
                         "note": "The bed height is rounded to whole particle layers, so its surface is off the metric grid. Clear cuts and both cube-extent wall cuts have zero true fill. Their residual readings measure the grid error, mainly mixing soil across the round edge. Wall cuts remove all cubes touching the stated radius and clear the bottom by 40 mm or to the bed floor. Centre-only cuts can leave real soil across the bottom and are diagnostic, not a measurement floor."},
        "measurement_floor": measurement_floor, "offsets": offsets, "skipped_offsets": skipped,
        "scenarios": rows, "config": config, "source_sha256": source,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"cylinder_check.json", result)
    return result
