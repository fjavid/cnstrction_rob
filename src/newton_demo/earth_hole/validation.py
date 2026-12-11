"""`validate --check target`: hole metrics against synthetic scenes with known answers."""

import hashlib
from pathlib import Path

import numpy as np

from newton_demo.common import provenance, write_json
from newton_demo.earth_articulated.config import merge
from newton_demo.common import ROOT
from .metrics import evaluate_hole, gap_cells, make_grid, occupancy, supported_surface
from .synthetic import bed_particles, hole_mask, scenarios
from .target import ellipse_distance, footprint_distance, local_xy, make_target, region_weights

PARTICLE_SPACING_M = 0.02   # Nominal study particles: 40 mm MPM cells, 8 particles per cell.
METRIC_SPACINGS_M = (0.04, 0.02, 0.01)
# Acceptance limits for the measurement itself, declared before running it.
LIMITS = {
    "footprint_area_relative_error": 0.01,      # at the default 20 mm metric grid
    "required_volume_relative_error": 0.01,     # grid quadrature of C against area*depth
    "lattice_fraction_abs_error": 1e-9,         # cube kernel on an undeformed lattice is exact
    "surface_error_cells": 1e-9,                # a sharp interface in dense soil is located exactly
    "noise_floor_fraction_of_required": 0.01,   # false signal from 1 mm particle noise; tolerances are 0.05 to 0.1
    "ledger_residual_kg": 1e-9,
    "false_gap_column_fraction": 0.001,         # real settled bed: columns cut short by particle-scale voids
    "ellipse_distance_abs_error_m": 1e-5,
}
SHAPE_CASES = {
    "round": {"shape": "round", "size_m": [0.3, 0.3], "rotation_rad": 0.0, "corner_radius_m": 0.0},
    "ellipse": {"shape": "ellipse", "size_m": [0.4, 0.26], "rotation_rad": 0.5, "corner_radius_m": 0.0},
    "rounded_rectangle": {"shape": "rounded_rectangle", "size_m": [0.42, 0.26], "rotation_rad": -0.4, "corner_radius_m": 0.06},
}
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def shape_checks(config):
    """Analytic footprint area and required volume against the metric grid and the particles."""
    rows = []
    for name, footprint in SHAPE_CASES.items():
        case = merge(config, {"target": {"footprint": footprint}})
        points, masses = bed_particles(case, PARTICLE_SPACING_M)
        surface = case["site"]["floor_z_m"]+case["site"]["bed_height_m"]
        target = make_target(case, surface)
        inside = hole_mask(points, target)
        for spacing in METRIC_SPACINGS_M:
            grid = make_grid(case, spacing)
            weights = region_weights(grid, target)
            fraction = occupancy(points, masses, grid, case["site"]["bulk_density_kg_m3"])[0]
            rows.append({"shape": name, "metric_spacing_m": spacing,
                         "analytic_area_m2": target["footprint_area_m2"],
                         "grid_area_m2": float(weights["bottom_footprint"].sum()*spacing**2),
                         "analytic_required_volume_m3": target["flat_surface_required_volume_m3"],
                         "grid_required_volume_m3": float((weights["required"]*fraction).sum()*spacing**3),
                         "particle_count_volume_m3": float(inside.sum()*PARTICLE_SPACING_M**3)})
            row = rows[-1]
            row["area_relative_error"] = row["grid_area_m2"]/row["analytic_area_m2"]-1
            row["volume_relative_error"] = row["grid_required_volume_m3"]/row["analytic_required_volume_m3"]-1
    # Ellipse distance against a dense boundary search (coarse pass, then a fine local window).
    samples = np.random.default_rng(0).uniform(-.4, .4, (500, 2))
    theta = np.linspace(0, 2*np.pi, 200001)
    boundary = np.column_stack([.2*np.cos(theta), .13*np.sin(theta)])
    coarse = boundary[::20]
    near = 20*np.hypot(samples[:, None, 0]-coarse[None, :, 0], samples[:, None, 1]-coarse[None, :, 1]).argmin(axis=1)
    window = np.clip(near[:, None]+np.arange(-30, 31)[None], 0, len(boundary)-1)
    brute = np.hypot(samples[:, None, 0]-boundary[window, 0], samples[:, None, 1]-boundary[window, 1]).min(axis=1)
    ellipse_error = float(np.abs(np.abs(ellipse_distance(samples, .2, .13))-brute).max())
    return rows, ellipse_error


def kernel_checks(config):
    """Occupied fraction and surface on filled, empty and partly filled cells."""
    density, site = config["site"]["bulk_density_kg_m3"], config["site"]
    top = site["floor_z_m"]+site["bed_height_m"]
    lattice, masses = bed_particles(config, PARTICLE_SPACING_M)
    jittered, _ = bed_particles(config, PARTICLE_SPACING_M, np.random.default_rng(1))
    cells = []
    for spacing in (0.04, 0.025, 0.02, 0.01):
        grid = make_grid(config, spacing)
        z_low = grid["lo"][2]+np.arange(grid["shape"][2])*spacing
        analytic = np.clip((top-z_low)/spacing, 0, 1)
        ratio, outside = occupancy(lattice, masses, grid, density)
        noisy = occupancy(jittered, masses, grid, density)[0]
        full = analytic == 1
        cells.append({"metric_spacing_m": spacing, "partly_filled_layers": int(((analytic > 0) & (analytic < 1)).sum()),
                      "lattice_max_abs_error": float(np.abs(ratio-analytic).max()), "lattice_mass_outside_grid_kg": outside,
                      "jittered_full_cell_ratio_std": float(noisy[:, :, full].std()),
                      "jittered_full_cell_ratio_max": float(noisy[:, :, full].max()),
                      "jittered_clip_bias": float(np.clip(noisy[:, :, full], 0, 1).mean()-1),
                      "analytic_layer_fraction": analytic.tolist(), "lattice_layer_fraction": ratio.mean(axis=(0, 1)).tolist()})
    # Sharp dense interface swept across three cell heights: surface error in cell heights.
    spacing, layers = 0.02, 12
    heights = np.linspace(.1, .16, 601)
    z_low = np.arange(layers)*spacing
    column = np.clip((heights[:, None]-z_low[None])/spacing, 0, 1)[:, None, :]
    grid = {"lo": np.zeros(3), "spacing": spacing, "shape": (len(heights), 1, layers)}
    surface, _ = supported_surface(column, grid, config["metric"]["occupancy_threshold"])
    sweep = {"true_height_m": heights.tolist(), "error_cells": ((surface[:, 0]-heights)/spacing).tolist()}
    # One particle hovering 0.2 m above the bed must not move the surface.
    grid = make_grid(config)
    flying = np.vstack([lattice, [lattice[:, 0].mean(), lattice[:, 1].mean(), top+.2]])
    flying_masses = np.r_[masses, masses[0]]
    gap = gap_cells(masses, density, grid["spacing"])
    base, _ = supported_surface(np.clip(occupancy(lattice, masses, grid, density)[0], 0, 1), grid, .5, gap)
    lifted, unsupported = supported_surface(np.clip(occupancy(flying, flying_masses, grid, density)[0], 0, 1), grid, .5, gap)
    flying_result = {"surface_max_change_m": float(np.abs(lifted-base).max()), "unsupported_volume_m3": unsupported,
                     "particle_volume_m3": PARTICLE_SPACING_M**3, "bed_surface_error_m": float(np.abs(base-top).max())}
    return cells, sweep, flying_result


def real_particle_check(density):
    """Surface rule on real, disordered MPM particles from a preserved articulated run, if present.

    The settled bed of that run has no flying soil, so any column whose soil
    stack ends two or more cells below its highest occupied cell is a false
    gap made by particle-scale voids. No new physics is run.
    """
    path = ROOT/"results/earth_articulated_corrected/baseline/trajectory.npz"
    if not path.exists():
        return {"status": "skipped", "reason": f"{path.relative_to(ROOT)} is a local artifact that is not in this checkout"}
    data = np.load(path)
    times = data["snapshot_times"]
    settled, final = [data["particle_snapshots"][index].astype(float) for index in (np.searchsorted(times, .6), -1)]
    masses = data["particle_masses"][0].astype(float)
    far = (np.abs(settled[:, 1]) > .2) | (settled[:, 0] > .38)  # Away from the bucket path of that run.
    moved = np.linalg.norm(final-settled, axis=1)[far]
    rows = []
    for spacing in (0.02, 0.01):
        grid = {"lo": np.array([-.6, -.4, 0.]), "spacing": spacing, "shape": tuple(round(v/spacing) for v in (1.2, .8, .8))}
        ratio = occupancy(settled, masses, grid, density)[0]
        occupied = ratio >= .5
        highest = np.where(occupied.any(axis=2), ratio.shape[2]-1-occupied[:, :, ::-1].argmax(axis=2), -1)
        columns = highest >= round(.1/spacing)
        row = {"metric_spacing_m": spacing, "cell_ratio_std_below_surface": float(ratio[:, :, :round(.1/spacing)][columns].std())}
        for name, gap in [("single_cell_rule", 1), ("two_particle_gap_rule", gap_cells(masses, density, spacing))]:
            cells = np.pad(np.clip(ratio, 0, 1) < .5, ((0, 0), (0, 0), (0, gap-1)), constant_values=True)
            ends = np.all([cells[:, :, shift:shift+ratio.shape[2]] for shift in range(gap)], axis=0)
            row[f"false_gap_column_fraction_{name}"] = float(((highest-ends.argmax(axis=2)) >= 2)[columns].mean())
        rows.append(row)
    return {"status": "measured", "source": str(path.relative_to(ROOT)), "particle_side_m": float(np.cbrt(masses[0]/density)),
            "far_field_displacement_during_dig_m": {"median": float(np.median(moved)), "p99": float(np.percentile(moved, 99))},
            "settled_bed": rows}


def run_scenarios(config):
    initial, masses, _, cases = scenarios(config, PARTICLE_SPACING_M, np.random.default_rng(2))
    rows, views = [], []
    for case in cases:
        metrics, fields = evaluate_hole(initial, case["final"], masses, config, case.get("in_bucket"))
        reasons = metrics["failure_reasons"]
        as_expected = set(case["must_fail"]) <= set(reasons) and (not case["exact"] or set(reasons) == set(case["must_fail"]))
        rows.append({"name": case["name"], "expected_reasons": case["must_fail"], "as_expected": bool(as_expected), **metrics})
        views.append((case["name"], metrics, fields))
    refinement = []
    by_name = {case["name"]: case for case in cases}
    for name in ("filled", "correct_mid_slope", "too_wide"):
        for spacing in METRIC_SPACINGS_M:
            metrics, _ = evaluate_hole(initial, by_name[name]["final"], masses, config, spacing=spacing)
            refinement.append({"name": name, **{key: metrics[key] for key in [
                "metric_grid_spacing_m", "required_volume_m3", "missing_volume_m3", "over_excavation_volume_m3",
                "compaction_volume_m3", "bottom_error_mean_m", "bottom_coverage_fraction", "failure_reasons"]}})
    # False signal when every particle moves by 1 mm of noise and nothing was dug.
    shaken = initial+np.random.default_rng(3).normal(0, .001, initial.shape)
    metrics, _ = evaluate_hole(initial, shaken, masses, config)
    noise = {"displacement_std_m": .001, "maximum_surface_change_m": metrics["maximum_surface_change_m"],
             "surface_change_dead_band_m": metrics["surface_change_dead_band_m"],
             "fraction_of_required": {
                 "over_excavation": metrics["over_excavation_volume_m3"]/metrics["required_volume_m3"],
                 "ground_raised_on_protected_ground": metrics["protected_raised_volume_m3"]/metrics["required_volume_m3"],
                 "ground_raised_outside_spoil_zone": metrics["raised_outside_spoil_volume_m3"]/metrics["required_volume_m3"],
                 "compaction": abs(metrics["compaction_volume_m3"])/metrics["required_volume_m3"],
                 "other_ground_net_gain": abs(metrics["other_ground_net_gain_kg"])/metrics["required_mass_kg"],
                 "spoil_net_gain": abs(metrics["spoil_net_gain_kg"])/metrics["required_mass_kg"]}}
    return rows, refinement, noise, views


def sensitivity_checks(config):
    """Where the false-signal check stops holding: rougher beds, larger noise and uniform settlement.

    Reported, not gated. These decide how the dead band, the stack rule and the
    compaction tolerance must be set from real settled particles before they are frozen.
    """
    rows = []
    for jitter, noise in [(.1, .001), (.2, .001), (.3, .001), (.1, .003)]:
        initial, masses = bed_particles(config, PARTICLE_SPACING_M, np.random.default_rng(2), jitter)
        shaken = initial+np.random.default_rng(3).normal(0, noise, initial.shape)
        metrics, _ = evaluate_hole(initial, shaken, masses, config)
        rows.append({"case": "undug bed, random motion", "lattice_jitter_fraction": jitter, "motion_m": noise})
        rows[-1].update(maximum_surface_change_m=metrics["maximum_surface_change_m"],
            over_excavation_fraction=metrics["over_excavation_volume_m3"]/metrics["required_volume_m3"],
            raised_ground_fraction=metrics["raised_outside_spoil_volume_m3"]/metrics["required_volume_m3"],
            compaction_fraction=metrics["compaction_volume_m3"]/metrics["required_volume_m3"],
            unexpected_reasons=sorted(set(metrics["failure_reasons"])-{"remaining_required_material", "bottom_coverage"}))
    initial, masses, target, cases = scenarios(config, PARTICLE_SPACING_M, np.random.default_rng(2))
    correct = next(case["final"] for case in cases if case["name"] == "correct_mid_slope")
    kept = np.all(correct == initial, axis=1)
    for settlement in (.001, .002):
        final = correct.copy()
        final[kept, 2] *= 1-settlement/config["site"]["bed_height_m"]
        metrics, _ = evaluate_hole(initial, final, masses, config)
        rows.append({"case": "correct hole, retained bed settles uniformly", "motion_m": settlement,
            "maximum_surface_change_m": metrics["maximum_surface_change_m"],
            "over_excavation_fraction": metrics["over_excavation_volume_m3"]/metrics["required_volume_m3"],
            "compaction_fraction": metrics["compaction_volume_m3"]/metrics["required_volume_m3"],
            "unexpected_reasons": metrics["failure_reasons"]})
    return rows


def outline(axis, footprint, margin, style, x, y):
    plan = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    axis.contour(x, y, (footprint_distance(plan, footprint)-margin).T, levels=[0], colors=INK, linewidths=1.2, linestyles=style)


def plot_scenarios(views, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    change_map = LinearSegmentedColormap.from_list("lowered_raised", ["#1757ac", "#efefef", "#dc3c3d"])
    figure, axes = plt.subplots(6, 4, figsize=(17, 23), constrained_layout=True)
    for axis in axes.ravel()[2*len(views):]:
        axis.set_visible(False)
    for (name, metrics, fields), pair in zip(views, axes.reshape(-1, 2)):
        target, weights = metrics["target"], fields["weights"]
        x, y = weights["x"], weights["y"]
        change = fields["final_surface"]-fields["initial_surface"]
        image = pair[0].pcolormesh(x, y, change.T, cmap=change_map, vmin=-.15, vmax=.15, shading="nearest")
        outline(pair[0], target["footprint"], 0., "solid", x, y)
        outline(pair[0], target["footprint"], target["top_margin_m"], "dashed", x, y)
        outline(pair[0], target["spoil"], 0., "dotted", x, y)
        verdict = "passes" if metrics["geometry_disposal_success"] else "fails: "+", ".join(metrics["failure_reasons"])
        pair[0].set_title(f"{name}\n{verdict}", fontsize=9, color=INK, loc="left")
        pair[0].set_aspect("equal")
        pair[0].set_xlabel("x [m]"); pair[0].set_ylabel("y [m]")
        row = np.argmin(np.abs(y-target["footprint"]["center_xy_m"][1]))
        pair[1].plot(x, fields["initial_surface"][:, row], color=MUTED, linewidth=1, label="initial surface")
        pair[1].plot(x, fields["final_surface"][:, row], color=BLUE, linewidth=2, label="final surface")
        inside = weights["distance"][:, row] <= 0
        pair[1].fill_between(x, target["bottom_z_m"], target["surface_z_m"], where=inside, color=ORANGE, alpha=.25,
                             linewidth=0, label="required removal C")
        z = np.linspace(target["lowest_allowed_z_m"], target["surface_z_m"], 50)
        margin = target["bottom_margin_m"]+(target["top_margin_m"]-target["bottom_margin_m"])*np.clip(
            (z-target["bottom_z_m"])/target["depth_m"], 0, 1)
        edges = x[inside][[0, -1]] if inside.any() else np.array([np.nan, np.nan])
        pair[1].plot(np.r_[edges[0]-margin, (edges[1]+margin)[::-1]], np.r_[z, z[::-1]], color=INK, linewidth=1.2,
                     linestyle="dashed", label="allowed envelope A")
        pair[1].set_xlabel("x [m] through the hole centre"); pair[1].set_ylabel("elevation [m]")
        pair[1].set_ylim(0, .5); pair[1].grid(color="#e5e5e5", linewidth=.6)
    axes[0, 1].legend(fontsize=8, frameon=False, loc="upper left")
    bar = figure.colorbar(image, ax=axes[:, [0, 2]], shrink=.4, location="bottom", pad=.01)
    bar.set_label("surface change [m] (blue lowered, red raised). Solid: bottom footprint, dashed: allowed top footprint, dotted: spoil zone")
    figure.suptitle("Synthetic end states (hand-placed particles, no physics) scored by the hole metrics", color=INK)
    figure.savefig(output/"scenarios.png", dpi=110)
    plt.close(figure)


def plot_measurement(shapes, cells, sweep, refinement, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 4, figsize=(18, 4.4), constrained_layout=True)
    for (name, _), colour in zip(SHAPE_CASES.items(), [BLUE, ORANGE, AQUA]):
        rows = [row for row in shapes if row["shape"] == name]
        axes[0].plot([1000*row["metric_spacing_m"] for row in rows], [100*row["volume_relative_error"] for row in rows],
                     color=colour, linewidth=2, marker="o", markersize=8, label=name)
    axes[0].axhline(0, color=MUTED, linewidth=.8)
    axes[0].set_xlabel("metric grid spacing [mm]"); axes[0].set_ylabel("grid minus analytic required volume [%]")
    axes[0].set_title("Required volume on the metric grid", loc="left", fontsize=10); axes[0].legend(frameon=False, fontsize=8)
    for row, colour in zip([c for c in cells if c["partly_filled_layers"]], [BLUE, ORANGE, AQUA]):
        axes[1].plot(row["analytic_layer_fraction"], row["lattice_layer_fraction"], linestyle="none", marker="o",
                     markersize=8, color=colour, label=f"{1000*row['metric_spacing_m']:.0f} mm cells")
    axes[1].plot([0, 1], [0, 1], color=MUTED, linewidth=.8)
    axes[1].set_xlabel("analytic filled fraction of a cell layer"); axes[1].set_ylabel("measured occupied fraction")
    axes[1].set_title("Filled, empty and partly filled cells", loc="left", fontsize=10); axes[1].legend(frameon=False, fontsize=8)
    heights = np.array(sweep["true_height_m"])
    axes[2].plot(1000*heights, sweep["error_cells"], color=BLUE, linewidth=2)
    axes[2].set_ylim(-.1, .1)
    axes[2].set_xlabel("true surface elevation [mm] (20 mm cells)"); axes[2].set_ylabel("surface error [cell heights]")
    axes[2].set_title("Surface error for a sharp dense interface", loc="left", fontsize=10)
    for name, colour in zip(("filled", "correct_mid_slope", "too_wide"), [BLUE, ORANGE, AQUA]):
        rows = [row for row in refinement if row["name"] == name]
        key = "over_excavation_volume_m3" if name == "too_wide" else "missing_volume_m3"
        axes[3].plot([1000*row["metric_grid_spacing_m"] for row in rows],
                     [100*row[key]/row["required_volume_m3"] for row in rows], color=colour, linewidth=2, marker="o",
                     markersize=8, label=f"{name}: {'over-excavated' if name == 'too_wide' else 'missing'}")
    axes[3].set_xlabel("metric grid spacing [mm]"); axes[3].set_ylabel("volume [% of required volume]")
    axes[3].set_title("Scenario volumes under metric refinement", loc="left", fontsize=10); axes[3].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(color="#e5e5e5", linewidth=.6)
    figure.savefig(output/"measurement_error.png", dpi=120)
    plt.close(figure)


def validate_target(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    shapes, ellipse_error = shape_checks(config)
    cells, sweep, flying = kernel_checks(config)
    rows, refinement, noise, views = run_scenarios(config)
    real = real_particle_check(config["site"]["bulk_density_kg_m3"])
    sensitivity = sensitivity_checks(config)
    default = [row for row in shapes if row["metric_spacing_m"] == config["metric"]["grid_spacing_m"]]
    checks = {
        "footprint_area": max(abs(row["area_relative_error"]) for row in default) <= LIMITS["footprint_area_relative_error"],
        "required_volume": max(abs(row["volume_relative_error"]) for row in default) <= LIMITS["required_volume_relative_error"],
        "ellipse_distance": ellipse_error <= LIMITS["ellipse_distance_abs_error_m"],
        "lattice_fraction": max(row["lattice_max_abs_error"] for row in cells) <= LIMITS["lattice_fraction_abs_error"],
        "surface_crossing": float(np.abs(sweep["error_cells"]).max()) <= LIMITS["surface_error_cells"],
        "flying_particle_ignored": flying["surface_max_change_m"] == 0 and np.isclose(
            flying["unsupported_volume_m3"], flying["particle_volume_m3"]),
        "scenario_reasons": all(row["as_expected"] for row in rows),
        "mass_ledger_closes": max(abs(row["ledger_residual_kg"]) for row in rows) <= LIMITS["ledger_residual_kg"],
        # A missing local recording makes this check read "skipped", not true. The total `passed` ignores it.
        "real_particles_no_false_gaps": "skipped" if real["status"] == "skipped" else max(
            row["false_gap_column_fraction_two_particle_gap_rule"] for row in real["settled_bed"]) <= LIMITS["false_gap_column_fraction"],
        "noise_floor": max(noise["fraction_of_required"].values()) <= LIMITS["noise_floor_fraction_of_required"]
                       and noise["maximum_surface_change_m"] < noise["surface_change_dead_band_m"],
    }
    plot_scenarios(views, output)
    plot_measurement(shapes, cells, sweep, refinement, output)
    source = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob("*.py"))}
    result = {"check": "target", "passed": bool(all(checks.values())),
              "checks": {k: v if isinstance(v, str) else bool(v) for k, v in checks.items()},
              "declared_limits": LIMITS, "particle_spacing_m": PARTICLE_SPACING_M,
              "scope": "Synthetic hand-placed particles on a lattice bed. No Newton physics is run or validated here.",
              "shape_checks": shapes, "ellipse_distance_max_abs_error_m": ellipse_error,
              "kernel_cells": cells, "surface_sweep_max_abs_error_cells": float(np.abs(sweep["error_cells"]).max()),
              "flying_particle": flying, "real_particles": real, "scenarios": rows, "metric_refinement": refinement, "noise_floor": noise,
              "noise_and_settlement_sensitivity": sensitivity,
              "config": config, "provenance": {**provenance(), "earth_hole_source_sha256": source},
              "artifacts_sha256": {name: hashlib.sha256((output/name).read_bytes()).hexdigest()
                                   for name in ["scenarios.png", "measurement_error.png"]}}
    write_json(output/"target_validation.json", result)
    return result
