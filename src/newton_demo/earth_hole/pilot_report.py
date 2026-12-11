"""Check and figure for the single-cycle soil pilots (`validate --check pilot`).

Reads the `summary.json` of each pilot under one folder for motion and physics numbers, and
recomputes the hole metrics from each pilot's saved final particles with the current metric code,
so every run is measured by one definition. Limits are the ones already declared: the contact
limits of `contact_report.LIMITS` inside each run, and the specification's targets between two
numerical settings: 10 % for estimated energy and peak load, 5 % of the required removal volume
for terrain volumes, and the task's bottom height tolerance for the final surface.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json

BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
INTER_SETTING_TARGET = .10
VOLUME_TARGET = .05      # of the required removal volume
MINIMUM_DELIVERED_KG = 1.
GATED = ["estimated_pump_energy_j", "peak_boom_torque_nm", "peak_stick_torque_nm", "peak_bucket_torque_nm"]
VOLUMES = ["missing_volume_m3", "over_excavation_volume_m3", "raised_outside_spoil_volume_m3", "spoil_pile_volume_m3", "compaction_volume_m3"]
CASES = {"nominal_40mm": "40 mm grid, 27 per cell, 5 ms (nominal)", "refined_30mm": "30 mm grid, 27 per cell, 2.5 ms, 100 iterations",
         "coarse_8ppc": "40 mm grid, 8 per cell", "two_worlds_hold": "two worlds, the other holds",
         "two_worlds_same": "two worlds, the other digs too", "deep_bed": "floor 0.12 m lower",
         "mass_half": "contact mass x 0.5", "mass_double": "contact mass x 2"}
METRICS = {"estimated_pump_energy_j": "Estimated pump energy", "peak_boom_torque_nm": "Peak boom torque",
           "peak_stick_torque_nm": "Peak stick torque", "peak_bucket_torque_nm": "Peak bucket torque",
           "maximum_tracking_error_m": "Peak lip error", "spoil_net_gain_kg": "Soil delivered to the spoil zone",
           "excavation_net_loss_kg": "Soil dug from the hole region"}


def current_hole(folder):
    """Hole metrics and fields of a pilot, recomputed from its saved final particles with the current metric code."""
    from .metrics import evaluate_hole
    from .simulate import bucket_mask
    run = folder/"scoop"
    config = json.loads((run/"config.json").read_text())
    with np.load(run/"trajectory.npz") as data:
        initial, final, poses = data["initial_particles"], data["particles"][0], data["body_poses"]
        masses = np.full(len(initial), float(data["particle_mass"]))
    carried = bucket_mask(final, poses[-1, 0, 3], config)
    return evaluate_hole(initial, final, masses, config, in_bucket=carried)


def pilot_row(folder, hole):
    summary = json.loads((folder/"summary.json").read_text())
    cycle, = summary["cycles"]
    motion, checks = cycle["motion"], cycle["soil_checks"]
    torque = np.abs(motion["peak_delivered_torque_nm"])
    return {"case": folder.name, "valid_physics": cycle["valid_physics"], "feasible": cycle["feasible"],
            "invalid_reasons": checks["invalid_reasons"], "motion_failures": motion["failure_reasons"],
            "phases_arrived": sum(entry["arrived"] for entry in motion["arrival"]), "phases": len(motion["arrival"]),
            "settled": checks["settled"], "worlds": summary["worlds"], "particles_per_world": summary["particles_per_world"],
            "cycle_wall_seconds": summary["cycle_wall_seconds"], "wall_seconds_per_simulated_second": summary["wall_seconds_per_simulated_second"],
            "setup_seconds": summary["setup_seconds"], "gpu_mempool_high_gb": summary["gpu_mempool_high_bytes"]/1e9,
            "estimated_pump_energy_j": motion["estimated_pump_energy_j"], "maximum_tracking_error_m": motion["maximum_tracking_error_m"],
            "peak_swing_torque_nm": float(torque[0]), "peak_boom_torque_nm": float(torque[1]),
            "peak_stick_torque_nm": float(torque[2]), "peak_bucket_torque_nm": float(torque[3]),
            "peak_cavity_mass_kg": checks["peak_cavity_mass_kg"], "spoil_net_gain_kg": hole["spoil_net_gain_kg"],
            "excavation_net_loss_kg": hole["excavation_net_loss_kg"], "other_ground_net_gain_kg": hole["other_ground_net_gain_kg"],
            "bucket_mass_kg": hole["bucket_mass_kg"], "escaped_mass_kg": hole["escaped_mass_kg"],
            "ledger_residual_kg": hole["ledger_residual_kg"], "closed_wall_passage_mass_kg": checks["closed_wall_passage_mass_kg"],
            "below_floor_mass_kg": checks["below_floor_mass_kg"], "momentum_residual_fraction": checks["momentum_residual_fraction"],
            "maximum_wall_slab_depth_m": checks["maximum_wall_slab_depth_m"], "hole_failures": hole["failure_reasons"],
            "required_volume_m3": hole["required_volume_m3"], "required_mass_kg": hole["required_mass_kg"],
            **{key: hole[key] for key in VOLUMES}}


def plot_pilots(rows, base, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    others = [row for row in rows if row["case"] != base["case"]]
    figure, axes = plt.subplots(1, len(METRICS), figsize=(2.3*len(METRICS)+2.6, .42*len(others)+2.2), sharey=True)
    span = max(15., 1.15*max(abs(100*(row[key]/base[key]-1)) for row in others for key in METRICS))
    for axis, (key, title) in zip(axes, METRICS.items()):
        change = [100*(row[key]/base[key]-1) for row in others]
        axis.axvline(0, color=INK, linewidth=.8)
        for limit in ((-100*INTER_SETTING_TARGET, 100*INTER_SETTING_TARGET) if key in GATED else ()):
            axis.axvline(limit, color=MUTED, linewidth=.8, linestyle="--")
        axis.scatter(change, range(len(others)), s=36, color=BLUE, edgecolor="white", linewidth=.6, zorder=3)
        for index, value in enumerate(change):
            axis.annotate(f"{value:+.1f}", (value, index), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color=INK)
        axis.set_xlim(-span, span)
        axis.set_title(title, fontsize=8.5, color=INK, loc="left")
        axis.set_xlabel("Change from nominal (%)", fontsize=8, color=MUTED)
        axis.tick_params(labelsize=7.5, colors=MUTED, length=0)
        axis.grid(axis="x", color="#eeeeee", linewidth=.6)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(others)))
    axes[0].set_yticklabels([CASES.get(row["case"], row["case"]) for row in others], fontsize=8, color=INK)
    axes[0].set_ylim(len(others)-.4, -.8)
    figure.suptitle("One scoop, swing, dump and return in soil: change of each pilot from the nominal setting, same scale in every panel. "
                    "Dashed: the 10 % target between settings, on the gated panels only. Energy is a quasi-static estimate",
                    fontsize=9.5, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def validate_pilot(output):
    from .contact_report import LIMITS
    output = Path(output)
    missing = [case for case in CASES if not (output/case/"summary.json").exists()]
    assert not missing, f"Pilot runs missing: {missing}"
    holes = {case: current_hole(output/case) for case in CASES}
    rows = [pilot_row(output/case, holes[case][0]) for case in CASES]
    by = {row["case"]: row for row in rows}
    base, fine = by["nominal_40mm"], by["refined_30mm"]
    # Final terrain of the two settings, cell by cell on the common metric grid.
    (hole_a, fields_a), (hole_b, fields_b) = holes["nominal_40mm"], holes["refined_30mm"]
    change = (fields_b["final_surface"]-fields_b["initial_surface"])-(fields_a["final_surface"]-fields_a["initial_surface"])
    final = fields_b["final_surface"]-fields_a["final_surface"]
    weights = fields_a["weights"]
    surface = {}
    for name, mask in (("bottom_footprint", weights["bottom_footprint"] >= .5), ("top_footprint", weights["top_footprint"] >= .5),
                       ("spoil_zone", weights["spoil"] >= .5)):
        surface[name] = {"signed_mean_change_difference_m": float(change[mask].mean()),
                         "mean_absolute_change_difference_m": float(np.abs(change[mask]).mean()),
                         "mean_absolute_final_surface_difference_m": float(np.abs(final[mask]).mean()),
                         "largest_absolute_change_difference_m": float(np.abs(change[mask]).max())}
    height_tolerance = json.loads((output/"nominal_40mm/scoop/config.json").read_text())["tolerances"]["bottom_height_m"]
    shift = {key: fine[key]/base[key]-1 for key in METRICS}
    load_keys = GATED
    volume = {key: (fine[key]-base[key])/base["required_volume_m3"] for key in VOLUMES}
    mass = {key: (fine[key]-base[key])/base["required_mass_kg"] for key in ["spoil_net_gain_kg", "excavation_net_loss_kg", "other_ground_net_gain_kg"]}
    pair = {key: by["two_worlds_same"][key]/by["two_worlds_hold"][key]-1 for key in METRICS}
    batch = {key: by["two_worlds_hold"][key]/base[key]-1 for key in METRICS}

    def sound(row):
        return (row["valid_physics"] and row["feasible"] and row["phases_arrived"] == row["phases"] and row["settled"]
                and row["closed_wall_passage_mass_kg"] <= LIMITS["closed_wall_passage_fraction_of_peak_cavity_mass"]*row["peak_cavity_mass_kg"]
                and row["below_floor_mass_kg"] == 0 and row["momentum_residual_fraction"] <= LIMITS["momentum_net_residual_fraction"]
                and row["escaped_mass_kg"] == 0 and row["bucket_mass_kg"] == 0 and abs(row["ledger_residual_kg"]) < 1e-6
                and row["spoil_net_gain_kg"] > MINIMUM_DELIVERED_KG)

    checks = {
        "nominal_cycle_valid_feasible_and_delivers_soil": sound(base),
        "finer_setting_cycle_valid_feasible_and_delivers_soil": sound(fine),
        "every_pilot_valid_and_feasible": all(sound(row) for row in rows),
        "energy_and_peak_loads_within_target_between_settings": max(abs(shift[key]) for key in load_keys) <= INTER_SETTING_TARGET,
        "terrain_volumes_within_target_between_settings": max(abs(value) for value in volume.values()) <= VOLUME_TARGET,
        "hole_surface_within_height_tolerance_between_settings":
            surface["bottom_footprint"]["mean_absolute_change_difference_m"] <= height_tolerance,
        "a_world_does_not_depend_on_what_the_other_world_does": max(abs(value) for value in pair.values()) <= 1e-6,
    }
    plot_pilots(rows, base, output/"pilots.png")
    result = finite_json({"check": "pilot", "passed": bool(all(checks.values())), "checks": {key: bool(value) for key, value in checks.items()},
        "declared_limits": {"inter_setting_target": INTER_SETTING_TARGET, "volume_target_fraction_of_required": VOLUME_TARGET,
                            "bottom_height_tolerance_m": height_tolerance, "minimum_delivered_kg": MINIMUM_DELIVERED_KG, **{key: LIMITS[key] for key in
                            ["closed_wall_passage_fraction_of_peak_cavity_mass", "momentum_net_residual_fraction"]}},
        "finer_against_nominal": shift, "finer_minus_nominal_volume_fraction_of_required": volume,
        "finer_minus_nominal_mass_fraction_of_required": mass, "finer_against_nominal_surface": surface,
        "two_worlds_other_digs_against_other_holds": pair, "two_worlds_against_one": batch,
        "rows": rows, "cases": CASES,
        "scope": "One provisional site, one soil, one cycle and one particle sampling per setting. Two settings do not show convergence. "
                 "Masses delivered and dug are reported as fractions of the required mass and are not gated. Hole metrics are recomputed from "
                 "the saved final particles with the current metric code, so they can differ from the run's own summary.json. "
                 "Hydraulic energy is a quasi-static estimate.",
        "command": " ".join(sys.argv),
        "inputs_sha256": {row["case"]: hashlib.sha256((output/row["case"]/"summary.json").read_bytes()).hexdigest() for row in rows},
        "artifacts_sha256": {"pilots.png": hashlib.sha256((output/"pilots.png").read_bytes()).hexdigest()},
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob("*.py"))}})
    write_json(output/"pilot_validation.json", result)
    return result


STROKES = {
    "stroke_v0": "0.16 m level run, lip 6 cm deep (first template)", "stroke_v1": "0.06 m level run",
    "stroke_v4": "0.16 m run, 4 cm deep", "stroke_v5": "0.16 m run, 2 cm deep", "stroke_v6": "0.16 m run, 0.5 cm skim",
    "stroke_s1": "heel scoop, no level run", "stroke_s2": "heel scoop, deeper", "stroke_s3": "0.08 m run, then heel scoop",
    "stroke_s4": "25 deg entry, 0.10 m run, scoop", "stroke_s6": "0.16 m run, curl about the heel to 0.8 rad",
    "stroke_s7": "0.08 m run, curl to 0.8 rad", "stroke_l1": "0.28 m run, 6 cm deep", "stroke_l2": "0.28 m run, 4 cm deep",
    "stroke_l3": "0.24 m run, 6 cm deep", "stroke_e1": "0.24 m run, exit ramp 40 deg", "stroke_e2": "0.24 m run, exit ramp 55 deg",
    "stroke_e3": "0.28 m run, exit ramp 40 deg", "stroke_e4": "0.24 m run, 4 cm deep, exit ramp 40 deg"}


def stroke_row(folder):
    """One single-stroke pilot: where the soil went, from the saved snapshots and final particles."""
    from .simulate import bucket_mask
    hole, _ = current_hole(folder)
    run = folder/"scoop"
    config = json.loads((run/"config.json").read_text())
    summary, = json.loads((folder/"summary.json").read_text())["cycles"]
    with np.load(run/"trajectory.npz") as data:
        origin, steps, step = data["particle_snapshot_origin"], data["particle_snapshot_steps"], float(data["particle_snapshot_step_m"])
        times, body_times, poses = data["particle_snapshot_times"], data["body_times"], data["body_poses"][:, 0, 3]
        initial, final, mass = data["initial_particles"], data["particles"][0], float(data["particle_mass"])
    ever = np.zeros(len(final), bool)
    for frame, time in enumerate(times):
        pose = poses[np.argmin(np.abs(body_times-time))]
        ever |= bucket_mask(origin+step*steps[frame].astype(np.int32), pose, config)
    moved = np.linalg.norm(final[:, :2]-initial[:, :2], axis=1) > .05
    limits = hole["limits"]
    torque = np.abs(summary["motion"]["peak_delivered_torque_nm"])
    return {"case": folder.name, "design": STROKES[folder.name], "valid_physics": summary["valid_physics"], "feasible": summary["feasible"],
            "ever_in_bucket_kg": float(ever.sum()*mass), "moved_over_5cm_never_in_bucket_kg": float((moved & ~ever).sum()*mass),
            "spoil_net_gain_kg": hole["spoil_net_gain_kg"], "required_origin_in_ring_kg": hole["required_origin_in_ring_kg"],
            "other_ground_net_gain_kg": hole["other_ground_net_gain_kg"],
            "material_outside_spoil_zone_kg": limits["material_outside_spoil_zone"]["value"],
            "missing_fraction": hole["missing_volume_m3"]/hole["required_volume_m3"], "bottom_coverage_fraction": hole["bottom_coverage_fraction"],
            "bottom_error_mean_m": hole["bottom_error_mean_m"], "estimated_pump_energy_j": summary["motion"]["estimated_pump_energy_j"],
            "peak_boom_stick_bucket_torque_nm": torque[1:4].tolist()}


def stroke_pilots(output):
    """Table and figure of the Batch 5 single-stroke pilots, each from the settled flat bed at the nominal setting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    rows = [stroke_row(output/name) for name in STROKES]
    figure, axes = plt.subplots(1, 3, figsize=(13, .32*len(rows)+1.6), sharey=True)
    panels = [("In the bucket at any snapshot, and delivered (kg)", ["ever_in_bucket_kg", "spoil_net_gain_kg"]),
              ("Soil from the hole left in the ring around it (kg)", ["required_origin_in_ring_kg"]),
              ("Required volume still missing (%)", ["missing_fraction"])]
    for axis, (title, keys) in zip(axes, panels):
        for key, shade in zip(keys, [.45, 1.]):
            values = [row[key]*(100 if key == "missing_fraction" else 1) for row in rows]
            axis.barh(range(len(rows)), values, height=.7 if shade == .45 else .4, color=BLUE, alpha=shade, edgecolor="white")
            for index, value in enumerate(values):
                if shade == 1.:
                    axis.annotate(f"{value:.1f}" if key != "missing_fraction" else f"{value:.0f}", (value, index), xytext=(3, 0),
                                  textcoords="offset points", va="center", fontsize=7, color=INK)
        axis.set_title(title, fontsize=9, loc="left", color=INK)
        axis.tick_params(labelsize=7.5, colors=MUTED, length=0)
        axis.grid(axis="x", color="#eeeeee", linewidth=.6)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{row['case'][7:]}: {row['design']}" for row in rows], fontsize=7.5, color=INK)
    axes[0].invert_yaxis()
    figure.suptitle("Single strokes from the flat bed, nominal setting: faded bar, mass ever in the bucket; solid bar, net gain of the spoil zone",
                    fontsize=9.5, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(output/"strokes.png", dpi=170)
    plt.close(figure)
    checks = {"every_stroke_valid_and_feasible": all(row["valid_physics"] and row["feasible"] for row in rows)}
    result = finite_json({"passed": all(checks.values()), "checks": checks, "rows": rows,
                          "note": "Each run's command, with its full phase list, is the first line of <case>.log in this folder."})
    write_json(output/"strokes.json", result)
    return result


EPISODES = {"heuristic_second": "runs of 0.09 to 0.16 m", "heuristic_third": "long runs, ring clean-up from cycle 5",
            "heuristic_fourth": "long runs, far end first, loose soil read as work", "heuristic_offaxis": "the same, off-axis ellipse"}


def episode_row(folder):
    """A heuristic episode's final state measured again with the current metric code and its own saved config."""
    from .metrics import evaluate_hole
    summary = json.loads((folder/"summary.json").read_text())
    config = json.loads((folder/"cycle_01/config.json").read_text())
    with np.load(folder/"final_state.npz") as data:
        initial, final, carried = data["initial_particles"], data["particles"], data["in_bucket"]
        masses = np.full(len(initial), float(data["particle_mass"]))
    hole, _ = evaluate_hole(initial, final, masses, config, in_bucket=carried)
    cycles = [row for row in summary["cycles"] if "motion" in row]
    return {"episode": folder.name, "design": EPISODES.get(folder.name, ""), "stop_reason": summary["stop_reason"],
            "cycles": len(cycles), "feasible": summary["feasible"], "valid_physics": summary["valid_physics"],
            "settled": summary["final_settle"]["settled"], "task_success": bool(summary["feasible"] and summary["final_settle"]["settled"]
                                                                                and hole["geometry_disposal_success"]),
            "missing_fraction": hole["missing_volume_m3"]/hole["required_volume_m3"],
            "over_fraction": hole["over_excavation_volume_m3"]/hole["required_volume_m3"],
            "spoil_net_gain_kg": hole["spoil_net_gain_kg"], "required_origin_in_ring_kg": hole["required_origin_in_ring_kg"],
            "other_ground_net_gain_kg": hole["other_ground_net_gain_kg"],
            "material_outside_spoil_zone_kg": hole["limits"]["material_outside_spoil_zone"]["value"],
            "material_outside_limit_kg": hole["limits"]["material_outside_spoil_zone"]["limit"],
            "protected_raised_volume_m3": hole["limits"]["ground_raised_on_protected_ground"]["value"],
            "bottom_coverage_fraction": hole["bottom_coverage_fraction"], "bottom_error_mean_m": hole["bottom_error_mean_m"],
            "compaction_volume_m3": hole["compaction_volume_m3"], "failure_reasons": hole["failure_reasons"],
            "estimated_pump_energy_j": summary["estimated_pump_energy_j"], "cycle_wall_seconds": summary["cycle_wall_seconds"],
            "per_cycle": [cycle_row(folder/row["cycle"], initial, masses, config) for row in cycles]}


def cycle_row(folder, initial, masses, config):
    """The hole after one saved cycle, measured with the current metric code."""
    from .metrics import evaluate_hole
    from .simulate import bucket_mask
    with np.load(folder/"trajectory.npz") as data:
        final, pose = data["particles"][0], data["body_poses"][-1, 0, 3]
    hole, _ = evaluate_hole(initial, final, masses, config, in_bucket=bucket_mask(final, pose, config))
    return {"spoil_net_gain_kg": hole["spoil_net_gain_kg"], "missing_fraction": hole["missing_volume_m3"]/hole["required_volume_m3"],
            "outside_spoil_kg": hole["limits"]["material_outside_spoil_zone"]["value"],
            "over_fraction": hole["over_excavation_volume_m3"]/hole["required_volume_m3"]}


def episodes(output):
    """Table and figure of the saved heuristic episodes (Batch 5), every final state measured with the current code."""
    output = Path(output)
    rows = [episode_row(output/name) for name in EPISODES if (output/name/"final_state.npz").exists()]
    result = {"rows": rows, "passed": any(row["task_success"] for row in rows),
              "checks": {"a_multi_cycle_episode_passes": any(row["task_success"] for row in rows)},
              "note": "every cycle and every final state measured again from saved particles with the current metric code; per-cycle values are before the final settle"}
    write_json(output/"episodes.json", finite_json(result))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    colors = ["#b8b8b8", "#888888", BLUE, "#e0762a"]
    for row, color in zip(rows, colors):
        x = range(1, len(row["per_cycle"])+1)
        axes[0].plot(x, [100*c["missing_fraction"] for c in row["per_cycle"]], marker="o", markersize=3, color=color, label=row["episode"])
        axes[1].plot(x, [c["outside_spoil_kg"] for c in row["per_cycle"]], marker="o", markersize=3, color=color)
    tolerance = rows[0]["material_outside_limit_kg"] if rows else None
    axes[0].axhline(10, color=MUTED, linestyle="--", linewidth=.8)
    if tolerance:
        axes[1].axhline(tolerance, color=MUTED, linestyle="--", linewidth=.8)
    axes[0].set_title("Remaining required volume (% of required; dashed: tolerance)", fontsize=9, loc="left", color=INK)
    axes[1].set_title("Soil outside the spoil zone (kg; dashed: tolerance)", fontsize=9, loc="left", color=INK)
    axes[0].legend(fontsize=7.5, frameon=False)
    for axis in axes:
        axis.set_xlabel("Cycle", fontsize=8.5, color=MUTED)
        axis.tick_params(labelsize=7.5, colors=MUTED)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(output/"episodes.png", dpi=170)
    plt.close(figure)
    return result
