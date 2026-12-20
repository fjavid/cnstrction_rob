"""Cylinder heuristic episodes with a durable per-cycle ledger and partial reporting."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import dig, heuristic, motion
from .config import load_config
from .machine import bucket_world_corners, forward
from .metrics import cylinder_fill

ENERGY_KIND = "quasi-static estimate, not measured consumption"
TEMPLATE_LIMIT = "reach limit of the stroke template; not a soil result"
# Flow rule, 2026-12-16: 80% of the 1500 Nm stick limit leaves stall margin.
# Flow replay cut error grows only 0.0036 mm/Nm; PD's 711 Nm lag target no
# longer protects an arrival. Keep that old target for fixed-time PD only.
STICK_TORQUE_TARGET_NM = 1200.
# Local-ground recalibration, 2026-12-15: T = 141.49*L + 492.54 Nm on
# 150 of 221 GPU strokes with L >= .15; RMS residual 137.50 Nm. Round the
# intercept to 10 Nm. This is a fitted baseline, not an unloaded measurement.
UNLOADED_STICK_TORQUE_NM = 490.
# Flat first cuts still measure about .70 L m and were feasible. Retain that
# start and the previous clip scales. The old deep safe/failing separation no
# longer holds (.167455 feasible, .155488 failed); this is not a deadline bound.
INITIAL_LOAD_LIMIT_L_M = .70
MIN_LOAD_LIMIT_L_M, MAX_LOAD_LIMIT_L_M = .20, 1.40
MIN_UPDATE_LOAD_L_M = .15
LOAD_LIMIT_GROWTH = 1.10
LOAD_FORWARD_MARGIN_M = .05


def update_load_limit(limit, load, peak_stick_torque_nm, *, execution="flow_elastic_time", early_curl=False):
    if load < MIN_UPDATE_LOAD_L_M:
        return limit
    target = STICK_TORQUE_TARGET_NM if execution == "flow_elastic_time" else 711.
    if early_curl and execution == "flow_elastic_time":
        peak_stick_torque_nm = 1500.  # (1200-490)/(1500-490) = 0.70297 of the attempted load.
    proposed = load*(target-UNLOADED_STICK_TORQUE_NM)/max(
        peak_stick_torque_nm-UNLOADED_STICK_TORQUE_NM, 1.)
    return float(np.clip(min(proposed, limit*LOAD_LIMIT_GROWTH), MIN_LOAD_LIMIT_L_M, MAX_LOAD_LIMIT_L_M))


def stroke_load_l_m(action, fields, target, config):
    """Local lip depth times soil litres above the plate underside.

    Depth is the maximum supported ground height across the outer bucket width
    over the level run minus lip height, clipped at zero. This retains narrow
    banks that a median misses and corresponds to the peak-torque feedback.
    Heaps are not clipped at grade. The litres term still includes loose soil.
    The litres swath also includes the existing 50 mm forward margin.
    """
    grid, arm = fields["grid"], config["excavator"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*grid["spacing"] for a in (0, 1)]
    outer = dict(config, excavator=dict(arm, bucket_size_m=[arm["bucket_size_m"][0],
                arm["bucket_size_m"][1]+2*arm["wall_thickness_m"], arm["bucket_size_m"][2]]))
    band, along = heuristic.strip({"weights": {"x": x, "y": y}}, action["yaw_rad"], outer)
    swath = (band & (along >= action["end_radius_m"]-LOAD_FORWARD_MARGIN_M)
             & (along <= action["end_radius_m"]+action["run_m"]))
    top = np.maximum(fields["final_surface"], target["bottom_z_m"]+fields["cylinder_occupied_height"])
    underside = action["bottom_z_m"]-arm["wall_thickness_m"]
    litres = float(np.maximum(top[swath]-underside, 0).sum()*grid["spacing"]**2*1000)
    run = swath & (along >= action["end_radius_m"])
    depth = max(float(fields["final_surface"][run].max())-action["bottom_z_m"], 0.)
    return depth*litres


def rejection_counts(rejected):
    """Count attempted references by their first failing gate."""
    return dict(Counter(row["reason"] for row in rejected))


def stop_interpretation(reason, counts, cycle=None, infeasible_cycles=()):
    if infeasible_cycles and reason in ("hole_passes", "cycle_budget"):
        numbers = [str(i) for i in infeasible_cycles]
        listed = " and ".join(numbers) if len(numbers) <= 2 else ", ".join(numbers[:-1])+" and "+numbers[-1]
        failures = f"cycle {listed} was" if len(numbers) == 1 else f"cycles {listed} were"
        stop = "the cylinder passed" if reason == "hole_passes" else "the cycle budget was exhausted"
        return f"{stop}, but {failures} infeasible, so the episode counts as failed"
    if reason == "no_feasible_stroke":
        reach = sum(count for gate, count in counts.items() if gate in (
            "reach", "moment_arm", "Unreachable or near-singular tool path",
            "Cylinder near toggle/singular transmission"))
        if reach > sum(counts.values())/2:
            return TEMPLATE_LIMIT
        dominant = max(counts, key=counts.get) if counts else "no candidates"
        return f"stroke candidates rejected mainly by {dominant}; not a soil result"
    if reason == "cycle_failed":
        # Old ledgers also used this stop for infeasibility. New episodes use it
        # only for invalid physics; preserve the old ledger's interpretation.
        movement, checks = cycle["motion"], cycle["soil_checks"]
        failures = {failure for phase in [movement["dig"], *movement["rests"]]
                    for failure in phase["failure_reasons"]}
        failures.update(checks["dig"]["invalid_reasons"])
        for rest in checks["rests"]:
            failures.update(set(rest["invalid_reasons"])-{"unaccounted_soil_momentum"})
        if not cycle["actual_clearance"]["clear"]:
            failures.add("outline_clearance")
        status = "physically invalid" if not cycle["valid_physics"] else "infeasible"
        interpretation = ("a limit of the heuristic's stroke on this machine, not a soil result"
                          if status == "infeasible" else "a simulation validity failure, not a soil result")
        return (f"the executed stroke was {status}: {', '.join(sorted(failures))}; "
                f"{interpretation}")
    return {
        "soil_not_settled": "the soil did not settle within the post-removal hold",
        "hole_passes": "the settled cylinder fill passed the 2% rule",
        "no_soil_removed": "the executed stroke removed no soil",
        "cycle_budget": "the provisional cycle budget was exhausted",
        "no_removable_soil": "the heuristic predicted no removable soil in the enlarged floor region",
        "partial_saved_cycles": "the episode has no saved terminal stop; only completed cycles are reported",
    }[reason]


def outline_clearance(poses, config):
    corners = bucket_world_corners(poses, config)
    bounds = np.asarray(config["site"]["bounds_xy_m"])
    low = corners[..., 2].min(axis=1) <= config["site"]["floor_z_m"]+config["site"]["wall_height_m"]
    at_wall = corners[low, :, :2]
    wall = float(np.minimum(at_wall-bounds[:, 0], bounds[:, 1]-at_wall).min()) if low.any() else None
    floor = float(corners[..., 2].min()-config["site"]["floor_z_m"])
    return {"floor_m": floor, "wall_m": wall,
            "clear": floor >= config["motion"]["minimum_floor_clearance_m"] and (wall is None or wall > 0)}


def choose_stroke(fields, hole, config, yaw=0., load_limit=INITIAL_LOAD_LIMIT_L_M):
    """Maximize predicted cut inside the cylinder; break ties on floor-region cut.

    Score = dx² sum(footprint_fraction * min(remaining_height, bite_height))
    over the bucket's interior width and level run. Remaining height is the
    larger supported/occupied height above the bottom. Bite height is positive
    bottom + remaining height - lip height + plate thickness. Soil heaped above
    original grade does not increase its score. This predicts coverage, not payload.
    For each yaw/end/run, take the first successful depth/entry retry. Shallower
    retries cannot increase either volume. Cylinder ties within 1e-12 m³ use
    floor volume, then the original far-first order. Ring cut cannot buy a loss
    of cylinder cut. Both volumes are recorded for offline inspection.
    """
    rejected = []
    candidates = heuristic.next_actions(fields, hole["target"], config)
    grid = fields["grid"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*grid["spacing"] for a in (0, 1)]
    strips = {"weights": {"x": x, "y": y}}
    remaining = np.maximum(fields["cylinder_surface_height"], fields["cylinder_occupied_height"])
    weights = heuristic.cylinder_floor_weights(grid, hole["target"], config)
    work = weights*remaining
    soil_top = hole["target"]["bottom_z_m"]+remaining
    built, best = set(), None
    useful = bool((work > 0).any())
    for action, top, profile in candidates:
        key = tuple(action[k] for k in ("yaw_rad", "end_radius_m", "run_m"))
        if key in built:
            continue
        attempt = {"action": action, "top_z_m": top}
        band, along = heuristic.strip(strips, action["yaw_rad"], config)
        over = band & (along >= action["end_radius_m"]) & (along <= action["end_radius_m"]+action["run_m"])
        cut = np.maximum(soil_top-action["bottom_z_m"]+config["excavator"]["wall_thickness_m"], 0)
        cut_height = np.minimum(remaining, cut)*over
        volume = float((fields["footprint_weights"]*cut_height).sum()*grid["spacing"]**2)
        floor_volume = float((weights*cut_height).sum()*grid["spacing"]**2)
        if floor_volume <= 0:
            rejected.append({**attempt, "reason": "no_predicted_removal"})
            continue
        load = stroke_load_l_m(action, fields, hole["target"], config)
        if load > load_limit:
            rejected.append({**attempt, "reason": "load_limit", "load_l_m": load, "load_limit_l_m": load_limit})
            continue
        if action["bottom_z_m"] > hole["target"]["bottom_z_m"]+config["search"]["lip_above_bottom_m"][1]+1e-12:
            rejected.append({**attempt, "reason": "lip_above_search_ceiling"})
            continue
        reference = None
        for entry_deg in (35., 45., 50.):
            phases = dig.cycle_without_dump(config, action, top, yaw, entry_rad=np.radians(entry_deg))
            first = phases[1]["points"][0]
            angle_attempt = {**attempt, "entry_angle_deg": entry_deg}
            if first[1] < np.interp(first[0], profile[:, 0], profile[:, 1])+.01-1e-12:
                rejected.append({**angle_attempt, "reason": "entry_clearance_below_10_mm"})
                break
            try:
                reference = motion.build(phases, config)
            except AssertionError as error:
                rejected.append({**angle_attempt, "reason": str(error)})
                continue
            break  # A buildable entry keeps its angle, even if a later gate rejects it.
        if reference is None:
            continue
        intrusion = float(dig.plate_intrusion(reference["pose"], config, profile).max())
        clearance = outline_clearance(reference["pose"], config)
        if intrusion > dig.PLATE_INTRUSION_LIMIT_M or not clearance["clear"]:
            rejected.append({**angle_attempt, "reason": "plate_intrusion" if intrusion > dig.PLATE_INTRUSION_LIMIT_M else "outline_clearance",
                             "plate_intrusion_m": intrusion, "clearance": clearance})
            continue
        built.add(key)
        if best is not None:
            difference = volume-best["predicted_cut_volume_m3"]
            if difference < -1e-12 or (abs(difference) <= 1e-12 and
                    floor_volume <= best["predicted_floor_cut_volume_m3"]+1e-12):
                continue
        best = {"action": action, "top_z_m": top, "entry_height_m": float(first[1]), "ground_profile_m": profile.tolist(),
                "load_l_m": load, "load_limit_l_m": load_limit, "entry_angle_deg": entry_deg,
                "planned_plate_intrusion_m": intrusion, "reference_clearance": clearance,
                "predicted_cut_volume_m3": volume, "predicted_floor_cut_volume_m3": floor_volume,
                "reference": reference}
    if best is not None:
        best.update(built_candidates=len(built), rejected_candidate_counts=rejection_counts(rejected))
        return best, rejected, None
    if rejected and all(row["reason"] == "no_predicted_removal" for row in rejected):
        useful = False
    return None, rejected, "no_feasible_stroke" if useful else "no_removable_soil"


def stop_reason(hole, settled, cycles, budget, *, valid=True, removed_kg=None, early_curl=False):
    if not valid:
        return "cycle_failed"
    if not settled:
        return "soil_not_settled"
    if hole["passed"]:
        return "hole_passes"
    if removed_kg is not None and removed_kg <= 0 and not early_curl:
        return "no_soil_removed"
    return "cycle_budget" if cycles >= budget else None


def path_columns(poses, fields, config):
    """Grid columns touched by the projected bucket outline while near soil."""
    grid = fields["grid"]
    dx = grid["spacing"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*dx for a in (0, 1)]
    xx, yy = np.meshgrid(x, y, indexing="ij")
    axis = config["excavator"]["swing_axis_xy_m"]
    xx, yy = xx-axis[0], yy-axis[1]
    mask = np.zeros(xx.shape, dtype=bool)
    corners = bucket_world_corners(poses, config)
    for pose, outline in zip(poses, corners):
        if outline[:, 2].min() > fields["initial_surface"].max():
            continue
        c, s = np.cos(pose[3]), np.sin(pose[3])
        along, across = xx*c+yy*s, -xx*s+yy*c
        relative = outline[:, :2]-axis
        r, t = relative[:, 0]*c+relative[:, 1]*s, -relative[:, 0]*s+relative[:, 1]*c
        mask |= (along >= r.min()-dx/2) & (along <= r.max()+dx/2) & (across >= t.min()-dx/2) & (across <= t.max()+dx/2)
    return mask


def terrain_diagnostics(fields, config, path):
    """Connected lowered terrain at the existing 10 mm dead band, unsmoothed."""
    grid = fields["grid"]
    dx = grid["spacing"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*dx for a in (0, 1)]
    xx, yy = np.meshgrid(x, y, indexing="ij")
    lowered = fields["initial_surface"]-fields["final_surface"] > config["metric"]["surface_change_dead_band_m"]
    components, _ = label(lowered)
    touching = np.unique(components[(fields["footprint_weights"] > 0) & lowered])
    cone = np.isin(components, touching) & lowered
    centre = np.asarray(config["target"]["footprint"]["center_xy_m"])
    radius = config["target"]["footprint"]["size_m"][0]/2
    extent = None
    runout = 0.
    if cone.any():
        extent = [[float(xx[cone].min()-dx/2), float(xx[cone].max()+dx/2)],
                  [float(yy[cone].min()-dx/2), float(yy[cone].max()+dx/2)]]
        runout = max(0., float(np.hypot(xx[cone]-centre[0], yy[cone]-centre[1]).max()+dx/2-radius))
    return {"lowering_threshold_m": config["metric"]["surface_change_dead_band_m"], "resolution_m": dx,
            "cone_extent_xy_m": extent, "maximum_runout_beyond_cylinder_m": runout,
            "machine_side_runout_m": max(0., centre[0]-radius-extent[0][0]) if extent else 0.,
            "machine_side_wall_x_m": config["site"]["bounds_xy_m"][0][0],
            "meets_machine_side_wall": bool(cone[0].any()),
            "machine_side_wall_gap_m": extent[0][0]-config["site"]["bounds_xy_m"][0][0] if extent else None,
            "minimum_soil_depth_under_path_m": float((fields["final_surface"]-config["site"]["floor_z_m"])[path].min()) if path.any() else None}


def report(output):
    """Rebuild solely from completed cycle JSON files; no simulator or checkpoint needed."""
    output = Path(output)
    run = json.loads((output/"episode.json").read_text())
    rows = [json.loads(path.read_text()) for path in sorted(output.glob("cycles/*.json"))]
    terminal = json.loads((output/"terminal.json").read_text()) if (output/"terminal.json").exists() else None
    energy = sum(row["estimated_pump_energy_j"] for row in rows)
    removed = sum(row["removed_mass_kg"] for row in rows)
    final = rows[-1]["hole"] if rows else run["initial_hole"]
    reason = terminal["stop_reason"] if terminal else (rows[-1]["stop_reason"] if rows else None)
    counts = rejection_counts(terminal["rejected_candidates"]) if terminal else {}
    complete = reason is not None
    valid = all(row["valid_physics"] and row["feasible"] for row in rows)
    infeasible = [row.get("cycle", i) for i, row in enumerate(rows, 1) if not row["feasible"]]
    load_history = ([run["initial_load_limit_l_m"]]+[row["next_load_limit_l_m"] for row in rows]
                    if "initial_load_limit_l_m" in run else [])
    result = {"method": "cylinder_heuristic", "worlds": 1, "complete": complete,
              "stop_reason": reason or "partial_saved_cycles", "cycles_run": len(rows),
              "stop_interpretation": stop_interpretation(reason or "partial_saved_cycles", counts, rows[-1] if rows else None, infeasible),
              "infeasible_cycle_count": len(infeasible), "infeasible_cycles": infeasible,
              "load_limit_history_l_m": load_history,
              "rejected_candidate_counts": counts,
              "cycle_budget": run["config"]["episode"]["maximum_cycles"], "cycles": rows,
              "final_hole": final, "feasible": all(row["feasible"] for row in rows),
              "valid_physics": all(row["valid_physics"] for row in rows),
              "task_success": complete and reason == "hole_passes" and valid,
              "removed_mass_kg": removed, "estimated_pump_energy_j": energy,
              "estimated_energy_per_kg_removed_j": energy/removed if removed > 0 else None,
              "energy_kind": ENERGY_KIND, "captured_graph_used": run["captured_graph_used"],
              "terrain": rows[-1]["terrain"] if rows else None,
              "minimum_soil_depth_under_path_m": min((row["terrain"]["minimum_soil_depth_under_path_m"] for row in rows
                    if row["terrain"]["minimum_soil_depth_under_path_m"] is not None), default=None),
              "terminal": terminal}
    write_json(output/"summary.json", finite_json(result))
    return result


def run_episode(config, output):
    from .episode import Episode, joint_field
    from .removal import dig_step, settled_surfaces
    from .simulate import save_cycle
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/"episode.json").exists():
        raise ValueError("Use a fresh output folder; --report-only reads saved cycles without resimulating")
    if config["simulation"]["world_count"] != 1:
        raise ValueError("Each cylinder episode uses one world")
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    initial = episode.settle(config["simulation"]["settle_s"])
    initial_points = initial["positions"].copy()
    episode.mpm.check_sparse_grid_rebuild_status()
    settled_surfaces(episode)
    masses = np.full(episode.particles_per_world, initial["mass"])
    removed = np.zeros((episode.worlds, episode.particles_per_world), dtype=bool)
    hole, fields = cylinder_fill(initial_points[0], initial_points[0], masses, config, removed[0])
    (output/"cycles").mkdir()
    write_json(output/"episode.json", finite_json({"config": config, "initial_hole": hole,
                "initial_load_limit_l_m": INITIAL_LOAD_LIMIT_L_M,
                "captured_graph_used": episode.graph is not None, "device": str(episode.device),
                "particles_per_world": episode.particles_per_world, "energy_kind": ENERGY_KIND}))
    np.savez_compressed(output/"initial_state.npz", particles=initial_points, particle_mass=initial["mass"])
    path = np.zeros(fields["final_surface"].shape, dtype=bool)
    yaw, rejected, row = 0., [], None
    load_limit, infeasible_cycles = INITIAL_LOAD_LIMIT_L_M, []
    load_limit_retries, planned_load_limit = 0, load_limit
    speed = np.linalg.norm(initial["velocities"][0], axis=1)
    # Initial settling is the established 0.6 s setup. The stop requires a settled
    # post-removal state; unsettled untouched soil must not prevent the first cut.
    reason = "hole_passes" if hole["passed"] and np.percentile(speed, 99) <= config["tolerances"]["settled_p99_speed_m_s"] else None
    budget = config["episode"]["maximum_cycles"]
    for index in range(budget):
        if reason:
            break
        load_limit_retries = 0
        chosen, rejected, reason = choose_stroke(fields, hole, config, yaw, load_limit)
        while (chosen is None and reason == "no_feasible_stroke" and load_limit < MAX_LOAD_LIMIT_L_M
               and any(row["reason"] == "load_limit" for row in rejected)):
            load_limit = min(load_limit*LOAD_LIMIT_GROWTH, MAX_LOAD_LIMIT_L_M)
            load_limit_retries += 1
            chosen, rejected, reason = choose_stroke(fields, hole, config, yaw, load_limit)
        planned_load_limit = load_limit
        if chosen is None:
            break
        reference = chosen.pop("reference")
        records, metrics, checks, kg = dig_step(episode, [reference], removed)
        peak_stick_torque = float(metrics[0]["dig"]["peak_delivered_torque_nm"][2])
        load_limit = update_load_limit(load_limit, chosen["load_l_m"], peak_stick_torque,
            execution=config["simulation"].get("execution", "pd_fixed_time"),
            early_curl=metrics[0]["dig"].get("early_curl", False))
        episode.mpm.check_sparse_grid_rebuild_status()
        after = records["rest_after"]
        hole, fields = cylinder_fill(initial_points[0], after["particles"][0], masses, config, removed[0])
        actual_poses = []
        for key in ("dig", "rest_before", "rest_after"):
            record = records[key]
            q = np.vstack([joint_field(record["history"][:, 0], "q"), record["final_q"][0]])
            actual_poses.append(forward(q, config))
        clearance = outline_clearance(np.concatenate(actual_poses), config)
        used_reference = records["dig"].get("cycle_references", [reference])[0]
        path |= path_columns(used_reference["pose"], fields, config) | path_columns(actual_poses[0], fields, config)
        feasible = metrics[0]["feasible"] and clearance["clear"]
        if not feasible:
            infeasible_cycles.append(index+1)
        reason = stop_reason(hole, checks[0]["settled"], index+1, budget,
                             valid=checks[0]["valid_physics"], removed_kg=float(kg[0]),
                             early_curl=metrics[0]["dig"].get("early_curl", False))
        row = {"cycle": index+1, "world": 0, **chosen, "rejected_candidates": rejected,
               "load_limit_retries": load_limit_retries, "planned_load_limit_l_m": planned_load_limit,
               "hole": hole, "cylinder_fill_fraction": hole["cylinder_fill_fraction"],
               "removed_mass_kg": float(kg[0]), "cumulative_removed_mass_kg": hole["removed_mass_kg"],
               "estimated_pump_energy_j": metrics[0]["estimated_pump_energy_j"], "energy_kind": ENERGY_KIND,
               "motion": metrics[0], "soil_checks": checks[0], "feasible": feasible,
               "peak_stick_torque_nm": peak_stick_torque, "next_load_limit_l_m": load_limit,
               "valid_physics": checks[0]["valid_physics"], "actual_clearance": clearance,
               "terrain": terrain_diagnostics(fields, config, path), "stop_reason": reason}
        if "phase_durations" in metrics[0]["dig"]:
            row.update(execution=config["simulation"]["execution"],
                       phase_durations=metrics[0]["dig"]["phase_durations"])
        row.update({key: value for key, value in metrics[0]["dig"].items() if key.startswith("early_curl")})
        # Commit the small cycle ledger before compression, plotting or the next step.
        write_json(output/"cycles"/f"{index+1:03d}.json", finite_json(row))
        report(output)
        np.savez_compressed(output/f"state_{index+1:03d}.npz", particles=after["particles"],
                            removed=removed, initial_surface=fields["initial_surface"],
                            final_surface=fields["final_surface"], path_columns=path)
        extra = {"statics": np.array(episode.statics, dtype=float), "initial_particles": initial_points[0]}
        for step, (key, ref, movement) in enumerate((("dig", reference, metrics[0]["dig"]),
                ("rest_before", records["hold_references"][0], metrics[0]["rests"][0]),
                ("rest_after", records["hold_references"][0], metrics[0]["rests"][1]))):
            save_cycle(output, f"cycle_{index+1:03d}_{step}_{key}", config, ref, records[key], movement,
                       f"Cylinder heuristic, cycle {index+1}, {key}", extra=extra)
        yaw = chosen["action"]["yaw_rad"]
    write_json(output/"terminal.json", {"stop_reason": reason or "cycle_budget", "rejected_candidates": rejected,
               "load_limit_retries": load_limit_retries, "planned_load_limit_l_m": planned_load_limit,
               "rejected_candidate_counts": rejection_counts(rejected),
               "stop_interpretation": stop_interpretation(reason or "cycle_budget", rejection_counts(rejected), row, infeasible_cycles)})
    return report(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--override", type=json.loads)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    result = report(args.output) if args.report_only else run_episode(load_config(args.config, args.override), args.output)
    print(json.dumps({key: result[key] for key in ("complete", "stop_reason", "cycles_run", "task_success",
        "estimated_energy_per_kg_removed_j", "terrain")}, indent=2))
    # Failure to excavate is a result. Any infeasible or invalid cycle is a failed run,
    # even if a later cycle passes the cylinder.
    raise SystemExit(0 if result["feasible"] and result["valid_physics"] else 1)


if __name__ == "__main__":
    main()
