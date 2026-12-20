"""Second-study bed diagnostics and world-count benchmark; no heuristic episode."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from newton_demo.common import ROOT, write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import dig, motion
from .config import load_config
from .episode import Episode, joint_field
from .machine import bucket_world_corners, forward, world_point
from .removal import END_RADIUS_M, RUN_M, dig_step, rest, settled_surfaces
from .simulate import soil_checks

CONFIG = ROOT/"configs/earth_hole_v2/scene.json"
SURFACE_TOLERANCE_M = .02  # one measurement cell, fixed before the GPU run
DEEPEST_LIP_DEPTH_M = .25+.04
LOWER_FLOOR_M = .12
PIT_DEPTH_M = .20
GROUND_TOLERANCE_M = .005
MAX_PIT_REST_S = 10


def world_count_benchmark(output, config_path=CONFIG, overrides=None):
    """Repeat the original full dig_step workload, stopping at the first OOM count."""
    from .benchmark import report
    counts, repeats = (1, 2, 3, 4, 6, 8), 3
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assert not (output/"benchmark.json").exists(), "Use a fresh benchmark folder"
    config = load_config(config_path, overrides)
    assert config["benchmark"]["dig_step"]
    write_json(output/"config.json", config)
    rows, failures = [], []

    def save(complete=False, stop_reason=None):
        result = report(output, rows, failures, complete=complete)
        result.update(requested_world_counts=list(counts), requested_repeats=repeats, stop_reason=stop_reason)
        write_json(output/"benchmark.json", result)
        return result

    save()
    # Finish all repeats of a smaller count before trying a larger allocation.
    for worlds in counts:
        for repeat in range(repeats):
            path = output/f"w{worlds:03d}_graph_r{repeat}.json"
            code = (f"from newton_demo.earth_hole.benchmark import measure; measure({worlds}, True, {str(path)!r}, "
                    f"{str(Path(config_path).resolve())!r}, {overrides!r})")
            log_path = path.with_suffix(".log")
            with log_path.open("w") as log:
                status = subprocess.call([sys.executable, "-c", code], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            print(f"{path.name}: exit {status}", flush=True)
            if status:
                log_text = log_path.read_text().lower()
                oom = any(marker in log_text for marker in
                          ("out of memory", "cuda_error_out_of_memory", "cudaerrormemoryallocation"))
                oom |= any("failed to allocate" in line and "'cuda:" in line for line in log_text.splitlines())
                reason = "out_of_memory" if oom else "measurement_failed"
                failures.append({"worlds": worlds, "repeat": repeat, "exit_code": status,
                                 "reason": reason, "log": log_path.name})
                result = save(stop_reason=reason)
                if oom:
                    return result
                raise RuntimeError(f"Benchmark failed at {worlds} worlds; see {log_path}")
            rows.append(json.loads(path.read_text()))
            save()
    return save(complete=True)


def check_settled(config, output):
    from .contact import momentum_balance
    from .contact_report import LIMITS
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    episode.settle(config["simulation"]["settle_s"])
    episode.mpm.check_sparse_grid_rebuild_status()
    surface = settled_surfaces(episode)
    record, _ = rest(episode, config, [0.]*episode.worlds, seconds=1.)
    episode.mpm.check_sparse_grid_rebuild_status()
    physics = [soil_checks(record, config, w) for w in range(episode.worlds)]
    # In a parked-bed check the arm receives zero soil impulse. Use all collider impulse
    # for the static gravity balance, retaining the raw moving-body reading above.
    balance = momentum_balance(record["soil_momentum"], record["collider_impulse"],
                               record["particle_mass"]*record["particles"].shape[0]*episode.particles_per_world,
                               config["simulation"]["coupling_dt_s"])
    residual = sum(balance["residual_abs_sum_ns"])/max(sum(balance["collider_impulse_abs_sum_ns"]), 1e-12)
    reference = load_config(ROOT/"configs/earth_hole/pilot.json")
    original_top = reference["site"]["floor_z_m"]+reference["site"]["bed_height_m"]
    checks = {"captured_graph_used": episode.graph is not None,
              "bed_contact_checks": all(not set(row["invalid_reasons"])-{"unaccounted_soil_momentum"} for row in physics),
              "static_momentum_balance": residual <= LIMITS["momentum_net_residual_fraction"],
              "settled": all(row["settled"] for row in physics),
              "surface_at_first_study_height": bool(np.all(np.abs(surface-original_top) <= SURFACE_TOLERANCE_M))}
    result = finite_json({"passed": all(checks.values()), "checks": checks, "soil_checks": physics,
                         "surface_z_m": surface.tolist(), "first_study_nominal_surface_z_m": original_top,
                         "surface_tolerance_m": SURFACE_TOLERANCE_M, "static_momentum_residual_fraction": residual,
                         "momentum_limit": LIMITS["momentum_net_residual_fraction"],
                         "particles_per_world": episode.particles_per_world, "config": config,
                         "device": str(episode.device), "setup_seconds": episode.setup_seconds,
                         "note": "Same floor-exit, wall-passage, finite-state and settled-speed limits as the first study. "
                                 "Static momentum uses all collider impulse because the parked arm receives no soil load."})
    write_json(Path(output)/"settled.json", result)
    return result


def pit_bounds(config, surface):
    """Fixed preparation box, with margins for the entry, heel and slumping sides."""
    x, y = config["excavator"]["swing_axis_xy_m"]
    return np.array([[x+END_RADIUS_M-.40, y-.45, surface-PIT_DEPTH_M],
                     [x+END_RADIUS_M+RUN_M+.86, y+.45, surface+.10]])


def pit_selection(points, bounds):
    return np.all((points >= bounds[0]) & (points <= bounds[1]), axis=-1)


def stroke_ground(episode):
    """Highest supported ground across the bucket width, along the cut and entry."""
    from .metrics import gap_cells, make_grid, occupancy, supported_surface
    config = episode.config
    grid = make_grid(config)
    dx, density = grid["spacing"], config["site"]["bulk_density_kg_m3"]
    particles = episode.particles()
    points = particles["positions"][episode.active_particles()]
    masses = np.full(len(points), particles["mass"])
    ratio, _ = occupancy(points, masses, grid, density)
    height, _ = supported_surface(np.clip(ratio, 0, 1), grid, config["metric"]["occupancy_threshold"],
                                  gap_cells(masses, density, dx))
    axis = config["excavator"]["swing_axis_xy_m"]
    radius = grid["lo"][0]+(np.arange(grid["shape"][0])+.5)*dx-axis[0]
    y = grid["lo"][1]+(np.arange(grid["shape"][1])+.5)*dx-axis[1]
    along = (radius >= END_RADIUS_M-.20) & (radius <= END_RADIUS_M+RUN_M+.60)
    across = np.abs(y) <= config["excavator"]["bucket_size_m"][1]/2+config["excavator"]["wall_thickness_m"]
    return np.column_stack([radius[along], height[np.ix_(along, across)].max(axis=1)])


def floor_reference(config, surface, ground_z):
    """Use the episode's normal cut template on the prepared, measured ground."""
    action = {"yaw_rad": 0., "end_radius_m": END_RADIUS_M, "run_m": RUN_M,
              "bottom_z_m": surface-DEEPEST_LIP_DEPTH_M}
    return motion.build(dig.cycle_without_dump(config, action, ground_z), config)


def floor_case(config, output, name):
    """One process owns one Episode. The lower case reuses the saved preparation and reference."""
    output = Path(output)
    case = copy.deepcopy(config)
    lowering = LOWER_FLOOR_M if name == "lowered" else 0.
    case["simulation"]["world_count"] = 1
    case["site"]["floor_z_m"] -= lowering
    case["site"]["bed_height_m"] += lowering
    case["site"]["wall_height_m"] += lowering
    case["metric"]["height_m"] += lowering
    episode = Episode(case, case["motion"]["park_pose"], case["motion"]["maximum_cycle_s"])
    episode.settle(case["simulation"]["settle_s"])
    episode.mpm.check_sparse_grid_rebuild_status()
    surface = float(settled_surfaces(episode)[0])
    preparation = ({"original_surface_z_m": surface, "pit_bounds_m": pit_bounds(case, surface).tolist()}
                   if name == "base" else json.loads((output/"floor_preparation.json").read_text()))
    # Both cases use the same spatial box, frozen from the base surface before removal.
    bounds = np.asarray(preparation["pit_bounds_m"])
    removed = pit_selection(episode.particles()["positions"], bounds)
    pit_kg = float(episode.remove_particles(removed)[0])
    rest_speeds = []
    for _ in range(MAX_PIT_REST_S):
        rest(episode, case, [0.], seconds=1.)
        episode.mpm.check_sparse_grid_rebuild_status()
        active = episode.active_particles()
        speed = np.linalg.norm(episode.particles()["velocities"][active], axis=1)
        rest_speeds.append(float(np.percentile(speed, 99)))
        if rest_speeds[-1] <= case["tolerances"]["settled_p99_speed_m_s"]:
            break
    quiet = rest_speeds[-1] <= case["tolerances"]["settled_p99_speed_m_s"]
    if not quiet:
        raise AssertionError(f"Pit did not settle in {MAX_PIT_REST_S} s: p99 speed {rest_speeds[-1]} m/s, removed {pit_kg} kg")
    profile = stroke_ground(episode)
    if name == "base":
        reference = floor_reference(case, surface, float(profile[:, 1].max()))
        preparation["ground_profile_m"] = profile.tolist()
        write_json(output/"floor_preparation.json", preparation)
        np.savez_compressed(output/"floor_reference.npz", **reference)
    else:
        with np.load(output/"floor_reference.npz") as archive:
            reference = dict(archive)
    intrusion = float(dig.plate_intrusion(reference["pose"], case, profile).max())
    # Keep this gate active in the optimized CPU code-path runs too.
    if intrusion > dig.PLATE_INTRUSION_LIMIT_M:
        raise AssertionError(f"Floor stroke plate intrusion {intrusion:.6f} m exceeds {dig.PLATE_INTRUSION_LIMIT_M} m")
    records, metrics, physics, removed_kg = dig_step(episode, [reference], removed)
    episode.mpm.check_sparse_grid_rebuild_status()
    history = records["dig"]["history"][:, 0].astype(float)
    actual = forward(np.vstack([joint_field(history, "q"), records["dig"]["final_q"][0]]), case)
    errors = np.linalg.norm(world_point(actual, case)-world_point(reference["pose"], case), axis=1)
    # The entry ramp is part of the cut phase. Its end is the start of the level run.
    cut = reference["phase"] == list(reference["phase_names"]).index("cut")
    entry_end = np.flatnonzero(cut & (reference["pose"][:, 0] <= END_RADIUS_M+RUN_M))[0]
    cut_end = reference["deadline_steps"][list(reference["phase_names"]).index("cut")]
    lowest = float(bucket_world_corners(reference["pose"], case)[..., 2].min())
    actual_lowest = float(bucket_world_corners(actual, case)[..., 2].min())
    passed = quiet and metrics[0]["feasible"] and physics[0]["valid_physics"]
    row = finite_json({"case": name, "passed": passed, "config": case, "surface_z_m": surface,
        "pit_bounds_m": bounds.tolist(), "pit_removed_kg": pit_kg,
        "remaining_mass_after_pit_kg": float(episode.particles()["mass"]*episode.particles_per_world-pit_kg),
        "pit_rest_s": len(rest_speeds), "pit_rest_p99_speeds_m_s": rest_speeds, "pit_quiet": quiet,
        "ground_profile_m": profile.tolist(), "ground_along_stroke_z_m": float(profile[:, 1].max()),
        "plate_intrusion_m": intrusion, "plate_intrusion_limit_m": dig.PLATE_INTRUSION_LIMIT_M,
        "particles_per_world": episode.particles_per_world,
        "reference_lowest_corner_z_m": lowest, "reference_floor_clearance_m": lowest-case["site"]["floor_z_m"],
        "actual_lowest_corner_z_m": actual_lowest, "actual_floor_clearance_m": actual_lowest-case["site"]["floor_z_m"],
        "reference_lip_bottom_z_m": float(reference["pose"][:, 1].min()), "deepest_lip_depth_m": DEEPEST_LIP_DEPTH_M,
        "boom_at_torque_limit_fraction": float(np.mean(np.abs(joint_field(history, "delivered_torque")[:, 1]) >=
                                                       case["excavator"]["torque_limits_nm"][1]*(1-1e-6))),
        "entry_end_s": float(reference["times"][entry_end]), "entry_end_tracking_error_m": float(errors[entry_end]),
        "cut_end_tracking_error_m": float(errors[cut_end]), "metrics": metrics[0], "checks": physics[0],
        "removed_kg": float(removed_kg[0]), "stepping_seconds": records["stepping_seconds"],
        "sparse_grid_status_checked": True, "captured_graph_used": episode.graph is not None, "device": str(episode.device)})
    write_json(output/f"floor_{name}.json", row)
    return row


def check_floor(output):
    """Report the two already completed cases without constructing an Episode."""
    output = Path(output)
    rows = [json.loads((output/f"floor_{name}.json").read_text()) for name in ("base", "lowered")]
    profiles = [np.array(row["ground_profile_m"]) for row in rows]
    ground_delta = profiles[1][:, 1]-profiles[0][:, 1]
    ground_difference = float(np.abs(ground_delta).max())
    energy = [row["metrics"]["estimated_pump_energy_j"] for row in rows]
    torques = np.array([row["metrics"]["peak_delivered_torque_nm"] for row in rows])
    delta = torques[1]-torques[0]
    comparison_valid = all(row["passed"] for row in rows) and ground_difference <= GROUND_TOLERANCE_M
    result = finite_json({"passed": comparison_valid and all(row["captured_graph_used"] for row in rows),
        "valid_comparison": comparison_valid, "rows": rows,
        "ground_difference_max_m": ground_difference, "ground_difference_profile_m": ground_delta.tolist(),
        "ground_tolerance_m": GROUND_TOLERANCE_M,
        "estimated_energy_change_j": energy[1]-energy[0],
        "estimated_energy_change_percent": 100*(energy[1]-energy[0])/energy[0],
        "peak_torque_change_nm": delta.tolist(),
        "peak_torque_change_percent": np.divide(100*delta, torques[0], out=np.full(4, np.nan),
                                               where=torques[0] > 1e-9).tolist(),
        "joint_order": ["swing", "boom", "stick", "bucket"],
        "note": "Same preparation box and reference, frozen from the base case. Rest up to 10 s until the active soil "
                "passes the existing p99 speed limit. Compare the maximum pointwise ground difference against 5 mm. "
                "8.5 s normal stroke plus two 1 s holds. Energy is a quasi-static estimate, not measured consumption. "
                "Infeasible or invalid runs cannot establish floor independence. No percentage-change limit is imposed."})
    write_json(output/"floor_check.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("settled", "floor-base", "floor-lowered", "floor", "world-count"), required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--override", type=json.loads)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.check == "world-count":
        result = world_count_benchmark(args.output, args.config, args.override)
        print(json.dumps({key: result[key] for key in ("complete", "stop_reason", "table", "failures")}))
        return
    config = load_config(args.config, args.override)
    if args.check == "settled":
        result = check_settled(config, args.output)
    elif args.check == "floor":
        result = check_floor(args.output)
    else:
        result = floor_case(config, args.output, args.check.removeprefix("floor-"))
    print(json.dumps({"passed": result["passed"]}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
