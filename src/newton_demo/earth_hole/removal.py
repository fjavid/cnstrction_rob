"""GPU check of the cycle without dumping (R9 of `SPECS/newton_earth_hole_v2_plan.md`).

A cycle is approach, cut and curl (`dig.cycle_without_dump`). The machine then rests at the
park pose and the bucket's load is taken out of the simulation (`Episode.remove_particles`).
Every world digs `len(YAWS[world])` strokes on untouched ground at different swing angles.
After each stroke: rest, rest, remove, rest. The two rests before the removal give the bed's
own drift, which the rest after it is compared with.

The load is every particle more than `CARRIED_ABOVE_M` above the settled surface once the
bucket is parked. Only the bucket holds soil that high: the parked bucket's lowest corner is
0.22 m above the surface, and the berms of the first study stayed under 0.07 m.

The original limits were written before the first GPU run. The absolute bed-motion cap
was added in the deeper-bed batch, before its GPU run; it is not an original R9 limit.
"""

from pathlib import Path

import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import dig, motion
from .episode import Episode, cycle_metrics
from .machine import bucket_world_corners

YAWS = [[0., .4], [.2, .6]]                         # per world, the swing angle of each stroke in rad
END_RADIUS_M, RUN_M, LIP_DEPTH_M = .81, .23, .06    # the first stroke of results/earth_hole/pilot/heuristic_fourth
CARRIED_ABOVE_M = .15
REST_S = .5
LIMITS = {"minimum_load_kg": 2.,                    # a stroke that carries less did not dig
          "load_weight_relative_error": .15,        # soil force on the resting bucket against the removed weight
          "empty_bucket_force_fraction": .02,       # soil force on the bucket after removal, as a share of that weight
          "extra_bed_move_m": .001,                 # bed displacement (99.9th percentile) after removal, over the drift before
          "maximum_bed_move_m": .001}               # absolute cap on that same percentile, not on individual outliers


def rest(episode, config, yaws, seconds=REST_S):
    """Hold every world at the park pose turned to its yaw; the legacy default is `REST_S`."""
    park = config["motion"]["park_pose"]
    references = [motion.build([{"name": "rest", "duration_s": seconds, "points": [[*park[:3], yaw]]*2}], config) for yaw in yaws]
    return episode.run_cycle(references), references


def settled_surfaces(episode):
    """Freeze each world's original surface at the first call, before any dig or removal."""
    from .metrics import gap_cells, make_grid, occupancy, supported_surface
    from .target import footprint_distance
    if not hasattr(episode, "removal_surface_z_m"):
        config = episode.config
        grid = make_grid(config)
        dx, density = grid["spacing"], config["site"]["bulk_density_kg_m3"]
        x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*dx for a in (0, 1)]
        inside = footprint_distance(np.stack(np.meshgrid(x, y, indexing="ij"), -1), config["target"]["footprint"]) <= 0
        particles = episode.particles()
        masses = np.full(episode.particles_per_world, particles["mass"])
        surfaces = []
        for points in particles["positions"]:
            ratio, _ = occupancy(points, masses, grid, density)
            height, _ = supported_surface(np.clip(ratio, 0, 1), grid, config["metric"]["occupancy_threshold"],
                                          gap_cells(masses, density, dx))
            surfaces.append(float(np.median(height[inside])))
        episode.removal_surface_z_m = np.array(surfaces)
    return episode.removal_surface_z_m


def dig_step(episode, references, removed, *, rest_s=1., drift_rest_s=0.):
    """Dig, hold, remove soil above the original surface + 0.15 m, then hold again.

    Updates the cumulative `removed` mask in place. Returns (records, metrics per world,
    checks per world, newly removed kg per world). Records own their arrays even on CPU.
    The default holds are 1 s each. Only the legacy removal diagnostic requests an extra
    drift hold and 0.5 s holds, preserving its published force and displacement windows.
    """
    from .simulate import soil_checks
    config, worlds = episode.config, episode.worlds
    surface = settled_surfaces(episode)
    yaws = [float(ref["pose"][-1, 3]) for ref in references]
    park = np.array([[*config["motion"]["park_pose"][:3], yaw] for yaw in yaws])
    assert np.all(bucket_world_corners(park, config)[..., 2].min(axis=1) > surface+CARRIED_ABOVE_M)
    assert np.array_equal(episode.active_particles(), ~removed)
    # numpy() is a live view on CPU; the next run_cycle clears and reuses the buffers.
    snapshot = lambda record: {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in record.items()}
    mass_before = float(episode.particles()["mass"]*removed.sum())
    cut = snapshot(episode.run_cycle(references))
    drift = None
    if drift_rest_s:
        first, drift_holds = rest(episode, config, yaws, drift_rest_s)
        drift = first["particles"].copy()
        drift_metrics = [cycle_metrics(first, drift_holds[world], config, world) for world in range(worlds)]
    before, holds = rest(episode, config, yaws, rest_s)
    before = snapshot(before)
    carried = (before["particles"][..., 2] > surface[:, None]+CARRIED_ABOVE_M) & ~removed
    removed_kg = episode.remove_particles(carried)
    removed |= carried
    parked = episode.particles()["positions"][carried].copy()
    after, _ = rest(episode, config, yaws, rest_s)
    after = snapshot(after)
    metrics, checks = [], []
    for world in range(worlds):
        movement = cycle_metrics(cut, references[world], config, world)
        rests = [cycle_metrics(row, holds[world], config, world) for row in (before, after)]
        phases = [movement, *rests, *([drift_metrics[world]] if drift_rest_s else [])]
        metrics.append({"dig": movement, "rests": rests,
                        "duration_s": sum(row["duration_s"] for row in phases),
                        "estimated_pump_energy_j": sum(row["estimated_pump_energy_j"] for row in phases),
                        "peak_delivered_torque_nm": np.max([row["peak_delivered_torque_nm"] for row in phases], axis=0).tolist(),
                        "feasible": all(row["feasible"] for row in phases),
                        "energy_kind": "quasi-static estimate, not measured consumption"})
        physics = soil_checks(cut, config, world, removed_mass_kg=mass_before)
        resting = [soil_checks(row, config, world, removed_mass_kg=kg) for row, kg in
                   [(before, mass_before), (after, mass_before+float(removed_kg.sum()))]]
        # An empty resting bucket has zero moving-body impulse, the denominator of this
        # check. Preserve the raw reading but exclude it from rest validity, as in R9.
        rests_valid = all(not set(row["invalid_reasons"])-{"unaccounted_soil_momentum"} for row in resting)
        checks.append({"dig": physics, "rests": resting, "rest_valid_physics": rests_valid,
                       "valid_physics": physics["valid_physics"] and rests_valid, "settled": resting[-1]["settled"]})
    records = {"dig": cut, "rest_before": before, "rest_after": after, "hold_references": holds,
               "drift_start": drift, "carried": carried, "parked": parked, "surface_z_m": surface.copy(),
               "stepping_seconds": sum(row["wall_seconds"] for row in (cut, before, after))}
    if drift_rest_s:
        records["stepping_seconds"] += first["wall_seconds"]
    return records, metrics, checks, removed_kg


def check_removal(config, output):
    from .metrics import evaluate_hole
    from .simulate import save_cycle
    sim, worlds = config["simulation"], len(YAWS)
    assert sim["world_count"] == worlds, f"The check runs {worlds} worlds"
    output = Path(output)
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    initial = episode.settle(sim["settle_s"])
    mass, per_world = initial["mass"], initial["positions"].shape[1]
    hole, _ = evaluate_hole(initial["positions"][0], initial["positions"][0], np.full(per_world, mass), config)
    surface = hole["target"]["surface_z_m"]
    # The published diagnostic used world 0's surface for both worlds.
    episode.removal_surface_z_m = np.full(worlds, surface)
    carried_above = surface+CARRIED_ABOVE_M
    assert bucket_world_corners(config["motion"]["park_pose"], config)[..., 2].min() > carried_above, "The parked bucket is not clear of the ground"
    extra = {"statics": np.array(episode.statics, dtype=float), "initial_particles": initial["positions"][0].copy()}
    removed = np.zeros((worlds, per_world), dtype=bool)
    parked = np.zeros((worlds, per_world, 3), dtype=np.float32)
    yaws, rows, saved = [0.]*worlds, [], 0

    def save(kind, references, record):
        """Save one step as `cycle_NN_kind`, so `replay --run <output>` joins the steps into one video of world 0."""
        nonlocal saved
        saved += 1
        metrics = cycle_metrics(record, references[0], config)
        save_cycle(output, f"cycle_{saved:02d}_{kind}", config, references[0], record, metrics, f"Removal check, {kind}", extra=extra)

    def bucket_force(record):
        """Mean vertical soil force on each world's bucket over a record, in N."""
        return record["body_wrenches"][:, :, 3, 2].astype(float).mean(axis=0)

    for stroke in range(len(YAWS[0])):
        references = []
        for world in range(worlds):
            action = {"yaw_rad": YAWS[world][stroke], "end_radius_m": END_RADIUS_M, "run_m": RUN_M, "bottom_z_m": surface-LIP_DEPTH_M}
            references.append(motion.build(dig.cycle_without_dump(config, action, surface, yaws[world]), config))
        yaws = [YAWS[world][stroke] for world in range(worlds)]
        records, metrics, checks, removed_kg = dig_step(episode, references, removed, rest_s=REST_S, drift_rest_s=REST_S)
        cut, before, after = [records[key] for key in ("dig", "rest_before", "rest_after")]
        holds, carried = records["hold_references"], records["carried"]
        save("dig", references, cut)
        motions = [row["dig"] for row in metrics]
        physics = [row["dig"] for row in checks]
        start = records["drift_start"]
        save("rest", holds, before)
        resting, force_before = before["particles"], bucket_force(before)
        parked[carried] = records["parked"]
        save("rest_after_removal", holds, after)
        force_after, bed = bucket_force(after), ~removed
        move = lambda a, b, world: np.linalg.norm(b[world][bed[world]]-a[world][bed[world]], axis=1)
        for world in range(worlds):
            drift, moved = move(start, resting, world), move(resting, after["particles"], world)
            weight = 9.81*removed_kg[world]
            rows.append({"stroke": stroke+1, "world": world, "yaw_rad": yaws[world],
                "feasible": motions[world]["feasible"], "motion_failures": motions[world]["failure_reasons"],
                "valid_physics": physics[world]["valid_physics"], "invalid_reasons": physics[world]["invalid_reasons"],
                "rest_valid_physics": checks[world]["rest_valid_physics"],
                "estimated_pump_energy_j": motions[world]["estimated_pump_energy_j"], "simulated_seconds": motions[world]["duration_s"],
                "wall_seconds": cut["wall_seconds"], "removed_kg": float(removed_kg[world]), "removed_particles": int(carried[world].sum()),
                "bucket_soil_force_before_n": float(force_before[world]), "bucket_soil_force_after_n": float(force_after[world]),
                "load_weight_relative_error": float(abs(-force_before[world]-weight)/weight) if weight > 0 else None,
                "empty_bucket_force_fraction": float(abs(force_after[world])/weight) if weight > 0 else None,
                "bed_move_before_p999_m": float(np.percentile(drift, 99.9)), "bed_move_after_p999_m": float(np.percentile(moved, 99.9)),
                "bed_move_before_max_m": float(drift.max()), "bed_move_after_max_m": float(moved.max()),
                "finite": bool(np.isfinite(after["particles"]).all() and np.isfinite(after["history"]).all())})

    final = episode.particles()["positions"]
    active = episode.active_particles()
    checks = {"captured_graph_used": episode.graph is not None,
              "cycles_feasible_and_valid": all(row["feasible"] and row["valid_physics"] and row["rest_valid_physics"] and row["finite"] for row in rows),
              "every_stroke_carries_soil": all(row["removed_kg"] >= LIMITS["minimum_load_kg"] for row in rows),
              "removed_weight_matches_bucket_load": all(row["load_weight_relative_error"] is not None
                  and row["load_weight_relative_error"] <= LIMITS["load_weight_relative_error"] for row in rows),
              "bucket_is_empty_after_removal": all(row["empty_bucket_force_fraction"] is not None
                  and row["empty_bucket_force_fraction"] <= LIMITS["empty_bucket_force_fraction"] for row in rows),
              "bed_does_not_move_on_removal": all(row["bed_move_after_p999_m"] <= min(LIMITS["maximum_bed_move_m"],
                  row["bed_move_before_p999_m"]+LIMITS["extra_bed_move_m"]) for row in rows),
              "removed_particles_stay_parked": bool(np.array_equal(final[removed], parked[removed])),
              "solver_flags_match_removed": bool(np.array_equal(active, ~removed))}
    result = finite_json({"passed": all(checks.values()), "checks": checks, "limits": LIMITS, "rows": rows,
        "surface_z_m": surface, "carried_above_z_m": carried_above, "particles_per_world": int(per_world), "particle_mass_kg": mass,
        "worlds": worlds, "setup_seconds": episode.setup_seconds, "device": str(episode.device),
        "note": "Soil force on the bucket is the mean vertical MPM collider force over one rest of "
                f"{REST_S} s. Energy is a quasi-static estimate, not measured consumption."})
    write_json(output/"removal_check.json", result)
    return result
