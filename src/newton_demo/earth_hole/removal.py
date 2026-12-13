"""GPU check of the cycle without dumping (R9 of `SPECS/newton_earth_hole_v2_plan.md`).

A cycle is approach, cut and curl (`dig.cycle_without_dump`). The machine then rests at the
park pose and the bucket's load is taken out of the simulation (`Episode.remove_particles`).
Every world digs `len(YAWS[world])` strokes on untouched ground at different swing angles.
After each stroke: rest, rest, remove, rest. The two rests before the removal give the bed's
own drift, which the rest after it is compared with.

The load is every particle more than `CARRIED_ABOVE_M` above the settled surface once the
bucket is parked. Only the bucket holds soil that high: the parked bucket's lowest corner is
0.22 m above the surface, and the berms of the first study stayed under 0.07 m.

The limits were written before the first GPU run.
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
          "extra_bed_move_m": .001}                 # bed displacement (99.9th percentile) after removal, over the drift before


def rest(episode, config, yaws):
    """Hold every world at the park pose turned to its yaw for `REST_S`. Returns the cycle record."""
    park = config["motion"]["park_pose"]
    references = [motion.build([{"name": "rest", "duration_s": REST_S, "points": [[*park[:3], yaw]]*2}], config) for yaw in yaws]
    return episode.run_cycle(references), references


def check_removal(config, output):
    from .metrics import evaluate_hole
    from .simulate import save_cycle, soil_checks
    sim, worlds = config["simulation"], len(YAWS)
    assert sim["world_count"] == worlds, f"The check runs {worlds} worlds"
    output = Path(output)
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    initial = episode.settle(sim["settle_s"])
    mass, per_world = initial["mass"], initial["positions"].shape[1]
    hole, _ = evaluate_hole(initial["positions"][0], initial["positions"][0], np.full(per_world, mass), config)
    surface = hole["target"]["surface_z_m"]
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

    def rest_valid(record, world):
        """Physics checks of a rest. The momentum check is a share of the soil's impulse on the moving
        bodies, which is zero once the buckets are empty, so it is left out here."""
        return not set(soil_checks(record, config, world)["invalid_reasons"])-{"unaccounted_soil_momentum"}

    for stroke in range(len(YAWS[0])):
        references = []
        for world in range(worlds):
            action = {"yaw_rad": YAWS[world][stroke], "end_radius_m": END_RADIUS_M, "run_m": RUN_M, "bottom_z_m": surface-LIP_DEPTH_M}
            references.append(motion.build(dig.cycle_without_dump(config, action, surface, yaws[world]), config))
        yaws = [YAWS[world][stroke] for world in range(worlds)]
        cut = episode.run_cycle(references)
        save("dig", references, cut)
        motions = [cycle_metrics(cut, references[world], config, world) for world in range(worlds)]
        physics = [soil_checks(cut, config, world, removed_mass_kg=mass*removed.sum()) for world in range(worlds)]
        # On the CPU a record's arrays are views of live buffers, so everything compared later is copied or reduced at once.
        first, _ = rest(episode, config, yaws)                      # spilled soil lands
        start = first["particles"].copy()
        before, holds = rest(episode, config, yaws)                 # the bed's own drift, and the load on the bucket
        save("rest", holds, before)
        resting, force_before = before["particles"].copy(), bucket_force(before)
        rests_valid = [rest_valid(before, world) for world in range(worlds)]
        carried = (resting[..., 2] > carried_above) & ~removed
        removed_kg = episode.remove_particles(carried)
        removed |= carried
        parked[carried] = episode.particles()["positions"][carried]
        after, holds = rest(episode, config, yaws)
        save("rest_after_removal", holds, after)
        force_after, bed = bucket_force(after), ~removed
        move = lambda a, b, world: np.linalg.norm(b[world][bed[world]]-a[world][bed[world]], axis=1)
        for world in range(worlds):
            drift, moved = move(start, resting, world), move(resting, after["particles"], world)
            weight = 9.81*removed_kg[world]
            rows.append({"stroke": stroke+1, "world": world, "yaw_rad": yaws[world],
                "feasible": motions[world]["feasible"], "motion_failures": motions[world]["failure_reasons"],
                "valid_physics": physics[world]["valid_physics"], "invalid_reasons": physics[world]["invalid_reasons"],
                "rest_valid_physics": rests_valid[world] and rest_valid(after, world),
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
              "bed_does_not_move_on_removal": all(row["bed_move_after_p999_m"] <= row["bed_move_before_p999_m"]+LIMITS["extra_bed_move_m"] for row in rows),
              "removed_particles_stay_parked": bool(np.array_equal(final[removed], parked[removed])),
              "solver_flags_match_removed": bool(np.array_equal(active, ~removed))}
    result = finite_json({"passed": all(checks.values()), "checks": checks, "limits": LIMITS, "rows": rows,
        "surface_z_m": surface, "carried_above_z_m": carried_above, "particles_per_world": int(per_world), "particle_mass_kg": mass,
        "worlds": worlds, "setup_seconds": episode.setup_seconds, "device": str(episode.device),
        "note": "Soil force on the bucket is the mean vertical MPM collider force over one rest of "
                f"{REST_S} s. Energy is a quasi-static estimate, not measured consumption."})
    write_json(output/"removal_check.json", result)
    return result
