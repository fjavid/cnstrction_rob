"""Cycle-level receding-horizon control, and the heuristic run under the same rules (Batch 11).

After each executed cycle the planner holds the actual soil and machine state of world 0 as its decision
state. From it a method picks the next dig action; only that one cycle is executed (`Planner.commit`),
exactly as an uninterrupted execution would run it, and the loop repeats. Physics is paused while
planning: the planning wall time is reported as decision latency, not hidden.

Methods:
- `heuristic`: the frozen Batch 5 heuristic reads the decision state and picks its stroke (no search).
- `cem_mpc`: direct Newton CEM over `horizon_cycles` cycles from the decision state in branched worlds
  (`planning.cem_open`); the first cycle of the best completed plan is executed.
- `surrogate_mpc`: gradient search on the learned model from the decision state, with its shortlist
  verified in Newton (`surrogate_planning.search_and_verify`); the first cycle of the best verified plan
  is executed.

All three share the action box, the stroke template, the low-level controller, the world count, the
cycle budget (`episode.maximum_cycles`) and the ending: the episode stops when the hole passes, when no
plan or stroke is available, or when an executed cycle fails; then the machine parks for
`episode.final_settle_s` and the hole is measured. Intermediate plans must be verified in Newton; a
decision with no verified plan stops the episode with that reason. Success is judged on the final state.
"""

import time
from pathlib import Path

import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json

from . import dig, planning

METHODS = ("heuristic", "cem_mpc", "surrogate_mpc")
HOLE_KEYS = ("missing_volume_m3", "over_excavation_volume_m3", "spoil_net_gain_kg", "other_ground_net_gain_kg",
             "required_origin_in_ring_kg", "bottom_coverage_fraction", "bottom_error_mean_m", "compaction_volume_m3",
             "failure_reasons", "geometry_disposal_success", "required_volume_m3", "required_mass_kg")


def decide(planner, method, seed, options, ensemble, policy):
    """One decision from the planner's state: (action or None, plan row or None, detail)."""
    if method == "heuristic":
        action = policy(0, planner.fields, planner.hole)
        return action, None, {}
    if method == "cem_mpc":
        selected, history, rejected = planning.cem_open(planner, seed)
        detail = {"candidates": len(history), "completed": sum(r["completed"] for r in history), "analytic_rejections": len(rejected),
                  "candidate_merits": [r["merit"] for r in history]}
    else:
        from .surrogate_planning import search_and_verify
        out = search_and_verify(planner, ensemble, seed, options)
        mine = out["surrogate_gradient"]
        selected = mine["selected"]
        detail = {"verified": len(mine["verified"]), "verified_not_completed": mine["failed_in_newton"], "predicted_merit": mine["predicted"],
                  "verified_merit": [r["merit"] for r in mine["verified"]], "online_search_seconds": mine["online_search_seconds"],
                  "surrogate_cem_same_model": {key: out["surrogate_cem"][key] for key in ("predicted", "online_search_seconds")}
                  | {"verified_merit": [r["merit"] for r in out["surrogate_cem"]["verified"]]}}
    if selected is None:
        return None, None, detail
    return {key: selected["actions"][0][key] for key in dig.ACTION}, selected, detail


def run_mpc(config, output, method, seed, options=None, ensemble=None):
    assert method in METHODS, method
    output = Path(output)
    started = time.perf_counter()
    # Hashed at the start: the files on disk may change while a long episode runs.
    sources = planning.source_hashes()
    ensemble_sha256 = planning.file_sha256(ensemble) if ensemble else None      # surrogate_mpc reloads this file at every decision
    planner = planning.Planner(config, output)
    policy = planning.heuristic_policy(config, planner.target)
    decisions, stop = [], "cycle_budget"
    budget = config["episode"]["maximum_cycles"]
    search = planner.config.get("search", {})
    horizon = search.get("horizon_cycles")
    for index in range(budget):
        if horizon is not None:       # spec section 8: the plan never runs past the episode's cycle limit
            search["horizon_cycles"] = min(horizon, budget-index)
        begin = time.perf_counter()
        world_cycles = planner.ledger["world_cycles"]
        action, selected, detail = decide(planner, method, seed+index, options, ensemble, policy)
        latency = time.perf_counter()-begin
        entry = {"decision": index, "latency_seconds": latency, "newton_world_cycles_planning": planner.ledger["world_cycles"]-world_cycles,
                 "horizon_cycles": search.get("horizon_cycles"), "detail": detail, "plan": None if selected is None else selected["actions"],
                 "plan_merit": None if selected is None else selected["merit"], "executed_action": action, "executed": None}
        decisions.append(entry)
        if action is None:
            stop = "nothing_left_to_dig" if method == "heuristic" else "no_verified_plan"
            break
        entry["executed"] = planner.commit(action)
        hole = planner.hole
        print(f"{method} decision {index}: latency {latency:.0f} s, missing {hole['missing_volume_m3']:.5f} m3, "
              f"outside spoil {hole['limits']['material_outside_spoil_zone']['value']:.2f} kg, failures {hole['failure_reasons']}", flush=True)
        if not entry["executed"]["completed"]:
            stop = "executed_cycle_failed"
            break
        if hole["geometry_disposal_success"]:
            stop = "hole_passes"
            break
    if horizon is not None:
        search["horizon_cycles"] = horizon
    before = planner.hole
    final, fields, p99, held = planner.finish()
    executed = [d["executed"] for d in decisions if d["executed"] is not None]
    feasible = bool(executed) and all(row["completed"] for row in executed)
    settled = p99 <= config["tolerances"]["settled_p99_speed_m_s"]
    result = finite_json({
        "method": method, "seed": seed, "scene_seed": config["simulation"]["seed"], "worlds": planner.worlds,
        "stop_reason": stop, "executed_cycles": len(executed), "decisions": decisions,
        "final_hole": {key: final[key] for key in HOLE_KEYS},
        "final_material_outside_spoil_zone_kg": final["limits"]["material_outside_spoil_zone"]["value"],
        "final_limits": final["limits"],
        "hole_before_final_settle": {key: before[key] for key in HOLE_KEYS},
        "final_settle": {"seconds": config["episode"]["final_settle_s"], "p99_particle_speed_m_s": p99, "settled": settled},
        "feasible": feasible, "task_success": bool(feasible and settled and final["geometry_disposal_success"]),
        "estimated_pump_energy_j": float(sum(row["estimated_pump_energy_j"] for row in executed)),
        "energy_kind": "quasi-static estimate, not measured consumption",
        "decision_latency_seconds": [d["latency_seconds"] for d in decisions],
        "ledger": {**planner.ledger, "end_to_end_seconds": time.perf_counter()-started},
        "gpu_mempool_high_bytes": planning.pool_high(planner),
        "source_sha256": sources, "ensemble_sha256": ensemble_sha256})
    if planner.transitions:
        planning.save_transitions(planner.transitions, output/"transitions.npz", planner.dataset_extra())
    np.savez_compressed(output/"final_state.npz", initial_particles=planner.bed, particles=held["positions"][0],
                        particle_velocities=held["velocities"][0], particle_mass=held["mass"],
                        in_bucket=np.zeros(len(planner.bed), dtype=bool) if planner.carried is None else planner.carried)
    from .simulate import plot_terrain
    plot_terrain(final, fields, config, output/"final_terrain.png", f"{method}, {len(executed)} cycles")
    write_json(output/"config.json", config)
    write_json(output/"mpc.json", result)
    return result


def reexecute(run, output, override=None):
    """Run an episode's executed actions again, in world 0 of the same number of worlds, with particle
    snapshots on, and save every cycle for `replay --record`. World 0 restores exactly and does not depend
    on the other worlds, so the final metrics must equal the original run's; the differences are returned.

    With `override` (merged over the run's configuration, for example finer numerics) the same actions are
    replayed open loop under other settings. Each stroke still takes its entry height from the terrain it
    meets, as in the original. The result is then a sensitivity check: `identical` is None and the final
    hole and task outcome are reported next to the original's. No particle snapshots or cycle folders are
    saved then: at finer spacings they would take gigabytes per episode."""
    import json
    from .episode import cycle_metrics
    from .simulate import plot_terrain, save_cycle
    run, output = Path(run), Path(output)
    original = json.loads((run/"mpc.json").read_text())
    config = json.loads((run/"config.json").read_text())
    if override:
        from newton_demo.earth_articulated.config import merge
        config = merge(config, override)
    config["visualization"]["record_particles"] = not override
    planner = planning.Planner(config, output)
    rows = []
    for index, decision in enumerate(d for d in original["decisions"] if d["executed"] is not None):
        row = planner.commit(decision["executed_action"])
        record, reference = planner.last["record"], planner.last["references"][0]
        label = f"{original['method']} cycle {index+1}"
        if not override:
            save_cycle(output, f"cycle_{index+1:02d}", config, reference, record, cycle_metrics(record, reference, config, 0), label,
                       extra={"statics": np.array(planner.episode.statics, dtype=float), "initial_particles": planner.bed})
        rows.append({key: row[key] for key in ("completed", "missing_volume_m3", "material_outside_spoil_zone_kg", "estimated_pump_energy_j")})
    final, fields, p99, held = planner.finish()
    plot_terrain(final, fields, config, output/"final_terrain.png", f"{original['method']}, re-executed")
    difference = {key: abs(final[key]-original["final_hole"][key]) for key in ("missing_volume_m3", "over_excavation_volume_m3",
                                                                              "spoil_net_gain_kg", "other_ground_net_gain_kg")}
    settled = p99 <= config["tolerances"]["settled_p99_speed_m_s"]
    feasible = bool(rows) and all(row["completed"] for row in rows)
    result = finite_json({"source": str(run), "override": override, "cycles": rows, "final_hole_absolute_difference": difference,
                          "identical": None if override else all(value == 0 for value in difference.values()),
                          "final_hole": {key: final[key] for key in HOLE_KEYS},
                          "final_material_outside_spoil_zone_kg": final["limits"]["material_outside_spoil_zone"]["value"],
                          "settled": settled, "feasible": feasible,
                          "task_success": bool(feasible and settled and final["geometry_disposal_success"]),
                          "original_task_success": original["task_success"], "original_final_hole": original["final_hole"]})
    write_json(output/"reexecution.json", result)
    return result
