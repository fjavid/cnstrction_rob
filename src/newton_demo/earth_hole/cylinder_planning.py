"""Cylinder planners: persistent execution, candidate-local removal and counted Newton work."""

import copy
import json
import time
from pathlib import Path

import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import dig, heuristic, motion, planning
from .cylinder_episode import ENERGY_KIND, outline_clearance
from .episode import cycle_metrics, joint_field
from .machine import forward
from .metrics import cylinder_fill, cylinder_score
from .removal import dig_step, rest


def require_weight(config):
    if config["search"].get("cylinder_fill_penalty_weight") is None:
        raise ValueError("Set search.cylinder_fill_penalty_weight to the user-approved pilot value before running CEM")


def stroke(action, fields, target, config, yaw):
    """Build against this candidate's terrain, with the heuristic's entry retries and bite guard."""
    grid, arm = fields["grid"], config["excavator"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*grid["spacing"] for a in (0, 1)]
    strips = {"weights": {"x": x, "y": y}, "final_surface": fields["final_surface"]}
    wide = dict(config, excavator=dict(arm, bucket_size_m=[arm["bucket_size_m"][0],
                arm["bucket_size_m"][1]+2*arm["wall_thickness_m"], arm["bucket_size_m"][2]]))
    band, along = heuristic.strip(strips, action["yaw_rad"], wide)
    run = band & (along >= action["end_radius_m"]) & (along <= action["end_radius_m"]+action["run_m"])
    assert run.any(), "stroke outside the terrain"
    shoulder = np.percentile(np.minimum(fields["final_surface"][run], target["surface_z_m"]), 90)
    assert action["bottom_z_m"] >= shoulder-heuristic.LIP_DEPTH_MAX_M-1e-12, "bite exceeds 75 mm"
    top, profile = heuristic.stroke_for(action, strips, wide)
    for angle in (35., 45., 50.):
        phases = dig.cycle_without_dump(config, action, top, yaw, entry_rad=np.radians(angle))
        first = phases[1]["points"][0]
        assert first[1] >= np.interp(first[0], profile[:, 0], profile[:, 1])+.01-1e-12, "entry clearance below 10 mm"
        try:
            reference = motion.build(phases, config)
        except AssertionError:
            if angle == 50.:
                raise
            continue
        break
    intrusion = float(dig.plate_intrusion(reference["pose"], config, profile).max())
    assert intrusion <= dig.PLATE_INTRUSION_LIMIT_M, "plate intrusion"
    assert outline_clearance(reference["pose"], config)["clear"], "outline clearance"
    return reference, {**action, "top_z_m": top, "entry_angle_deg": angle}


def run_plans(planner, plans, horizon, source, keep_going):
    from .cylinder_collection import NoisyHeuristic
    assert len(plans) <= planner.worlds
    given = len(plans)
    plans = list(plans)+[None]*(planner.worlds-given)
    planner.restore(branch=sum(plan is not None for plan in plans) > 1)
    episode, config = planner.episode, planner.config
    # Reconstruct from the restored flags, never from the last candidate's mask.
    removed = ~episode.active_particles()
    fields, holes = [planner.fields]*planner.worlds, [planner.hole]*planner.worlds
    active = [plan is not None for plan in plans]
    rows = [{"actions": [], "cycles": [], "completed": value, "notes": []} for value in active]
    sources = [source]*planner.worlds if isinstance(source, str) else list(source)
    run_id = len({t["run"] for t in planner.transitions})
    for index in range(horizon or config["search"]["horizon_cycles"]):
        if keep_going and not any(active):
            break
        attempted = active.copy()
        yaws = episode.state0.joint_q.numpy().reshape(planner.worlds, 4)[:, 0].copy()
        references, held, actions = [], [], []
        for world, plan in enumerate(plans):
            pose = [*config["motion"]["park_pose"][:3], float(yaws[world])]
            reference = motion.build([{"name": "hold", "duration_s": float(planner.hold["times"][-1]),
                                       "points": [pose, pose]}], config)
            idle = True
            action = None
            if active[world]:
                if isinstance(plan, NoisyHeuristic):
                    plan.yaw = float(yaws[world])
                action = plan(index, fields[world], holes[world]) if callable(plan) else plan[index]
                try:
                    assert action is not None, "no stroke"
                    reference, details = stroke(action, fields[world], planner.target, config, yaws[world])
                except AssertionError as error:
                    rows[world]["completed"], active[world] = False, keep_going
                    rows[world]["notes"].append(f"cycle {index+1}: {error}")
                else:
                    rows[world]["actions"].append(details)
                    action = details
                    idle = False
            references.append(reference)
            held.append(idle)
            actions.append(action)
        records, movements, checks, kg = dig_step(episode, references, removed)
        episode.mpm.check_sparse_grid_rebuild_status()
        ledger = planner.ledger
        ledger["cycles_run"] += 1
        ledger["world_cycles"] += planner.worlds  # Includes rejected/idle slots and all execution companion worlds.
        key = "execution_world_cycles" if source == "execute" else "candidate_world_cycles"
        ledger[key] = ledger.get(key, 0)+planner.worlds
        ledger["cycle_wall_seconds"] += records["stepping_seconds"]
        ledger["world_simulated_seconds"] += planner.worlds*sum(
            len(records[key]["history"])*config["simulation"]["control_dt_s"]
            for key in ("dig", "rest_before", "rest_after"))
        write_json(planner.output/"planning_ledger.json", finite_json(ledger))
        after = records["rest_after"]
        for world, plan in enumerate(plans):
            if plan is None or (keep_going and not attempted[world]):
                continue
            started = time.perf_counter()
            before, before_hole = fields[world], holes[world]
            hole, fields[world] = cylinder_fill(planner.bed, after["particles"][world], planner.masses, config, removed[world])
            ledger["metric_seconds"] += time.perf_counter()-started
            holes[world] = hole
            planner.masks[world] = removed[world].copy()
            poses = [forward(np.vstack([joint_field(records[key]["history"][:, world], "q"),
                                        records[key]["final_q"][world]]), config)
                     for key in ("dig", "rest_before", "rest_after")]
            clearance = outline_clearance(np.concatenate(poses), config)
            movement, check = movements[world], checks[world]
            if held[world]:
                # A rejected stroke rests an empty bucket, just like removal's
                # holds: zero moving-body impulse cannot normalize bed drift.
                dig_valid = not set(check["dig"]["invalid_reasons"])-{"unaccounted_soil_momentum"}
                check = dict(check, valid_physics=dig_valid and check["rest_valid_physics"])
            feasible = movement["feasible"] and clearance["clear"] and not held[world]
            ok = feasible and check["valid_physics"] and check["settled"]
            if not ok:
                rows[world]["completed"] = False
                active[world] = keep_going and check["valid_physics"]
            planner.transitions.append(planning.transition(
                before, fields[world], before_hole, hole, dict(movement, feasible=feasible), check,
                actions[world], held[world], sources[world], run_id, world, index,
                cylinder=True, scene_seed=config["simulation"]["seed"]))
            if isinstance(plan, NoisyHeuristic) and not held[world]:
                plan.observe(movement)
            rows[world]["cycles"].append({"motion": movement, "soil_checks": check, "held": held[world],
                "feasible": feasible, "valid_physics": check["valid_physics"], "settled": check["settled"],
                "actual_clearance": clearance, "removed_mass_kg": float(kg[world]),
                "estimated_pump_energy_j": movement["estimated_pump_energy_j"],
                "cylinder_fill_fraction": hole["cylinder_fill_fraction"]})
            if isinstance(plan, NoisyHeuristic):
                rows[world]["cycles"][-1].update(load_limit_retries=plan.load_limit_retries,
                    planned_load_limit_l_m=plan.planned_load_limit, next_load_limit_l_m=plan.load_limit)
        # A timeout still leaves the full charge for every completed simulation batch.
        write_json(planner.output/"planning_ledger.json", finite_json(ledger))
        if keep_going:
            planning.save_transitions(planner.transitions, planner.output/"transitions.npz",
                                      planner.dataset_extra(), cylinder=True)
    for world, row in enumerate(rows[:given]):
        if plans[world] is None:
            continue
        energy = sum(c["estimated_pump_energy_j"] for c in row["cycles"])
        row.update(world=world, hole=holes[world], cylinder_fill_fraction=holes[world]["cylinder_fill_fraction"],
                   removed_mass_kg=sum(c["removed_mass_kg"] for c in row["cycles"]), estimated_pump_energy_j=energy)
        row["merit"] = cylinder_score(energy, row["cylinder_fill_fraction"], config)+(0 if row["completed"] else planning.FAILED)
    planner.last = {"fields": fields, "holes": holes, "record": after, "records": records,
                    "references": references, "movements": movements, "removed": removed.copy()}
    return rows[:given]


def finish(planner):
    from .simulate import soil_checks
    planner.restore(branch=False)
    episode, config = planner.episode, planner.config
    yaws = episode.state0.joint_q.numpy().reshape(planner.worlds, 4)[:, 0]
    started = time.perf_counter()
    record, references = rest(episode, config, yaws, config["episode"]["final_settle_s"])
    planner.ledger["final_settle_seconds"] = time.perf_counter()-started
    removed = ~episode.active_particles()
    movement = cycle_metrics(record, references[0], config)
    checks = soil_checks(record, config, 0, removed_mass_kg=float(removed.sum()*record["particle_mass"]))
    # The same resting-bucket exception as dig_step: its zero moving-body
    # impulse cannot normalize the bed's residual momentum.
    valid = not set(checks["invalid_reasons"])-{"unaccounted_soil_momentum"}
    planner.final_rest = {"motion": movement, "soil_checks": checks,
                          "feasible": movement["feasible"], "valid_physics": valid}
    planner.ledger["final_settle_world_simulated_seconds"] = planner.worlds*len(record["history"])*config["simulation"]["control_dt_s"]
    hole, fields = cylinder_fill(planner.bed, record["particles"][0], planner.masses, config, removed[0])
    speeds = np.linalg.norm(record["particle_velocities"][0][~removed[0]], axis=1)
    held = {"positions": record["particles"], "velocities": record["particle_velocities"],
            "mass": record["particle_mass"], "removed": removed}
    return hole, fields, float(np.percentile(speeds, 99)) if len(speeds) else 0., held


def report(output):
    """Scalar report also works after interruption, from the committed decisions and latest charge."""
    output = Path(output)
    run = json.loads((output/"episode.json").read_text())
    decisions = [json.loads(path.read_text()) for path in sorted((output/"decisions").glob("*.json"))]
    executed = [row["executed"] for row in decisions if row["executed"] is not None]
    terminal = json.loads((output/"terminal.json").read_text()) if (output/"terminal.json").exists() else None
    final = terminal["hole"] if terminal else (executed[-1]["hole"] if executed else run["initial_hole"])
    cycles = [row["cycles"][0] for row in executed]
    energy = sum(row["estimated_pump_energy_j"] for row in executed)
    final_rest = terminal.get("final_rest") if terminal else None
    if final_rest:
        energy += final_rest["motion"]["estimated_pump_energy_j"]
    removed = final["removed_mass_kg"]
    feasible, valid = all(c["feasible"] for c in cycles), all(c["valid_physics"] for c in cycles)
    if final_rest:
        feasible &= final_rest["feasible"]
        valid &= final_rest["valid_physics"]
    result = {"method": run.get("method", "cem_mpc"), "complete": terminal is not None, "worlds": run["config"]["simulation"]["world_count"],
              "stop_reason": terminal["stop_reason"] if terminal else "partial_saved_decisions",
              "executed_cycles": len(executed), "cycle_budget": run["config"]["episode"]["maximum_cycles"],
              "decisions": decisions, "final_hole": final, "feasible": feasible, "valid_physics": valid,
              "task_success": bool(executed and feasible and valid and terminal and terminal["settled"] and final["passed"]),
              "estimated_pump_energy_j": energy, "removed_mass_kg": removed,
              "estimated_energy_per_kg_removed_j": energy/removed if removed else None, "energy_kind": ENERGY_KIND,
              "final_rest": final_rest, "ledger": json.loads((output/"planning_ledger.json").read_text()),
              "source_sha256": run["source_sha256"]}
    if result["method"] == "heightnet_mpc":
        from .heightnet_planning import ranking_summary
        result["ranking_gate"] = ranking_summary(decisions)
        result["model"] = run["model"]
        # A partial/interrupted report is useful evidence, not a completed pilot.
        result["pilot_gate_passed"] = bool(terminal and result["ranking_gate"]["ranks_better_than_chance"])
    write_json(output/"summary.json", finite_json(result))
    return result


def run_episode(config, output, seed=0, *, heightnet_model=None):
    require_weight(config)
    config, output = copy.deepcopy(config), Path(output)
    assert not (output/"episode.json").exists(), "Use a fresh output folder"
    started = time.perf_counter()
    model_info = {}
    if heightnet_model is not None:
        begin = time.perf_counter()
        import hashlib
        from . import heightnet, heightnet_planning
        assert config["search"]["horizon_cycles"] == 1, "HeightNet plans one trained cycle at a time"
        heightnet.torch.set_num_threads(4)
        ensemble, _ = heightnet.load_ensemble(heightnet_model, device="cpu")
        model_info = {"method": "heightnet_mpc", "model": {
            "path": str(Path(heightnet_model).resolve()),
            "sha256": hashlib.sha256((Path(heightnet_model)/"ensemble.pt").read_bytes()).hexdigest(),
            "members": len(ensemble.members), "device": "cpu", "threads": 4}}
        model_seconds = time.perf_counter()-begin
    sources = planning.source_hashes()  # Includes the learned modules after their import.
    planner = planning.Planner(config, output)
    if heightnet_model is not None:
        planner.ledger.update(model_load_seconds=model_seconds, online_search_seconds=0.,
                              model_plan_evaluations=0, model_member_evaluations=0,
                              newton_verification_seconds=0.)
    (output/"decisions").mkdir()
    write_json(output/"config.json", config)
    write_json(output/"episode.json", {"config": config, "seed": seed, "initial_hole": planner.hole,
               "source_sha256": sources, "energy_kind": ENERGY_KIND, **model_info})
    write_json(output/"planning_ledger.json", planner.ledger)
    budget, horizon = config["episode"]["maximum_cycles"], config["search"]["horizon_cycles"]
    stop = "cycle_budget"
    for index in range(budget):
        config["search"]["horizon_cycles"] = min(horizon, budget-index)
        begin, before = time.perf_counter(), planner.ledger["world_cycles"]
        if heightnet_model is None:
            selected, history, rejected = planning.cem_open(planner, seed+index)
            detail = {"history": history, "analytic_rejections": rejected}
        else:
            selected, detail = heightnet_planning.decide(planner, ensemble, seed+index)
        decision = {"decision": index, "horizon_cycles": config["search"]["horizon_cycles"],
                    "latency_seconds": time.perf_counter()-begin,
                    "newton_world_cycles_planning": planner.ledger["world_cycles"]-before,
                    **detail, "selected_plan": selected,
                    "executed_action": None, "executed": None}
        if selected is None:
            stop = "no_verified_plan"
        else:
            action = {key: selected["actions"][0][key] for key in dig.ACTION}
            decision["executed_action"] = action
            decision["executed"] = planner.commit(action)
            cycle = decision["executed"]["cycles"][0]
            if not cycle["valid_physics"]:
                stop = "invalid_physics"
            elif not cycle["settled"]:
                stop = "soil_not_settled"
            elif planner.hole["passed"]:
                stop = "hole_passes"
        write_json(output/"decisions"/f"{index+1:03d}.json", finite_json(decision))
        report(output)
        name = "HeightNet" if heightnet_model is not None else "CEM"
        print(f"{name} decision {index+1}: {stop}, fill {planner.hole['cylinder_fill_fraction']:.4f}, "
              f"{planner.ledger['world_cycles']} world-cycles", flush=True)
        if stop != "cycle_budget":
            break
    config["search"]["horizon_cycles"] = horizon
    if stop == "invalid_physics":
        # Do not advance an invalid simulation just to produce a final hold.
        record = planner.last["record"]
        hole, speed = planner.hole, float("inf")
        held = {"positions": record["particles"], "removed": planner.last["removed"], "mass": record["particle_mass"]}
        planner.final_rest = None
    else:
        hole, _, speed, held = planner.finish()
    planner.ledger["end_to_end_seconds"] = time.perf_counter()-started
    write_json(output/"planning_ledger.json", finite_json(planner.ledger))
    write_json(output/"terminal.json", finite_json({"hole": hole, "stop_reason": stop,
               "settled": speed <= config["tolerances"]["settled_p99_speed_m_s"], "p99_particle_speed_m_s": speed,
               "final_rest": planner.final_rest}))
    np.savez_compressed(output/"final_state.npz", initial_particles=planner.bed, particles=held["positions"][0],
                        removed=held["removed"][0], particle_mass=held["mass"])
    return report(output)


def reexecute(run, output):
    """Record only executed cycles, in the original number of worlds; charge this replay separately."""
    from .simulate import save_cycle
    run, output = Path(run), Path(output)
    original = json.loads((run/"summary.json").read_text())
    config = json.loads((run/"config.json").read_text())
    config["visualization"]["record_particles"] = True
    planner = planning.Planner(config, output)
    differences = []
    for index, decision in enumerate(row for row in original["decisions"] if row["executed"] is not None):
        row = planner.commit(decision["executed_action"])
        differences.append({key: row[key]-decision["executed"][key]
                            for key in ("cylinder_fill_fraction", "removed_mass_kg", "estimated_pump_energy_j")})
        last = planner.last
        for step, (key, reference, movement) in enumerate([
            ("dig", last["references"][0], last["movements"][0]["dig"]),
            ("rest_before", last["records"]["hold_references"][0], last["movements"][0]["rests"][0]),
            ("rest_after", last["records"]["hold_references"][0], last["movements"][0]["rests"][1])]):
            save_cycle(output, f"cycle_{index+1:03d}_{step}_{key}", config, reference, last["records"][key], movement,
                       f"Cylinder {original.get('method', 'cem_mpc')}, cycle {index+1}, {key}",
                       extra={"statics": np.array(planner.episode.statics), "initial_particles": planner.bed})
    result = {"identical": all(value == 0 for row in differences for value in row.values()),
              "cycle_differences": differences, "ledger": planner.ledger, "source": str(run),
              "pool_high_bytes": planning.pool_high(planner)}
    write_json(output/"reexecution.json", finite_json(result))
    return result
