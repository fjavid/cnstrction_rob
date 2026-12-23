"""Direct Newton CEM over open-loop sequences of dig cycles, against the frozen heuristic (Batch 8).

A plan is `horizon` dig actions (`dig.ACTION`), each run through the common stroke template
(`dig.cycle`): approach, cut, curl, swing, dump and return. The parameters are fixed before the
plan runs; only the entry height of each stroke is read from the terrain the plan's own earlier
cycles left, as the heuristic does (`heuristic.stroke_for`).

One multi-world episode settles the bed once and saves it (`branching.save`). Every generation
restores that state, copies world 0 into all worlds (`branching.branch`) and runs one candidate
plan per world. A candidate whose stroke the reference builder or the plate screen rejects holds
the park pose for that cycle and is marked failed; so is one with an infeasible or invalid cycle.
Failed candidates guide the search through a penalty but are never selected. The selected plan is
then executed from the saved state in world 0, which restores exactly, and the heuristic runs from
the same state in world 0 for the paired comparison. Every cycle run, every rejected sample, and
the save, load and branch times are counted.

The merit of a finished plan, lower is better, is the remaining required volume, the
over-excavation and the soil outside the spoil zone, each as a fraction of the required amount,
plus `energy_weight` times the estimated pump energy over `horizon * energy_ref_j_per_cycle`.
Energy is a quasi-static estimate, not measured consumption.

Cylinder configs select `cylinder_planning`: dump-free cycles with removal in each
candidate world and the configured energy-plus-cylinder-fill score. First-study
configs retain the merit and full cycle above.
"""

import hashlib
import time
from pathlib import Path

import numpy as np

from newton_demo.common import ROOT, write_json
from newton_demo.earth_articulated.metrics import finite_json

from . import branching, dig, heuristic, motion
from .episode import Episode, cycle_metrics
from .simulate import soil_checks

FAILED = 1e3


def unit_bounds(config, target):
    """Lower and upper bound of each action parameter, per cycle, from the target and the machine."""
    arm, search = config["excavator"], config["search"]
    axis = np.asarray(arm["swing_axis_xy_m"])
    centre = np.asarray(target["footprint"]["center_xy_m"])-axis
    yaw, middle = float(np.arctan2(centre[1], centre[0])), float(np.hypot(*centre))
    half = .5*max(target["footprint"]["size_m"])
    cylinder = "cylinder_fill_fraction" in config["tolerances"]
    near = (middle-half-heuristic.CYLINDER_FLOOR_SWEEP_M if cylinder else
            middle-half-target["top_margin_m"]+heuristic.PUSH_MARGIN_M)
    span = float(np.arcsin(half/middle)) if cylinder else search["yaw_span_rad"]
    bottom = target["bottom_z_m"]
    return np.array([[yaw-span, yaw+span],
                     [near, middle+half-heuristic.RUN_MIN_M],
                     [heuristic.RUN_MIN_M, heuristic.RUN_MAX_M],
                     [bottom+search["lip_above_bottom_m"][0], bottom+search["lip_above_bottom_m"][1]]])


def actions_of(unit, bounds):
    values = bounds[:, 0]+np.asarray(unit).reshape(-1, len(dig.ACTION))*np.diff(bounds, axis=1)[:, 0]
    return [dict(zip(dig.ACTION, map(float, row))) for row in values]


def screen(actions, config, surface):
    """Analytic check of every stroke on flat ground at the initial surface; raises AssertionError."""
    if "cylinder_fill_fraction" in config["tolerances"]:
        # Later strokes meet their own changed terrain. Screen them there,
        # not against the untouched bed (which would exclude deep plans).
        return
    for action in actions:
        motion.build(dig.cycle(config, action, surface), config)


def merit(labels, search):
    value = (labels["missing_volume_m3"]+labels["over_excavation_volume_m3"])/labels["required_volume_m3"] \
        + labels["material_outside_spoil_zone_kg"]/labels["required_mass_kg"] \
        + search["energy_weight"]*labels["estimated_pump_energy_j"]/(search["horizon_cycles"]*search["energy_ref_j_per_cycle"])
    return float(value if labels["completed"] else FAILED+value)


class Planner:
    """The planning episode: one settled bed, saved, and the worlds that evaluate plans from it."""

    def __init__(self, config, output):
        from .metrics import evaluate_hole
        self.cylinder = "cylinder_fill_fraction" in config["tolerances"]
        if self.cylinder:
            from .cylinder_planning import require_weight
            require_weight(config)
        self.config, self.output = config, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.worlds = config["simulation"]["world_count"]
        started = time.perf_counter()
        self.episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
        initial = self.episode.settle(config["simulation"]["settle_s"])
        self.bed = initial["positions"][0].copy()
        self.masses = np.full(len(self.bed), initial["mass"])
        self.saved, save_seconds = branching.save(self.episode)
        if self.cylinder:
            from .metrics import cylinder_fill
            self.hole, self.fields = cylinder_fill(self.bed, self.bed, self.masses, config)
            # All candidates originate from world 0's settled bed.
            self.episode.removal_surface_z_m = np.full(self.worlds, self.hole["target"]["surface_z_m"])
        else:
            self.hole, self.fields = evaluate_hole(self.bed, self.bed, self.masses, config)
        self.target = self.hole["target"]
        self.settled_thickness = column_thickness(self.fields)
        # Every stroke cycle has the same phase durations, so a hold of that length lines up with them.
        middle = actions_of(np.full(len(dig.ACTION), .5), unit_bounds(config, self.target))[0]
        cycle = dig.cycle_without_dump if self.cylinder else dig.cycle
        duration = float(motion.build(cycle(config, middle, self.target["surface_z_m"]), config)["times"][-1])
        park = config["motion"]["park_pose"]
        self.hold = motion.build([{"name": "hold", "duration_s": duration, "points": [park, park]}], config)
        self.ledger = {"setup_seconds": self.episode.setup_seconds, "settle_and_save_seconds": time.perf_counter()-started,
                       "save_seconds": save_seconds, "load_seconds": 0., "branch_seconds": 0., "cycles_run": 0,
                       "world_cycles": 0, "world_simulated_seconds": 0., "cycle_wall_seconds": 0., "metric_seconds": 0.,
                       "snapshot_bytes": self.saved["bytes"]}
        self.transitions = []      # one per world and cycle run: the surrogate's training data (Batch 9)
        self.masks, self.carried = {}, None    # particles in the bucket after each world's last cycle; at the decision state

    def restore(self, branch):
        self.ledger["load_seconds"] += branching.load(self.episode, self.saved)
        if branch:
            self.ledger["branch_seconds"] += branching.branch(self.episode, 0)["seconds"]

    def measure(self, record, world):
        from .metrics import evaluate_hole
        from .simulate import bucket_mask
        started = time.perf_counter()
        final = record["particles"][world]
        mask = bucket_mask(final, record["body_poses"][-1, world, 3], self.config)
        hole, fields = evaluate_hole(self.bed, final, self.masses, self.config, in_bucket=mask)
        self.ledger["metric_seconds"] += time.perf_counter()-started
        self.masks[world] = mask
        return hole, fields

    def run(self, plans, horizon=None, source="plan", keep_going=False):
        """Run one plan per world from the saved state (world 0 exact, the others branched).

        `plans[w]` is a list of actions, or a callable (cycle index, fields, hole) -> action for a
        policy such as the heuristic, or None to hold. Returns one row per given plan, and appends one
        transition per world and cycle to `self.transitions`, tagged with `source`. A world whose
        cycle fails holds for the rest of the run; with `keep_going` (data collection) it keeps
        digging after a rejected stroke or an infeasible cycle, and stops only on invalid physics.
        """
        if self.cylinder:
            from .cylinder_planning import run_plans
            return run_plans(self, plans, horizon, source, keep_going)
        assert len(plans) <= self.worlds
        given = len(plans)
        plans = list(plans)+[None]*(self.worlds-len(plans))
        self.restore(branch=sum(plan is not None for plan in plans) > 1)
        horizon = horizon or self.config["search"]["horizon_cycles"]
        run_id = len({t["run"] for t in self.transitions})
        rows = [{"actions": [], "cycles": [], "completed": plan is not None, "notes": []} for plan in plans]
        active = [plan is not None for plan in plans]
        fields, holes = [self.fields]*self.worlds, [self.hole]*self.worlds
        for index in range(horizon):
            references = []
            for world, plan in enumerate(plans):
                row, reference = rows[world], self.hold
                if active[world]:
                    action = plan(index, fields[world], holes[world]) if callable(plan) else plan[index]
                    if action is None:
                        row["completed"] = active[world] = False
                        row["notes"].append(f"cycle {index+1}: no stroke")
                    else:
                        top, profile = heuristic.stroke_for(action, fields[world], self.config)
                        try:
                            reference = motion.build(dig.cycle(self.config, action, top), self.config)
                            stroke = np.isin(reference["phase"], [1, 2])
                            planned = float(dig.plate_intrusion(reference["pose"][stroke], self.config, profile).max())
                            assert planned <= dig.PLATE_INTRUSION_LIMIT_M, f"plate {1e3*planned:.0f} mm below its own cut"
                        except AssertionError as error:
                            reference = self.hold
                            row["completed"], active[world] = False, keep_going
                            row["notes"].append(f"cycle {index+1}: {error}")
                        row["actions"].append({**action, "top_z_m": top})
                references.append(reference)
            record = self.episode.run_cycle(references)
            self.ledger["cycles_run"] += 1
            self.ledger["world_cycles"] += self.worlds
            self.ledger["cycle_wall_seconds"] += record["wall_seconds"]
            self.ledger["world_simulated_seconds"] += self.worlds*float(references[0]["times"][-1])
            for world in range(self.worlds):
                row = rows[world]
                if plans[world] is None:
                    continue
                before, before_hole = fields[world], holes[world]
                hole, fields[world] = self.measure(record, world)
                holes[world] = hole
                metrics = cycle_metrics(record, references[world], self.config, world)
                checks = soil_checks(record, self.config, world)
                self.transitions.append(transition(before, fields[world], before_hole, hole, metrics, checks,
                                                   row["actions"][-1] if row["actions"] and len(row["actions"]) == index+1 else None,
                                                   references[world] is self.hold, source, run_id, world, index))
                ok = references[world] is not self.hold and metrics["feasible"] and checks["valid_physics"]
                if references[world] is not self.hold and not ok:
                    row["completed"], active[world] = False, keep_going and checks["valid_physics"]
                    row["notes"].append(f"cycle {index+1}: " + ",".join(metrics["failure_reasons"]+checks["invalid_reasons"]))
                torque = np.abs(metrics["peak_delivered_torque_nm"])
                row["cycles"].append({"estimated_pump_energy_j": metrics["estimated_pump_energy_j"], "feasible": metrics["feasible"],
                                      "valid_physics": checks["valid_physics"], "peak_delivered_torque_nm": torque.tolist(),
                                      "maximum_tracking_error_m": metrics["maximum_tracking_error_m"], "held": references[world] is self.hold,
                                      "spoil_net_gain_kg": hole["spoil_net_gain_kg"], "missing_volume_m3": hole["missing_volume_m3"]})
        for world, row in enumerate(rows):
            if plans[world] is None:
                continue
            hole = holes[world]
            row.update({key: hole[key] for key in ("missing_volume_m3", "over_excavation_volume_m3", "required_volume_m3",
                                                    "required_mass_kg", "spoil_net_gain_kg", "other_ground_net_gain_kg",
                                                    "required_origin_in_ring_kg", "bottom_coverage_fraction", "compaction_volume_m3",
                                                    "failure_reasons")})
            row["material_outside_spoil_zone_kg"] = hole["limits"]["material_outside_spoil_zone"]["value"]
            row["estimated_pump_energy_j"] = float(sum(c["estimated_pump_energy_j"] for c in row["cycles"]))
            row["peak_delivered_torque_nm"] = np.max([c["peak_delivered_torque_nm"] for c in row["cycles"]], axis=0).tolist()
            row["merit"] = merit(row, self.config["search"])
            row["world"] = world
        self.last = {"fields": fields, "holes": holes, "record": record, "references": references}
        return rows[:given]

    def dataset_extra(self):
        """What a transitions file needs besides the transitions: the grid and the settled bed's mass map."""
        extra = {"grid_lo": self.fields["grid"]["lo"], "grid_spacing": self.fields["grid"]["spacing"],
                 "settled_thickness": self.settled_thickness}
        if self.cylinder:
            extra.update(settled_surface=self.fields["initial_surface"].astype(np.float32),
                         energy_kind="quasi-static estimate, not measured consumption")
        else:
            extra["scene_seed"] = self.config["simulation"]["seed"]
        return extra

    def commit(self, action):
        """Execute one cycle in world 0 from the decision state and make its end the new decision state.

        World 0 restores exactly, so this is the cycle the uninterrupted execution would run. The other
        worlds hold; their state is overwritten by the next branch.
        """
        row, = self.run([[action]], horizon=1, source="execute")
        # The old checkpoint is dead once run() restored from it; keeping it doubled checkpoint peak memory (2 x 7.31 GB).
        self.saved = None
        self.saved, seconds = branching.save(self.episode)
        self.ledger["save_seconds"] += seconds
        self.fields, self.hole, self.carried = self.last["fields"][0], self.last["holes"][0], self.masks[0]
        return row

    def finish(self):
        """Restore the decision state, let it rest `final_settle_s` with the machine parked and measure world 0,
        as the heuristic episode ends (`simulate.simulate_heuristic`). Returns (hole, fields, p99 speed)."""
        from .metrics import evaluate_hole
        if self.cylinder:
            from .cylinder_planning import finish
            return finish(self)
        self.restore(branch=False)
        started = time.perf_counter()
        held = self.episode.settle(self.config["episode"]["final_settle_s"])
        self.ledger["final_settle_seconds"] = time.perf_counter()-started
        hole, fields = evaluate_hole(self.bed, held["positions"][0], self.masses, self.config, in_bucket=self.carried)
        return hole, fields, float(np.percentile(np.linalg.norm(held["velocities"][0], axis=1), 99)), held


def pool_high(planner):
    """Warp's device pool high-water mark in bytes, or None off the GPU."""
    import warp as wp
    device = wp.get_device(planner.episode.device)
    return int(wp.get_mempool_used_mem_high(device)) if device.is_cuda else None


def column_thickness(fields):
    """Soil per metric column as a thickness at bulk density [m]: the column's mass map."""
    return (fields["final_ratio"].sum(axis=2)*fields["grid"]["spacing"]).astype(np.float32)


def transition(before, after, before_hole, after_hole, metrics, checks, action, held, source, run, world, index,
               *, cylinder=False, scene_seed=None):
    torque = np.abs(metrics["peak_delivered_torque_nm"])
    if cylinder:
        return {"source": source, "run": run, "world": world, "cycle": index, "held": held,
                "scene_seed": scene_seed, "hole_depth_m": before_hole["target"]["depth_m"],
                "action": None if action is None else [action[key] for key in dig.ACTION]+[action.get("top_z_m", np.nan)],
                "thickness_before": column_thickness(before), "thickness_after": column_thickness(after),
                "surface_before": before["final_surface"].astype(np.float32),
                "surface_after": after["final_surface"].astype(np.float32),
                "height_before": (before["final_surface"]-before["initial_surface"]).astype(np.float32),
                "height_after": (after["final_surface"]-after["initial_surface"]).astype(np.float32),
                "labels": {"estimated_pump_energy_j": metrics["estimated_pump_energy_j"],
                           "peak_boom_torque_nm": float(torque[1]), "peak_stick_torque_nm": float(torque[2]),
                           "peak_bucket_torque_nm": float(torque[3]),
                           "removed_mass_kg": after_hole["removed_mass_kg"]-before_hole["removed_mass_kg"],
                           "cylinder_fill_before": before_hole["cylinder_fill_fraction"],
                           "cylinder_fill_after": after_hole["cylinder_fill_fraction"],
                           "feasible": float(metrics["feasible"]), "valid_physics": float(checks["valid_physics"])}}
    return {"source": source, "run": run, "world": world, "cycle": index, "held": held,
            "action": None if action is None else [action[key] for key in (*dig.ACTION, "top_z_m")],
            "thickness_before": column_thickness(before), "thickness_after": column_thickness(after),
            "surface_before": before["final_surface"].astype(np.float32), "surface_after": after["final_surface"].astype(np.float32),
            "labels": {"estimated_pump_energy_j": metrics["estimated_pump_energy_j"], "peak_boom_torque_nm": float(torque[1]),
                       "peak_stick_torque_nm": float(torque[2]), "peak_bucket_torque_nm": float(torque[3]),
                       "maximum_tracking_error_m": metrics["maximum_tracking_error_m"],
                       "spoil_gain_kg": after_hole["spoil_net_gain_kg"]-before_hole["spoil_net_gain_kg"],
                       "missing_change_m3": after_hole["missing_volume_m3"]-before_hole["missing_volume_m3"],
                       "over_change_m3": after_hole["over_excavation_volume_m3"]-before_hole["over_excavation_volume_m3"],
                       "misplaced_change_kg": after_hole["limits"]["material_outside_spoil_zone"]["value"]
                       - before_hole["limits"]["material_outside_spoil_zone"]["value"],
                       "feasible": float(metrics["feasible"]), "valid_physics": float(checks["valid_physics"])}}


def save_transitions(transitions, path, extra=None, *, cylinder=False):
    """Transitions as arrays in one .npz; the label names and sources go with them."""
    names = list(transitions[0]["labels"])
    cylinder_arrays = {key: np.stack([t[key] for t in transitions]) for key in
                       ("height_before", "height_after", "scene_seed", "hole_depth_m")} if cylinder else {}
    np.savez_compressed(path, source=np.array([t["source"] for t in transitions]), run=np.array([t["run"] for t in transitions]),
                        world=np.array([t["world"] for t in transitions]), cycle=np.array([t["cycle"] for t in transitions]),
                        held=np.array([t["held"] for t in transitions]),
                        action=np.array([t["action"] if t["action"] is not None else [np.nan]*(len(dig.ACTION)+1) for t in transitions]),
                        thickness_before=np.stack([t["thickness_before"] for t in transitions]),
                        thickness_after=np.stack([t["thickness_after"] for t in transitions]),
                        surface_before=np.stack([t["surface_before"] for t in transitions]),
                        surface_after=np.stack([t["surface_after"] for t in transitions]),
                        labels=np.array([[t["labels"][n] for n in names] for t in transitions]), label_names=np.array(names),
                        **cylinder_arrays,
                        **(extra or {}))


def heuristic_policy(config, target):
    """The Batch 5 heuristic as a policy: its first candidate stroke that builds and passes the plate screen,
    the same rule `simulate.simulate_heuristic` applies."""
    def policy(index, fields, hole):
        for action, top, profile in heuristic.next_actions(fields, target, config):
            try:
                reference = motion.build(dig.cycle(config, action, top), config)
            except AssertionError:
                continue
            stroke = np.isin(reference["phase"], [1, 2])
            if float(dig.plate_intrusion(reference["pose"][stroke], config, profile).max()) <= dig.PLATE_INTRUSION_LIMIT_M:
                return action
        return None
    return policy


def cem_open(planner, seed):
    """CEM in the unit box of `horizon` actions; returns (selected row or None, history)."""
    config, search = planner.config, planner.config["search"]
    rng = np.random.default_rng(seed)
    bounds = unit_bounds(config, planner.target)
    size = search["horizon_cycles"]*len(dig.ACTION)
    centre, spread = np.full(size, .5), np.full(size, .25)
    population, rejected, history = planner.worlds, [], []
    surface = planner.target["surface_z_m"]
    for generation in range(search["generations"]):
        samples = []
        while len(samples) < population:
            first = generation == 0 and not samples and not rejected
            unit = centre.copy() if first else np.clip(rng.normal(centre, spread), 0, 1)
            try:
                screen(actions_of(unit, bounds), config, surface)
                samples.append(unit)
            except AssertionError as error:
                rejected.append({"generation": generation, "unit": unit.tolist(), "reason": str(error)})
                assert len(rejected) < 1000, "Too few action sequences pass the analytic screen"
        rows = planner.run([actions_of(unit, bounds) for unit in samples], source="cem")
        for unit, row in zip(samples, rows):
            row.update(generation=generation, unit=unit.tolist())
        history += rows
        elite = np.argsort([row["merit"] for row in rows])[:search["elite_count"]]
        centre = np.mean([samples[i] for i in elite], axis=0)
        spread = np.maximum(np.std([samples[i] for i in elite], axis=0), search["minimum_std_unit"])
        best = min(history, key=lambda row: row["merit"])
        print(f"generation {generation}: best merit {best['merit']:.3f}, completed {sum(r['completed'] for r in rows)}/{len(rows)}", flush=True)
    completed = [row for row in history if row["completed"]]
    return (min(completed, key=lambda row: row["merit"]) if completed else None), history, rejected


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    """SHA-256 of every earth_hole source. The modules a planner imports later (the learned model and its search)
    are imported first, so an edit made while a long run is starting cannot slip between the hash and the import."""
    from . import surrogate, surrogate_planning  # noqa: F401
    return {path.name: file_sha256(path) for path in sorted((ROOT/"src/newton_demo/earth_hole").glob("*.py"))}


def compare(config, output, methods=("heuristic", "cem_open"), seed=0):
    """Paired comparison from one saved bed. Writes `comparison.json` and returns it."""
    output = Path(output)
    started = time.perf_counter()
    # Hashed at the start: the files on disk may change while a long comparison runs.
    sources = source_hashes()
    planner = Planner(config, output)
    search = config["search"]
    result = {"seed": seed, "scene_seed": config["simulation"]["seed"], "worlds": planner.worlds, "search": search,
              "energy_kind": "quasi-static estimate, not measured consumption", "methods": {}}
    if "heuristic" in methods:
        row, = planner.run([heuristic_policy(config, planner.target)], source="heuristic")
        result["methods"]["heuristic"] = row
    if "cem_open" in methods:
        selected, history, rejected = cem_open(planner, seed)
        entry = {"history": history, "analytic_rejections": rejected, "selected_plan": selected}
        if selected is not None:
            # Execute the selected plan in world 0 from the saved bed: exactly the execution state.
            executed, = planner.run([[{key: a[key] for key in dig.ACTION} for a in selected["actions"]]], source="cem_execute")
            entry["executed"] = executed
            entry["execution_minus_plan"] = {key: executed[key]-selected[key] for key in
                                             ("merit", "missing_volume_m3", "spoil_net_gain_kg", "material_outside_spoil_zone_kg",
                                              "estimated_pump_energy_j")}
        else:
            entry["executed"] = None
            entry["failure"] = "no candidate completed every cycle feasibly"
        result["methods"]["cem_open"] = entry
    if "surrogate_open" in methods:
        from .surrogate_planning import search_and_verify
        options = config["surrogate_search"]
        out = search_and_verify(planner, ROOT/options["ensemble"], seed, options)
        result["methods"]["surrogate_open"] = out["surrogate_gradient"]
        result["methods"]["surrogate_cem_same_model"] = out["surrogate_cem"]
    result["ledger"] = {**planner.ledger, "candidates_evaluated": sum(len(m.get("history", [])) for m in result["methods"].values()
                                                                      if isinstance(m, dict)),
                        "end_to_end_seconds": time.perf_counter()-started}
    result["gpu_mempool_high_bytes"] = pool_high(planner)
    result["source_sha256"] = sources
    if planner.transitions:
        save_transitions(planner.transitions, output/"transitions.npz", planner.dataset_extra())
    result = finite_json(result)
    write_json(output/"comparison.json", result)
    return result


def perturbed_heuristic(config, target, bounds, rng, spread):
    """The heuristic's stroke with Gaussian noise of `spread` (unit box) on every parameter."""
    base = heuristic_policy(config, target)
    width = np.diff(bounds, axis=1)[:, 0]

    def policy(index, fields, hole):
        action = base(index, fields, hole)
        if action is None:
            return None
        unit = np.clip((np.array([action[key] for key in dig.ACTION])-bounds[:, 0])/width+rng.normal(0, spread, len(width)), 0, 1)
        return actions_of(unit, bounds)[0]
    return policy


def collect(config, output, runs, seed):
    """Transitions for the surrogate: each run restores the saved bed, branches it and lets every world dig
    `collection_cycles` cycles, half with the perturbed heuristic and half with uniform random actions."""
    if "cylinder_fill_fraction" in config["tolerances"]:
        from .cylinder_collection import collect as collect_cylinder
        return collect_cylinder(config, output, runs, seed)
    output = Path(output)
    started = time.perf_counter()
    planner = Planner(config, output)
    search = config["search"]
    bounds = unit_bounds(config, planner.target)
    rng = np.random.default_rng(seed)
    rows = []
    for run in range(runs):
        plans = []
        for world in range(planner.worlds):
            if world < planner.worlds//2:
                plans.append(perturbed_heuristic(config, planner.target, bounds, rng, search["collection_spread_unit"]))
            else:
                plans.append(actions_of(rng.uniform(size=search["collection_cycles"]*len(dig.ACTION)), bounds))
        result = planner.run(plans, horizon=search["collection_cycles"], source="collect", keep_going=True)
        rows += [{key: row.get(key) for key in ("completed", "notes", "merit", "actions")} for row in result]
        save_transitions(planner.transitions, output/"transitions.npz", planner.dataset_extra())
        print(f"run {run}: {len(planner.transitions)} transitions, {time.perf_counter()-started:.0f} s", flush=True)
    result = finite_json({"runs": runs, "seed": seed, "scene_seed": config["simulation"]["seed"], "worlds": planner.worlds,
                          "transitions": len(planner.transitions), "rows": rows,
                          "ledger": {**planner.ledger, "end_to_end_seconds": time.perf_counter()-started},
                          "gpu_mempool_high_bytes": pool_high(planner)})
    write_json(output/"collection.json", result)
    return result
