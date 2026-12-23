"""Cylinder transitions from independent noisy heuristics and uniform actions."""

import time
from pathlib import Path

import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import cylinder_episode as heuristic
from . import dig, planning


class NoisyHeuristic:
    """One world's elastic load limit; feedback uses the perturbed stroke's load."""

    def __init__(self, config, bounds, rng):
        self.config, self.bounds, self.rng = config, bounds, rng
        self.load_limit = heuristic.INITIAL_LOAD_LIMIT_L_M
        self.yaw = 0.

    def __call__(self, index, fields, hole):
        self.load_limit_retries = 0
        chosen, rejected, reason = heuristic.choose_stroke(fields, hole, self.config, self.yaw, self.load_limit)
        while (chosen is None and reason == "no_feasible_stroke" and self.load_limit < heuristic.MAX_LOAD_LIMIT_L_M
               and any(row["reason"] == "load_limit" for row in rejected)):
            self.load_limit = min(self.load_limit*heuristic.LOAD_LIMIT_GROWTH, heuristic.MAX_LOAD_LIMIT_L_M)
            self.load_limit_retries += 1
            chosen, rejected, reason = heuristic.choose_stroke(fields, hole, self.config, self.yaw, self.load_limit)
        self.planned_load_limit = self.load_limit
        if chosen is None:
            return None
        width = np.diff(self.bounds, axis=1)[:, 0]
        unit = (np.array([chosen["action"][key] for key in dig.ACTION])-self.bounds[:, 0])/width
        unit = np.clip(unit+self.rng.normal(0, self.config["search"]["collection_spread_unit"], len(width)), 0, 1)
        action = planning.actions_of(unit, self.bounds)[0]
        self.load = heuristic.stroke_load_l_m(action, fields, hole["target"], self.config)
        return action

    def observe(self, movement):
        self.load_limit = heuristic.update_load_limit(
            self.load_limit, self.load, float(movement["dig"]["peak_delivered_torque_nm"][2]),
            execution=self.config["simulation"]["execution"], early_curl=movement["dig"].get("early_curl", False))


def collect(config, output, runs, seed):
    output = Path(output)
    assert runs > 0 and config["simulation"]["world_count"] % 2 == 0
    assert not (output/"transitions.npz").exists(), "Use a fresh collection folder"
    started = time.perf_counter()
    sources_hash = planning.source_hashes()
    planner = planning.Planner(config, output)
    write_json(output/"config.json", config)
    bounds = planning.unit_bounds(config, planner.target)
    cycles = config["search"]["collection_cycles"]
    rng = np.random.default_rng(seed)
    sources = ["noisy_heuristic"]*(planner.worlds//2)+["uniform_random"]*(planner.worlds//2)
    rows = []
    for run in range(runs):
        # New policies reset their private load limits at the restored bed.
        plans = [NoisyHeuristic(config, bounds, rng) if source == "noisy_heuristic" else
                 planning.actions_of(rng.uniform(size=cycles*len(dig.ACTION)), bounds) for source in sources]
        result = planner.run(plans, horizon=cycles, source=sources, keep_going=True)
        rows += [dict(row, run=run, source=source) for row, source in zip(result, sources)]
        planning.save_transitions(planner.transitions, output/"transitions.npz", planner.dataset_extra(), cylinder=True)
        elapsed = time.perf_counter()-started
        summary = finite_json({"runs": run+1, "seed": seed, "scene_seed": config["simulation"]["seed"],
            "hole_depth_m": config["target"]["depth_m"], "worlds": planner.worlds, "collection_cycles": cycles,
            "transitions": len(planner.transitions), "rows": rows, "source_sha256": sources_hash,
            "energy_kind": heuristic.ENERGY_KIND,
            "seconds_per_recorded_transition": elapsed/len(planner.transitions),
            "ledger": {**planner.ledger, "end_to_end_seconds": elapsed},
            "gpu_mempool_high_bytes": planning.pool_high(planner)})
        write_json(output/"collection.json", summary)
        print(f"run {run}: {len(planner.transitions)} transitions, {elapsed:.0f} s", flush=True)
    return summary


def check_collection(paths, seed=0):
    """Count usable dynamics separately from valid-physics holds; split whole trajectories."""
    from .surrogate import split
    paths = list(dict.fromkeys(Path(path).resolve() for path in paths))
    parts = []
    for number, path in enumerate(paths):
        with np.load(path) as data:
            names = data["label_names"].tolist()
            valid_physics = data["labels"][:, names.index("valid_physics")] > .5
            part = {key: data[key] for key in ("run", "world", "cycle", "source", "hole_depth_m", "held")}
            part.update(file=np.full(len(valid_physics), number), valid_physics=valid_physics,
                        valid=valid_physics & ~data["held"] & np.isfinite(data["action"]).all(axis=1))
            parts.append(part)
    data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    identities, trajectories = np.unique(np.stack([data["file"], data["run"], data["world"]], axis=1),
                                         axis=0, return_inverse=True)
    splits = split(trajectories, seed, fractions=(.7, .15))
    owners = [set(trajectories[ids].tolist()) for ids in splits.values()]
    assert not any(a & b for i, a in enumerate(owners) for b in owners[i+1:]), "Trajectory in two splits"
    assert sorted(np.concatenate(list(splits.values())).tolist()) == list(range(len(trajectories)))

    def counts(key, mask):
        return {str(value): int((mask & (data[key] == value)).sum()) for value in np.unique(data[key])}

    return {"files": [str(path) for path in paths], "total": len(trajectories),
            "valid_physics": int(data["valid_physics"].sum()), "held": int(data["held"].sum()),
            "valid_transitions": int(data["valid"].sum()),
            "valid_definition": "valid physics, executed action (not held), finite action; infeasible executions retained",
            "valid_by_source": counts("source", data["valid"]),
            "valid_by_hole_depth_m": counts("hole_depth_m", data["valid"]),
            "valid_by_cycle": counts("cycle", data["valid"]),
            "valid_physics_by_source": counts("source", data["valid_physics"]),
            "at_least_1000_valid": bool(data["valid"].sum() >= 1000),
            "split_seed": seed, "split_fractions": [.7, .15, .15], "splits_disjoint_and_complete": True,
            "splits": {name: {"transitions": len(ids), "valid_transitions": int(data["valid"][ids].sum()),
                "trajectories": [{"file": str(paths[file]), "run": int(run), "world": int(world)}
                                 for file, run, world in identities[np.unique(trajectories[ids])]]}
                       for name, ids in splits.items()}}
