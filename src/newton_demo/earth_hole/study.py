"""The frozen comparison study (Batch 12): a manifest of episodes, run one process at a time, and its tables.

`configs/earth_hole/study.json` fixes the families (a config plus overrides: soil, shape), the scene
seeds, the methods and their optimizer seed, and the order seed. Every (family, scene seed) pair is a
block; the methods of a block run in an order shuffled with the order seed, so no method always runs
first on a warm GPU. Each episode is one `cli compare` process; its exit code, wall time and log are
kept, and a finished episode is not run again. Failed episodes stay in every denominator.

With `worker=True` several processes share one output folder, one per GPU (a cluster job each, or one
job with several GPUs): each takes a task by creating its claim file, which only one process can create,
and the ledger records the machine that ran each episode. Wall times and latencies are only summarised and
paired within one machine (`CC_CLUSTER` on Alliance clusters, else the host name; "not recorded" for
episodes run before this field existed, all on the original workstation).

The report counts task successes per method with Wilson 95 % intervals, and gives paired differences
against the heuristic on the same scene with 95 % intervals from resampling scenes (not particles,
cycles or timesteps). With few scenes these intervals are wide; small differences are not claimed.
"""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from newton_demo.common import ROOT, write_json

EPISODE = {"heuristic_episode": "heuristic", "cem_mpc": "cem_mpc", "surrogate_mpc": "surrogate_mpc"}


def manifest(study):
    rng = np.random.default_rng(study["order_seed"])
    cases = []
    for family in study["families"]:
        for scene in study["scene_seeds"]:
            block = []
            for method in study["methods"]:
                assert method in EPISODE, f"{method} is not an episode method"
                override = json.loads(json.dumps(family.get("override", {})))
                override.setdefault("simulation", {})["seed"] = scene
                block.append({"family": family["name"], "config": family["config"], "override": override, "scene_seed": scene,
                              "method": method, "optimizer_seed": study["optimizer_seed"],
                              "folder": f"{family['name']}/scene_{scene}"})
            cases += [block[i] for i in rng.permutation(len(block))]
    return cases


def result_path(output, case):
    return Path(output)/case["folder"]/case["method"]/"mpc.json"


def refined_path(output, case):
    return Path(output)/case["folder"]/f"{case['method']}_refined"/"reexecution.json"


def final_score(hole, outside_kg):
    """Geometry and disposal part of the planning merit (no energy): lower is better."""
    return (hole["missing_volume_m3"]+hole["over_excavation_volume_m3"])/hole["required_volume_m3"]+outside_kg/hole["required_mass_kg"]


def claim(path):
    """Take a task: True for exactly one of the processes sharing the file system (exclusive create)."""
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(descriptor, (json.dumps(where())+"\n").encode())
    os.close(descriptor)
    return True


def where():
    return {"host": socket.gethostname(), "cluster": os.environ.get("CC_CLUSTER"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def read_ledger(output):
    path = Path(output)/"ledger.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return {(entry["folder"], entry["method"]): entry for entry in entries}


def run_refined(output, override, worker=False, poll_seconds=60):
    """Re-execute every finished episode's executed actions open loop under `override`, one process each.

    A worker also waits for episodes that another worker has claimed and not yet finished."""
    output = Path(output)
    cases = json.loads((output/"manifest.json").read_text())["cases"]
    while True:
        waiting, ledger = False, read_ledger(output)
        for case in cases:
            if refined_path(output, case).exists():
                continue
            if not result_path(output, case).exists():
                running = (output/case["folder"]/f"{case['method']}.claim").exists() and (case["folder"], case["method"]) not in ledger
                waiting = waiting or (worker and running)
                continue
            if worker and not claim(output/case["folder"]/f"{case['method']}_refined.claim"):
                continue
            command = [sys.executable, "-m", "newton_demo.earth_hole.cli", "reexecute", "--run", str(result_path(output, case).parent),
                       "--override", json.dumps(override), "--output", str(refined_path(output, case).parent)]
            with open(output/case["folder"]/f"{case['method']}_refined.log", "w") as log:
                log.write(" ".join(command)+"\n")
                log.flush()
                status = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            print(f"refined {case['folder']} {case['method']}: exit {status}", flush=True)
        if not waiting:
            return
        time.sleep(poll_seconds)


def run_study(study_path, output, worker=False):
    study = json.loads(Path(study_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cases = manifest(study)
    frozen = {"study": study, "cases": cases}
    if (output/"manifest.json").exists():         # a resumed or shared study must run the manifest it started with
        assert json.loads((output/"manifest.json").read_text()) == frozen, "manifest.json differs from the study config"
    else:
        write_json(output/"manifest.json", frozen)
    for number, case in enumerate(cases):
        if result_path(output, case).exists():
            continue
        folder = output/case["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        if worker and not claim(folder/f"{case['method']}.claim"):
            continue
        command = [sys.executable, "-m", "newton_demo.earth_hole.cli", "compare", "--config", case["config"], "--methods", case["method"],
                   "--seed", str(case["optimizer_seed"]), "--override", json.dumps(case["override"]), "--output", str(folder)]
        started = time.perf_counter()
        with open(folder/f"{case['method']}.log", "w") as log:
            log.write(" ".join(command)+"\n")
            log.flush()
            status = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        entry = {**case, "exit_code": status, "wall_seconds": time.perf_counter()-started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                 **where()}
        with open(output/"ledger.jsonl", "a") as ledger:
            ledger.write(json.dumps(entry)+"\n")
        print(f"[{number+1}/{len(cases)}] {case['folder']} {case['method']}: exit {status}, {entry['wall_seconds']:.0f} s", flush=True)
    return None if worker else report(output)      # workers leave the report to one process after all have finished


def wilson(successes, total, z=1.96):
    if total == 0:
        return None, None
    p = successes/total
    centre, half = (p+z*z/(2*total))/(1+z*z/total), z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return float(centre-half), float(centre+half)


def paired_interval(differences, seed=0, draws=10000):
    """Mean of per-scene differences and its 95 % percentile interval from resampling scenes."""
    differences = np.asarray(differences, dtype=float)
    if len(differences) < 2:
        return float(differences.mean()) if len(differences) else None, None, None
    rng = np.random.default_rng(seed)
    means = differences[rng.integers(0, len(differences), (draws, len(differences)))].mean(axis=1)
    return float(differences.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def episode_row(case, path, ledger, refined=None):
    entry = ledger.get((case["folder"], case["method"]))
    row = {"family": case["family"], "scene_seed": case["scene_seed"], "method": case["method"],
           "exit_code": None if entry is None else entry["exit_code"], "process_wall_seconds": None if entry is None else entry["wall_seconds"],
           "host": None if entry is None else entry.get("host"),
           "machine": None if entry is None else entry.get("cluster") or entry.get("host") or "not recorded"}
    if not path.exists():
        return {**row, "outcome": "no result" if entry is None else "crashed", "task_success": False}
    result = json.loads(path.read_text())
    hole = result["final_hole"]
    return {**row, "outcome": result["stop_reason"], "task_success": result["task_success"], "feasible": result["feasible"],
            "executed_cycles": result["executed_cycles"], "missing_fraction": hole["missing_volume_m3"]/hole["required_volume_m3"],
            "over_fraction": hole["over_excavation_volume_m3"]/hole["required_volume_m3"],
            "outside_spoil_kg": result["final_material_outside_spoil_zone_kg"], "spoil_gain_kg": hole["spoil_net_gain_kg"],
            "bottom_coverage": hole["bottom_coverage_fraction"], "failure_reasons": hole["failure_reasons"],
            "estimated_pump_energy_j": result["estimated_pump_energy_j"],
            "mean_decision_latency_s": float(np.mean(result["decision_latency_seconds"])) if result["decision_latency_seconds"] else None,
            "newton_world_cycles": result["ledger"]["world_cycles"], "end_to_end_seconds": result["ledger"]["end_to_end_seconds"],
            "final_score": final_score(hole, result["final_material_outside_spoil_zone_kg"]),
            "outside_limit_kg": result["final_limits"]["material_outside_spoil_zone"]["limit"],
            "missing_limit_fraction": result["final_limits"]["remaining_required_material"]["limit"]/hole["required_volume_m3"],
            "progress": cycle_progress(result), "replanning": replanning_changes(result, action_ranges(json.loads((path.parent/"config.json").read_text()))),
            "prediction": prediction_rows(result), "sources": result.get("source_sha256"), "ensemble_sha256": result.get("ensemble_sha256"),
            **refined_row(refined)}


def cycle_progress(result):
    """Remaining required volume (fraction) and soil outside the spoil zone (kg) after each executed cycle."""
    hole = result["final_hole"]
    executed = [d["executed"] for d in result["decisions"] if d["executed"] is not None]
    return {"missing_fraction": [row["missing_volume_m3"]/hole["required_volume_m3"] for row in executed],
            "outside_spoil_kg": [row["material_outside_spoil_zone_kg"] for row in executed],
            "latency_s": result["decision_latency_seconds"]}


def action_ranges(config):
    """Width of each dig-action parameter's search range (`planning.unit_bounds`); independent of the bed height."""
    from . import dig, planning
    bounds = planning.unit_bounds(config, {**config["target"], "bottom_z_m": 0.})
    return dict(zip(dig.ACTION, (bounds[:, 1]-bounds[:, 0]).tolist()))


def replanning_changes(result, ranges):
    """For each decision whose plan had a second cycle: |next executed action - that planned second cycle| per key,
    in the key's units and as a fraction of its search range."""
    decisions = result["decisions"]
    rows = []
    for now, after in zip(decisions, decisions[1:]):
        if now["plan"] and len(now["plan"]) > 1 and after["executed_action"]:
            change = {key: abs(after["executed_action"][key]-now["plan"][1][key]) for key in ranges}
            rows.append({"absolute": change, "fraction_of_range": {key: change[key]/ranges[key] for key in ranges}})
    return rows


def prediction_rows(result):
    """Predicted against verified merit of every plan a surrogate_mpc decision ran in Newton (gradient and
    same-model CEM shortlists). A plan that did not complete every cycle carries the planning penalty."""
    from .planning import FAILED
    rows = []
    for decision in result["decisions"]:
        detail = decision.get("detail") or {}
        if "predicted_merit" not in detail:
            continue
        same_model = detail["surrogate_cem_same_model"]
        for search, predicted, verified in (("gradient", detail["predicted_merit"], detail["verified_merit"]),
                                            ("model CEM", same_model["predicted"], same_model["verified_merit"])):
            for rank, (guess, actual) in enumerate(zip(predicted, verified)):
                rows.append({"decision": decision["decision"], "search": search, "predicted_rank": rank, "predicted": guess,
                             "verified": actual, "completed": actual < FAILED})
    return rows


def prediction_summary(rows):
    """Per search: how far verified merit sits from predicted, by predicted rank too, and how often the best predicted
    completed plan verified best among the completed plans of its shortlist (shortlists with two or more completed
    plans only), with the count a random order would give."""
    out = {}
    for search in sorted({row["search"] for row in rows}):
        mine = [row for row in rows if row["search"] == search]
        done = [row for row in mine if row["completed"]]
        gaps = [row["verified"]-row["predicted"] for row in done]
        shortlists = {}
        for row in done:
            shortlists.setdefault((row["episode"], row["decision"]), []).append(row)
        ranked = [group for group in shortlists.values() if len(group) > 1]
        wins = [min(group, key=lambda r: r["verified"]) is min(group, key=lambda r: r["predicted_rank"]) for group in ranked]
        by_rank = {}
        for row in done:
            by_rank.setdefault(row["predicted_rank"], []).append(row["verified"]-row["predicted"])
        out[search] = {"plans": len(mine), "completed": len(done), "mean_verified_minus_predicted": float(np.mean(gaps)) if gaps else None,
                       "median_verified_minus_predicted": float(np.median(gaps)) if gaps else None,
                       "mean_verified_minus_predicted_by_rank": {rank: float(np.mean(v)) for rank, v in sorted(by_rank.items())},
                       "shortlists_compared": len(ranked), "best_predicted_verified_best": int(sum(wins)),
                       "expected_by_chance": float(sum(1/len(group) for group in ranked))}
    return out


def refined_row(path):
    if path is None or not path.exists():
        return {}
    result = json.loads(path.read_text())
    hole = result["final_hole"]
    return {"refined_task_success": result["task_success"], "refined_feasible": result["feasible"],
            "refined_missing_fraction": hole["missing_volume_m3"]/hole["required_volume_m3"],
            "refined_outside_spoil_kg": result["final_material_outside_spoil_zone_kg"],
            "refined_final_score": final_score(hole, result["final_material_outside_spoil_zone_kg"])}


def report(output):
    output = Path(output)
    study_manifest = json.loads((output/"manifest.json").read_text())
    ledger = read_ledger(output)
    cases = study_manifest["cases"]
    rows = [episode_row(case, result_path(output, case), ledger, refined_path(output, case)) for case in cases]
    methods = study_manifest["study"]["methods"]
    summary = {}
    for method in methods:
        mine = [row for row in rows if row["method"] == method]
        done = [row for row in mine if "missing_fraction" in row]
        low, high = wilson(sum(row["task_success"] for row in mine), len(mine))
        summary[method] = {"planned": len(mine), "with_result": len(done), "task_successes": sum(row["task_success"] for row in mine),
                           "success_interval_95": [low, high],
                           "outcomes": {o: sum(row["outcome"] == o for row in mine) for o in sorted({row["outcome"] for row in mine})}}
        succeeded = [row for row in done if row["task_success"]]
        # Geometry over every episode with a result; cost only over successes (spec section 6): an episode
        # that stops early costs little and would otherwise look cheap.
        for key, group in (("missing_fraction", done), ("outside_spoil_kg", done), ("estimated_pump_energy_j", succeeded),
                           ("executed_cycles", succeeded)):
            values = [row[key] for row in group]
            summary[method][key+"_median"+("" if group is done else "_successes")] = float(np.median(values)) if values else None
        # Timings only within one machine: the same GPU model elsewhere has another CPU, file system and kernel cache.
        summary[method]["end_to_end_seconds_median_successes_by_machine"] = {
            machine: float(np.median([row["end_to_end_seconds"] for row in succeeded if row["machine"] == machine]))
            for machine in sorted({row["machine"] for row in succeeded}, key=str)}
        changes = [change for row in done for change in row["replanning"]]
        summary[method]["replanning"] = {
            "decisions_compared": len(changes), "changed_by_more_than_5_percent_of_range": sum(max(c["fraction_of_range"].values()) > .05 for c in changes),
            "median_absolute_change": {key: float(np.median([c["absolute"][key] for c in changes])) for key in changes[0]["absolute"]} if changes else None,
            "median_fraction_of_range": {key: float(np.median([c["fraction_of_range"][key] for c in changes])) for key in changes[0]["absolute"]} if changes else None,
            "note": "next executed action against the second cycle of the previous decision's plan; changed: any parameter moved by more than 5 % of its search range"}
        predictions = [dict(p, episode=(row["family"], row["scene_seed"])) for row in done for p in row["prediction"]]
        if predictions:
            summary[method]["prediction"] = prediction_summary(predictions)
        summary[method]["decision_latency_s_median_by_machine"] = {
            machine: float(np.median([v for row in done if row["machine"] == machine for v in row["progress"]["latency_s"]]))
            for machine in sorted({row["machine"] for row in done}, key=str)
            if any(row["machine"] == machine and row["progress"]["latency_s"] for row in done)}
    reference = methods[0]
    paired = {}
    for method in methods[1:]:
        paired[method] = {}
        for key in ("missing_fraction", "outside_spoil_kg", "estimated_pump_energy_j", "end_to_end_seconds"):
            cost = key in ("estimated_pump_energy_j", "end_to_end_seconds")
            differences = []
            for row in rows:
                if row["method"] != method or key not in row or (cost and not row["task_success"]):
                    continue
                base = next((r for r in rows if r["method"] == reference and r["family"] == row["family"]
                             and r["scene_seed"] == row["scene_seed"] and key in r and (r["task_success"] or not cost)
                             and (key != "end_to_end_seconds" or r["machine"] == row["machine"])), None)
                if base is not None:
                    differences.append(row[key]-base[key])
            mean, low, high = paired_interval(differences)
            paired[method][key] = {"scenes": len(differences), "mean_difference": mean, "interval_95": [low, high],
                                   "paired_on": ("scenes where both succeeded" if cost else "scenes where both have a result")
                                   + (", on the same machine" if key == "end_to_end_seconds" else "")}
    # Refined re-execution: does the order of the methods on a scene, by the final score, survive finer numerics?
    ranking = []
    for family, scene in sorted({(row["family"], row["scene_seed"]) for row in rows}):
        mine = [row for row in rows if (row["family"], row["scene_seed"]) == (family, scene)]
        if len(mine) == len(methods) and all("refined_final_score" in row for row in mine):
            nominal = [row["method"] for row in sorted(mine, key=lambda row: row["final_score"])]
            finer = [row["method"] for row in sorted(mine, key=lambda row: row["refined_final_score"])]
            ranking.append({"family": family, "scene_seed": scene, "nominal_order": nominal, "refined_order": finer,
                            "changed": nominal != finer})
    refined = {"episodes": sum("refined_final_score" in row for row in rows),
               "task_successes": {m: sum(bool(row.get("refined_task_success")) for row in rows if row["method"] == m) for m in methods},
               "ranking_by_scene": ranking, "scenes_with_changed_order": sum(entry["changed"] for entry in ranking),
               "score": "(missing + over-excavated volume)/required volume + soil outside the spoil zone/required mass; lower is better"}
    # Provenance: which source files of each episode differ from those of the first finished episode.
    first = next((row["sources"] for row in rows if row.get("sources")), None)
    source_changes = [{"family": row["family"], "scene_seed": row["scene_seed"], "method": row["method"],
                       "files": sorted(k for k in set(first) | set(row["sources"]) if first.get(k) != row["sources"].get(k))}
                      for row in rows if row.get("sources") and row["sources"] != first]
    for row in rows:
        row.pop("sources", None)
    # The learned model is a file, reloaded at every surrogate decision; episodes before this field existed record None.
    ensembles = {"distinct_sha256": sorted({row["ensemble_sha256"] for row in rows if row.get("ensemble_sha256")}),
                 "surrogate_episodes_without_hash": [(row["family"], row["scene_seed"]) for row in rows
                                                     if row["method"] == "surrogate_mpc" and "missing_fraction" in row and not row.get("ensemble_sha256")]}
    complete = all("missing_fraction" in row for row in rows)
    result = {"complete": complete, "planned_episodes": len(rows), "episodes_with_result": sum("missing_fraction" in r for r in rows),
              "reference_method": reference, "summary": summary, "paired_against_reference": paired, "refined": refined,
              "source_changes_against_first_episode": source_changes, "ensemble_files": ensembles, "rows": rows,
              "scope": study_manifest["study"].get("scope")}
    write_json(output/"study_report.json", result)
    plot(rows, methods, output/"study.png")
    plot_progress(rows, methods, output/"study_progress.png")
    if any(row.get("prediction") for row in rows):
        plot_prediction(rows, output/"study_prediction.png")
    scenes = [(f"scene {seed}", output/folder) for folder, seed in dict.fromkeys((case["folder"], case["scene_seed"]) for case in cases)]
    if any((folder/method/"final_state.npz").exists() for _, folder in scenes for method in methods):
        plot_sections(scenes, methods, output/"study_sections.png")
    return result


def machine_markers(rows):
    """Marker shape per machine for timing panels, and the note naming them (empty for one machine)."""
    machines = sorted({row["machine"] for row in rows if row.get("machine")}, key=str)
    markers = dict(zip(machines, "o^sDv"))
    note = "" if len(machines) < 2 else " Timing marker shape is the machine: " + ", ".join(f"{markers[m]} {m}" for m in machines) + "."
    return markers, note


def plot(rows, methods, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#191919", "#666666"
    colors = dict(zip(methods, ["#888888", "#257de0", "#e0762a"]))
    markers, note = machine_markers(rows)
    keys = [("missing_fraction", "Remaining required volume / required"), ("outside_spoil_kg", "Soil outside the spoil zone (kg)"),
            ("estimated_pump_energy_j", "Estimated pump energy (kJ)"), ("end_to_end_seconds", "Wall time per episode (h)")]
    figure, axes = plt.subplots(1, len(keys), figsize=(13, 3.4))
    scale = {"estimated_pump_energy_j": 1e-3, "end_to_end_seconds": 1/3600}
    for axis, (key, title) in zip(axes, keys):
        for m, method in enumerate(methods):
            mine = [row for row in rows if row["method"] == method and key in row]
            x = m+np.linspace(-.15, .15, len(mine)) if len(mine) > 1 else np.full(len(mine), m)
            for position, row in zip(x, mine):
                marker = markers.get(row["machine"], "o") if key == "end_to_end_seconds" else "o"
                axis.scatter(position, row[key]*scale.get(key, 1), s=36, color=colors[method], marker=marker,
                             edgecolors="#191919" if row["task_success"] else "none", linewidths=1.2, zorder=3)
        axis.set_xticks(range(len(methods)))
        axis.set_xticklabels([m.replace("_", " ") for m in methods], fontsize=7.5)
        axis.set_title(title, fontsize=8.5, loc="left", color=ink)
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.text(.01, .01, "One dot per episode; black ring: task success. Failed episodes are plotted at their final state."+note,
                fontsize=7.5, color=muted)
    figure.tight_layout(rect=(0, .05, 1, 1))
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_progress(rows, methods, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#191919", "#666666"
    colors = dict(zip(methods, ["#888888", "#257de0", "#e0762a"]))
    markers, note = machine_markers(rows)
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for row in rows:
        if "progress" not in row:
            continue
        progress, color = row["progress"], colors[row["method"]]
        cycles = range(1, len(progress["missing_fraction"])+1)
        axes[0].plot(cycles, progress["missing_fraction"], color=color, marker="o", markersize=3, alpha=.8)
        axes[1].plot(cycles, progress["outside_spoil_kg"], color=color, marker="o", markersize=3, alpha=.8)
        axes[2].scatter(range(1, len(progress["latency_s"])+1), progress["latency_s"], color=color, s=14,
                        marker=markers.get(row["machine"], "o"))
    for limit in {round(row["missing_limit_fraction"], 9) for row in rows if "missing_limit_fraction" in row}:
        axes[0].axhline(limit, color=muted, linestyle="--", linewidth=.8)
    limits = {row["outside_limit_kg"] for row in rows if "outside_limit_kg" in row}
    for limit in limits:
        axes[1].axhline(limit, color=muted, linestyle="--", linewidth=.8)
    titles = ["Remaining required volume / required (dashed: limit)", "Soil outside the spoil zone, kg (dashed: limit)",
              "Decision latency, s (physics paused)"]
    for axis, title in zip(axes, titles):
        axis.set_title(title, fontsize=8.5, loc="left", color=ink)
        axis.set_xlabel("Cycle" if axis is not axes[2] else "Decision", fontsize=8, color=muted)
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[2].set_yscale("log")
    for method in methods:
        axes[0].plot([], [], color=colors[method], label=method.replace("_", " "))
    axes[0].legend(fontsize=7.5, frameon=False)
    figure.text(.01, .01, "One line per episode, measured after each executed cycle (before the final settle)."+note, fontsize=7.5, color=muted)
    figure.tight_layout(rect=(0, .05, 1, 1))
    figure.savefig(path, dpi=170)
    plt.close(figure)


def settled_surfaces(folder):
    """Recompute the measured surfaces of an episode's settled final state."""
    from .metrics import evaluate_hole
    config = json.loads((folder/"config.json").read_text())
    with np.load(folder/"final_state.npz") as state:
        initial, final, in_bucket = state["initial_particles"], state["particles"], state["in_bucket"]
        masses = np.full(len(initial), float(state["particle_mass"]))
    return evaluate_hole(initial, final, masses, config, in_bucket)


def plot_sections(scenes, methods, path):
    """Settled terrain along x and y through the hole centre, one column per scene, one line per method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#191919", "#666666"
    colors = dict(zip(methods, ["#888888", "#257de0", "#e0762a"]))
    figure, axes = plt.subplots(2, len(scenes), figsize=(4.6*len(scenes), 8.), squeeze=False, sharey=True)
    spacing = None
    for column, (label, folder) in enumerate(scenes):
        present = [method for method in methods if (folder/method/"final_state.npz").exists()]
        for method in present:
            metrics, fields = settled_surfaces(folder/method)
            grid, target = fields["grid"], metrics["target"]
            spacing, lo = grid["spacing"], grid["lo"]
            x, y = [lo[a]+(np.arange(grid["shape"][a])+.5)*spacing for a in range(2)]
            centre, half = target["footprint"]["center_xy_m"], target["footprint"]["size_m"][0]/2
            i, j = int(np.argmin(np.abs(x-centre[0]))), int(np.argmin(np.abs(y-centre[1])))
            outside = metrics["limits"]["material_outside_spoil_zone"]["value"]
            text = f"{method.replace('_', ' ')}: missing {metrics['missing_volume_m3']/metrics['required_volume_m3']:.0%}, outside {outside:.1f} kg"
            for row, (along, h0, h1, middle) in enumerate(((x, fields["initial_surface"][:, j], fields["final_surface"][:, j], centre[0]),
                                                          (y, fields["initial_surface"][i], fields["final_surface"][i], centre[1]))):
                axis = axes[row, column]
                if method == present[0]:
                    axis.plot(along, h0, color=muted, linewidth=.9, linestyle=":", label="before")
                    axis.plot([middle-half, middle+half], [target["bottom_z_m"]]*2, color=ink, linewidth=1., linestyle="--",
                              label="target bottom")
                    margin = half+target["top_margin_m"]
                    for edge in (middle-margin, middle+margin):
                        axis.axvline(edge, color=muted, linewidth=.6, linestyle="-.")
                    if row == 1:     # where the y section crosses the round spoil zone
                        spoil = target["spoil"]
                        reach = np.sqrt(max(spoil["size_m"][0]**2/4-(centre[0]-spoil["center_xy_m"][0])**2, 0.))
                        axis.axvspan(spoil["center_xy_m"][1]-reach, spoil["center_xy_m"][1]+reach, color="#9b59b6", alpha=.08,
                                     label="spoil zone")
                axis.plot(along, h1, color=colors[method], linewidth=1.4, label=text if row == 0 else None)
        axes[0, column].set_title(f"{label}: section along x through the hole centre", fontsize=8.5, loc="left", color=ink)
        axes[1, column].set_title(f"{label}: section along y through the hole centre", fontsize=8.5, loc="left", color=ink)
        axes[0, column].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=1)
        axes[1, column].legend(fontsize=7, frameon=False, loc="upper left")
        axes[0, column].set_xlabel("World x (m)", fontsize=8, color=muted)
        axes[1, column].set_xlabel("World y (m)", fontsize=8, color=muted)
    for axis in axes.ravel():
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Settled terrain height (m)", fontsize=8, color=muted)
    figure.text(.01, .01, f"Terrain measured from particles after the final settle ({spacing*100:.0f} cm grid). Dash-dot: edge of "
                "the allowed top footprint.\nSoil dug from the hole and left inside that edge counts against the outside-spoil limit.",
                fontsize=7.5, color=muted)
    figure.tight_layout(rect=(0, .05, 1, 1))
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_prediction(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#191919", "#666666"
    colors = {"gradient": "#257de0", "model CEM": "#e0762a"}
    points = [p for row in rows for p in row.get("prediction", [])]
    done = [p for p in points if p["completed"]]
    if not done:
        return
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for search, color in colors.items():
        mine = [p for p in done if p["search"] == search]
        axes[0].scatter([p["predicted"] for p in mine], [p["verified"] for p in mine], s=14, color=color, label=search, alpha=.8)
        axes[1].scatter([p["decision"]+(-.12 if search == "gradient" else .12) for p in mine], [p["verified"]-p["predicted"] for p in mine],
                        s=14, color=color, alpha=.8)
    low = min(min(p["predicted"], p["verified"]) for p in done)
    high = max(max(p["predicted"], p["verified"]) for p in done)
    axes[0].plot([low, high], [low, high], color=muted, linestyle="--", linewidth=.8)
    axes[1].axhline(0, color=muted, linestyle="--", linewidth=.8)
    axes[0].set_xlabel("Predicted two-cycle merit", fontsize=8, color=muted)
    axes[0].set_ylabel("Verified in Newton", fontsize=8, color=muted)
    axes[0].set_title("Surrogate MPC shortlists (dashed: equal)", fontsize=8.5, loc="left", color=ink)
    axes[1].set_xlabel("Decision", fontsize=8, color=muted)
    axes[1].set_ylabel("Verified - predicted merit", fontsize=8, color=muted)
    axes[1].set_title("Prediction error by decision (above 0: optimistic)", fontsize=8.5, loc="left", color=ink)
    axes[0].legend(fontsize=7.5, frameon=False)
    for axis in axes:
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.text(.01, .01, f"{len(done)} of {len(points)} verified plans completed every cycle; the others are not plotted. Lower merit is better.",
                fontsize=7.5, color=muted)
    figure.tight_layout(rect=(0, .05, 1, 1))
    figure.savefig(path, dpi=170)
    plt.close(figure)
