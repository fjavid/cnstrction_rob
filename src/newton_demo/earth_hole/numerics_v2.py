"""Frozen-stroke and shallow-episode sensitivity for the second hole design.

Each measurement starts in a fresh process. Reporting also measures the nominal
particles on a 10 mm metric grid, without rerunning the simulation or chooser.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np

from newton_demo.common import ROOT, write_json
from newton_demo.earth_articulated.metrics import finite_json
from .config import load_config
from .metrics import cylinder_fill
from .numerics import CASES as FIRST_CASES, NO_SNAPSHOTS, merge

CONFIG = ROOT/"configs/earth_hole_v2/heuristic_shallow.json"
FROZEN_CONFIG = CONFIG.with_name("numerics_frozen.json")
NOMINAL = "nominal_40mm"
REPEAT = "nominal_repeat"
CASES = {NOMINAL: FIRST_CASES[NOMINAL], REPEAT: ("identical nominal repeat", {})}
CASES.update({name: FIRST_CASES[name] for name in (
    "dt_2p5ms", "iterations_100", "grid_30mm", "ppc_64", "seed_1", "seed_2", "graph_off", "refined_30mm")})
# First-study cycle_wall_seconds / nominal's 110.29010175261647 s.
COST_RATIOS = dict(zip(CASES, (1., 1., 1.8031482547, 1.6591266047, 1.1634344229,
                             1.2963056110, 1., 1., 3.1375651232, 3.3381930157)))
# Deep Narval job 12588938: 01:56:41 / 57 cycles. Budget all 20 + one frozen stroke.
SECONDS_PER_CYCLE = 7001/57
TIME_LIMITS = {name: 300*math.ceil((21*SECONDS_PER_CYCLE*ratio*1.30+300)/300)
               for name, ratio in COST_RATIOS.items()}

GRID30_BASE = CASES["grid_30mm"][1]
GRID30_CASES = {
    "grid30_nominal": ("30 mm grid, 27 per cell (nominal)", GRID30_BASE),
    "grid30_repeat": ("identical 30 mm nominal repeat", GRID30_BASE),
    "grid30_seed_1": ("30 mm grid, particle sampling seed 1", merge(GRID30_BASE, CASES["seed_1"][1])),
    "grid30_seed_2": ("30 mm grid, particle sampling seed 2", merge(GRID30_BASE, CASES["seed_2"][1])),
    "grid30_dt_2p5ms": ("30 mm grid, coupling step 2.5 ms", merge(GRID30_BASE, CASES["dt_2p5ms"][1])),
    "grid_25mm": ("25 mm grid, 27 per cell, 5 ms, 50 iterations",
                  {"simulation": {"grid_spacing_m": .025, "particle_spacing_m": .025/3}}),
}
CASE_SETS = {"default": CASES, "grid30": GRID30_CASES}
# Job 12614390 timings.json: grid_30mm stroke and eight-cycle episode.
# Scale the half-step case by the measured dt_2p5ms / nominal_40mm ratios,
# separately for the stroke and episode per-cycle cost (14 versus 13 cycles).
# At 27 particles/cell the 25 mm bed has 2,211,840 / 1,280,000 = 1.728x particles.
GRID30_STROKE_SECONDS = 146.95240875706077
GRID30_SECONDS_PER_CYCLE = 1302.0380684360862/8
GRID30_COST_RATIOS = dict.fromkeys(GRID30_CASES, (1., 1.))
GRID30_COST_RATIOS.update({
    "grid30_dt_2p5ms": (179.9083753139712/104.63717227475718,
                       (2551.5208164108917/14)/(1599.6888815299608/13)),
    "grid_25mm": ((.03/.025)**3, (.03/.025)**3),
})


def bed_cell_capacity(config):
    """Power of two covering the bed plus two MPM support cells on every face.

    ceil([1.6, 1.6, .5]/h) + 4 gives 32,912 cells at 40 mm and
    70,644 at 30 mm, or 110,976 at 25 mm. Rounding up gives 65,536,
    131,072 and 131,072 respectively. The runtime
    sparse-grid check still detects overflow when the soil moves.
    """
    site = config["site"]
    size = [hi-lo for lo, hi in site["bounds_xy_m"]]+[site["bed_height_m"]]
    cells = math.prod(math.ceil(length/config["simulation"]["grid_spacing_m"])+4 for length in size)
    return 1 << (cells-1).bit_length()


def case_overrides(name, case_set="default"):
    override = merge(NO_SNAPSHOTS, CASE_SETS[case_set][name][1])
    if case_set == "default":
        # Preserve the original 40 mm study cases after scene.json moves to 30 mm.
        override = merge({"simulation": {"grid_spacing_m": .04, "particle_spacing_m": .0133333}}, override)
    config = load_config(CONFIG, override)
    return merge(override, {"simulation": {"cells_per_world": bed_cell_capacity(config)}})


def case_plan(case_set="default"):
    rows = []
    for index, name in enumerate(CASE_SETS[case_set]):
        row = {"index": index, "case": name,
               "cells_per_world": case_overrides(name, case_set)["simulation"]["cells_per_world"]}
        if case_set == "grid30":
            stroke_ratio, cycle_ratio = GRID30_COST_RATIOS[name]
            stroke = GRID30_STROKE_SECONDS*stroke_ratio
            cycle = GRID30_SECONDS_PER_CYCLE*cycle_ratio
            seconds = stroke+20*cycle
            row.update(time_limit_s=300*math.ceil((seconds*1.30+300)/300),
                       expected_gpu_hours_at_8_cycles=(stroke+8*cycle)/3600)
        else:
            seconds = 21*SECONDS_PER_CYCLE*COST_RATIOS[name]
            row["time_limit_s"] = TIME_LIMITS[name]
        row["expected_gpu_hours_at_20_cycles"] = seconds/3600
        rows.append(row)
    return rows


def run_frozen(config, output):
    from .episode import Episode, joint_field
    from .machine import forward
    from .motion import build
    from .removal import dig_step, settled_surfaces
    from .cylinder_episode import outline_clearance

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assert not (output/"stroke.json").exists(), "Use a fresh case folder"
    write_json(output/"config.json", config)
    reference = build(config["numerics_frozen"]["phases"], config)
    np.savez_compressed(output/"reference.npz", **{k: v for k, v in reference.items() if isinstance(v, np.ndarray)})
    started = time.perf_counter()
    simulator = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    initial = simulator.settle(config["simulation"]["settle_s"])
    points = initial["positions"].copy()
    simulator.mpm.check_sparse_grid_rebuild_status()
    settled_surfaces(simulator)
    removed = np.zeros((1, simulator.particles_per_world), dtype=bool)
    records, movement, checks, kg = dig_step(simulator, [reference], removed)
    simulator.mpm.check_sparse_grid_rebuild_status()
    hole, _ = cylinder_fill(points[0], records["rest_after"]["particles"][0],
                           np.full(simulator.particles_per_world, initial["mass"]), config, removed[0])
    poses = []
    for key in ("dig", "rest_before", "rest_after"):
        record = records[key]
        q = np.vstack([joint_field(record["history"][:, 0], "q"), record["final_q"][0]])
        poses.append(forward(q, config))
        np.savez_compressed(output/f"{key}.npz", **{k: v for k, v in record.items() if isinstance(v, np.ndarray)})
    clearance = outline_clearance(np.concatenate(poses), config)
    np.savez_compressed(output/"state.npz", initial=points, particles=records["rest_after"]["particles"],
                        removed=removed, particle_mass=initial["mass"])
    cut = next(row for row in movement[0]["dig"]["arrival"] if row["phase"] == "cut")
    result = {"removed_mass_kg": float(kg[0]), "estimated_pump_energy_j": movement[0]["estimated_pump_energy_j"],
              "peak_torques_nm": movement[0]["peak_delivered_torque_nm"][1:],
              "cut_deadline_error_m": cut["position_error_m"],
              "feasible": movement[0]["feasible"] and clearance["clear"],
              "valid_physics": checks[0]["valid_physics"], "settled": checks[0]["settled"],
              "hole": hole, "motion": movement[0], "soil_checks": checks[0], "actual_clearance": clearance,
              "captured_graph_used": simulator.graph is not None, "wall_seconds": time.perf_counter()-started}
    write_json(output/"stroke.json", finite_json(result))
    return result


def run_cases(output, names=None, overrides=None, case_set="default"):
    """One independent frozen stroke and one independent episode per case."""
    output = Path(output)
    for name in names or CASE_SETS[case_set]:
        folder = output/name
        folder.mkdir(parents=True, exist_ok=True)
        assert not (folder/"case.json").exists(), "Use a fresh output folder"
        override = merge(case_overrides(name, case_set), overrides or {})
        sources = sorted((ROOT/"src/newton_demo/earth_hole").glob("*.py"))
        write_json(folder/"case.json", {"case": name, "case_set": case_set, "override": override, "plan": case_plan(case_set),
                   "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
        timings = {}
        for measurement in ("stroke", "episode"):
            command = [sys.executable, "-m", "newton_demo.earth_hole.numerics_v2", "--measurement", measurement,
                       "--case-set", case_set, "--case", name, "--output", str(folder/measurement),
                       "--override", json.dumps(override)]
            started = time.perf_counter()
            with (folder/f"{measurement}.log").open("w") as log:
                code = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            timings[measurement] = {"exit_code": code, "wall_seconds": time.perf_counter()-started}
            write_json(folder/"timings.json", timings)
            print(f"{name} {measurement}: {timings[measurement]}", flush=True)
        if any(row["exit_code"] for row in timings.values()):
            raise RuntimeError(f"{name}: a measurement failed; inspect its log and partial report")


def read_json(path):
    # Slurm can kill a task while writing its final JSON. Keep completed siblings.
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def read_state(path):
    try:
        with np.load(path) as state:
            return {key: state[key] for key in state.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return None  # A timeout may leave the NPZ only partly written.


def read_stroke(folder, fine=False):
    result = read_json(folder/"stroke.json")
    if result is None:
        return None, None
    config = read_json(folder/"config.json")
    if fine:
        config = merge(config, {"metric": {"grid_spacing_m": .01}})
    state = read_state(folder/"state.npz")
    if state is None:
        return None, None
    initial = state["initial"][0]
    hole, fields = cylinder_fill(initial, state["particles"][0],
                                np.full(len(initial), float(state["particle_mass"])), config, state["removed"][0])
    return dict(result, hole=hole, simulation=config["simulation"]), fields


def failure_reasons(row):
    reasons = []
    if not row["feasible"]:
        motion = row.get("motion", {})
        failures = {reason for phase in [motion.get("dig", {}), *motion.get("rests", [])]
                    for reason in phase.get("failure_reasons", [])}
        if not row.get("actual_clearance", {}).get("clear", True):
            failures.add("outline_clearance")
        reasons.append("infeasible"+(": "+", ".join(sorted(failures)) if failures else ""))
    if not row["valid_physics"]:
        checks = row.get("soil_checks", {})
        failures = set(checks.get("dig", {}).get("invalid_reasons", []))
        for rest in checks.get("rests", []):
            # removal.dig_step excludes this diagnostic for parked holds.
            failures.update(set(rest.get("invalid_reasons", [])) - {"unaccounted_soil_momentum"})
        reasons.append("invalid physics"+(": "+", ".join(sorted(failures)) if failures else ""))
    return reasons


def read_episode(folder, fine=False):
    run = read_json(folder/"episode.json")
    if run is None:
        return None
    rows = [row for path in sorted((folder/"cycles").glob("*.json")) if (row := read_json(path)) is not None]
    terminal = read_json(folder/"terminal.json")
    reason = terminal["stop_reason"] if terminal else (rows[-1]["stop_reason"] if rows else None)
    complete = reason is not None
    fills = [row["cylinder_fill_fraction"] for row in rows]
    final_fill = fills[-1] if fills else run["initial_hole"]["cylinder_fill_fraction"]
    metric_complete = True
    if fine:
        config = merge(run["config"], {"metric": {"grid_spacing_m": .01}})
        state = read_state(folder/"initial_state.npz")
        if state is None:
            return None
        initial = state["particles"][0]
        masses = np.full(len(initial), float(state["particle_mass"]))
        fills = []
        for row in rows:
            path = folder/f"state_{row['cycle']:03d}.npz"
            state = read_state(path)
            if state is None:
                fills.append(None)  # Ledger was committed before the particle snapshot.
                continue
            hole, _ = cylinder_fill(initial, state["particles"][0], masses, config, state["removed"][0])
            fills.append(hole["cylinder_fill_fraction"])
        final_fill = fills[-1] if fills else cylinder_fill(initial, initial, masses, config)[0]["cylinder_fill_fraction"]
        metric_complete = all(fill is not None for fill in fills)
    feasible = all(row["feasible"] for row in rows)
    valid = all(row["valid_physics"] for row in rows)
    settled = bool(rows) and rows[-1]["soil_checks"]["settled"]
    mass = sum(row["removed_mass_kg"] for row in rows)
    energy = sum(row["estimated_pump_energy_j"] for row in rows)
    passed = None
    if complete and metric_complete:
        passed = feasible and valid and settled and final_fill <= run["config"]["tolerances"]["cylinder_fill_fraction"]
    return {"complete": complete, "metric_complete": metric_complete, "stop_reason": reason,
            "simulation": run["config"]["simulation"],
            "cycles_used": len(rows), "passed": passed, "final_fill_fraction": final_fill,
            "fill_fraction_per_cycle": fills, "removed_mass_kg": mass, "estimated_pump_energy_j": energy,
            "energy_per_kg_j": energy/mass if mass else None,
            "infeasible_count": sum(not row["feasible"] for row in rows),
            "failure_reasons": sorted({reason for row in rows for reason in failure_reasons(row)}),
            "feasible": feasible, "valid_physics": valid, "settled": settled}


def fill_fraction(row, measurement):
    return row["hole"]["cylinder_fill_fraction"] if measurement == "stroke" else row["final_fill_fraction"]


def comparable(row, measurement):
    return (row is not None and row["feasible"] and row["valid_physics"] and row["settled"]
            and (measurement == "stroke" or (row["complete"] and row["metric_complete"])))


def unqualified_reasons(row, measurement):
    if row is None:
        return [f"partial: missing {measurement} data"]
    reasons = failure_reasons(row) if measurement == "stroke" else list(row["failure_reasons"])
    if not row["settled"]:
        reasons.append("unsettled")
    if measurement == "episode":
        if not row["complete"]:
            reasons.append("partial: episode incomplete")
        if not row["metric_complete"]:
            reasons.append("partial: missing metric states")
    return reasons


def report(output, report_path=None, case_set="default"):
    output = Path(output)
    cases = CASE_SETS[case_set]
    nominal, repeat_name = list(cases)[:2]
    rows, surfaces = {}, {}
    for name in [*cases, "metric_10mm"]:
        folder = output/(nominal if name == "metric_10mm" else name)
        stroke, fields = read_stroke(folder/"stroke", fine=name == "metric_10mm")
        rows[name] = {"case": name, "stroke": stroke, "episode": read_episode(folder/"episode", fine=name == "metric_10mm")}
        surfaces[name] = fields
    spread, spans = {}, {}
    unresolved = []
    for measurement in ("stroke", "episode"):
        base = rows[nominal][measurement]
        repeat = rows[repeat_name][measurement]
        spread[measurement] = None
        if comparable(base, measurement) and comparable(repeat, measurement):
            a, b = fill_fraction(base, measurement), fill_fraction(repeat, measurement)
            if a is not None and b is not None:
                spread[measurement] = abs(b-a)*100
        for name, row in rows.items():
            measured = row[measurement]
            if measured is None or base is None:
                continue
            a, b = fill_fraction(base, measurement), fill_fraction(measured, measurement)
            delta = None if a is None or b is None else 100*(b-a)
            measured["fill_change_pp"] = delta
            measured["fill_change_flag"] = delta is not None and abs(delta) > 2
            measured["comparable_to_nominal"] = comparable(base, measurement) and comparable(measured, measurement)
            for key in ("removed_mass_kg", "estimated_pump_energy_j", "energy_per_kg_j"):
                if key in measured and measured[key] is not None and base[key] is not None:
                    measured[f"change_{key}"] = measured[key]-base[key]
            if measured["fill_change_flag"] and measured["comparable_to_nominal"]:
                unresolved.append(f"{name}/{measurement}")
        qualified = [(fill_fraction(row[measurement], measurement), name) for name, row in rows.items()
                     if comparable(row[measurement], measurement)]
        spans[measurement] = None
        if len(qualified) >= 2:
            low, high = min(qualified), max(qualified)
            spans[measurement] = 100*(high[0]-low[0])
            if spans[measurement] > 2:
                unresolved.append(f"{measurement} span {low[1]} to {high[1]}")
    # Compare each stroke's terrain change from its own settled start, as in numerics.py.
    base_fields = surfaces[nominal]
    if base_fields is not None:
        for name, fields in surfaces.items():
            if fields is None or name == "metric_10mm":
                continue
            change = (fields["final_surface"]-fields["initial_surface"])-(base_fields["final_surface"]-base_fields["initial_surface"])
            mask = base_fields["footprint_weights"] >= .5
            rows[name]["stroke"]["surface_difference_m"] = {
                "signed_mean": float(change[mask].mean()), "mean_absolute": float(np.abs(change[mask]).mean())}
    unqualified = [{"case": name, "measurement": measurement, "reasons": reasons}
                   for name, row in rows.items() for measurement in ("stroke", "episode")
                   if (reasons := unqualified_reasons(row[measurement], measurement))]
    result = {"case_set": case_set, "nominal": nominal, "repeat": repeat_name,
              "rows": list(rows.values()), "nominal_repeat_spread_pp": spread,
              "valid_setting_span_pp": spans,
              "unresolved_comparisons": unresolved, "unqualified_cases": unqualified,
              "complete": all(row["stroke"] is not None and row["episode"] is not None
                              and row["episode"]["complete"] and row["episode"]["metric_complete"] for row in rows.values())}
    path = Path(report_path) if report_path else output/"numerics.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path.with_suffix(".json"), finite_json(result))
    path.write_text(render_table(result))
    return result


def render_table(result):
    def number(value, scale=1):
        return "NA" if value is None else f"{scale*value:.3f}"

    def changed(row, key):
        return f"{number(row[key])} ({number(row.get('change_'+key))})"

    def fill(row, measurement):
        flag = " FLAG" if row.get("fill_change_flag") else ""
        qualified = "" if row.get("comparable_to_nominal") else " unqualified"
        return f"{number(fill_fraction(row, measurement), 100)} / {number(row.get('fill_change_pp'))}{flag}{qualified}"

    cpu = any(row[k] is not None and row[k]["simulation"]["device"] == "cpu"
              for row in result["rows"] for k in ("stroke", "episode"))
    lines = ["Second-design numerical sensitivity. Parentheses are signed changes from nominal.",
             f"Case set: {result['case_set']}; nominal: {result['nominal']}; repeat: {result['repeat']}.",
             "CPU diagnostic data; GPU qualification remains open." if cpu else "",
             "Fill columns show percent / change in percentage points; FLAG means |change| > 2 points.",
             "Unqualified comparisons include partial, infeasible, invalid or unsettled runs. NA means unavailable.",
             "Repeat spread uses two qualified nominal runs (complete for episodes); it is an absolute difference, not a confidence interval.",
             "Surface columns compare lowering from each settled start in the nominal hole footprint.",
             "metric_10mm remeasures nominal saved particles only; its pass is the saved endpoint, not a rerun of stopping or stroke choices. Surface difference is NA for this grid change.",
             "Energy is a quasi-static estimate. Torque order is boom / stick / bucket. F/V/S = feasible / valid / settled.", "",
             "Early curl shows the trip flag / cut fraction. A tripped stroke leaves the frozen cut early, so its cut error is not full-cut tracking error.", "",
             "| Case | Stroke kg (delta) | Stroke J (delta) | Peaks Nm | Cut mm | Early curl / cut fraction | F/V/S | Stroke fill % / delta pp | Repeat pp | Surface signed / abs mm | Episode status | Cycles | Pass | Final fill % / delta pp | Repeat pp | Fill % per cycle | Episode kg (delta) | J/kg (delta) | Infeasible |",
             "|"+" --- |"*19]
    for row in result["rows"]:
        stroke, episode = row["stroke"], row["episode"]
        values = [row["case"]]
        if stroke:
            surface = stroke.get("surface_difference_m", {})
            dig = stroke.get("motion", {}).get("dig", {})
            early_curl = str(dig["early_curl"]) if "early_curl" in dig else "NA"
            values += [changed(stroke, "removed_mass_kg"), changed(stroke, "estimated_pump_energy_j"),
                       " / ".join(number(t) for t in stroke["peak_torques_nm"]), number(stroke["cut_deadline_error_m"], 1000),
                       early_curl+" / "+number(dig.get("early_curl_cut_fraction")),
                       "/".join(str(stroke[k]) for k in ("feasible", "valid_physics", "settled")), fill(stroke, "stroke"),
                       number(result["nominal_repeat_spread_pp"]["stroke"]),
                       " / ".join(number(surface.get(k), 1000) for k in ("signed_mean", "mean_absolute"))]
        else:
            values += ["NA"]*9
        if episode:
            status = episode["stop_reason"] if episode["complete"] else "partial"
            if not episode["metric_complete"]:
                status += "; missing metric states"
            values += [status, str(episode["cycles_used"]), str(episode["passed"]) if episode["passed"] is not None else "NA",
                       fill(episode, "episode"), number(result["nominal_repeat_spread_pp"]["episode"]),
                       ", ".join(number(f, 100) for f in episode["fill_fraction_per_cycle"]),
                       changed(episode, "removed_mass_kg"), changed(episode, "energy_per_kg_j"), str(episode["infeasible_count"])]
        else:
            values += ["missing"]+["NA"]*8
        lines.append("| "+" | ".join(values)+" |")
    lines += ["", ("The pass rule is not resolved at the 2 percentage point tolerance: "+", ".join(result["unresolved_comparisons"])+"."
                   if result["unresolved_comparisons"] else "No qualified difference above 2 percentage points is present in the available data."),
              "All cases available." if result["complete"] else "Partial study; missing or incomplete cases remain.",
              "Valid-setting fill spans (pp): stroke "+number(result["valid_setting_span_pp"]["stroke"])
              +", episode "+number(result["valid_setting_span_pp"]["episode"])+"."]
    if result["unqualified_cases"]:
        lines.append("Unqualified cases: "+"; ".join(
            f"{row['case']}/{row['measurement']} ({', '.join(row['reasons'])})"
            for row in result["unqualified_cases"])+".")
    lines += ["This report makes no freeze decision.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case-set", choices=CASE_SETS, default="default")
    parser.add_argument("--case")
    parser.add_argument("--case-index", type=int)
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--measurement", choices=("stroke", "episode"))
    parser.add_argument("--override", type=json.loads)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--report-path", type=Path)
    args = parser.parse_args()
    cases = CASE_SETS[args.case_set]
    if args.case is not None and args.case not in cases:
        parser.error(f"--case must be in {args.case_set}: {', '.join(cases)}")
    if args.case_index is not None and args.case_index not in range(len(cases)):
        parser.error(f"--case-index must be between 0 and {len(cases)-1} for {args.case_set}")
    if args.list_cases:
        print(json.dumps(case_plan(args.case_set), indent=2))
        return
    assert args.output is not None, "--output is required"
    name = list(cases)[args.case_index] if args.case_index is not None else args.case
    if args.report_only:
        result = report(args.output, args.report_path, args.case_set)
        print(json.dumps({key: result[key] for key in (
            "complete", "nominal_repeat_spread_pp", "unresolved_comparisons", "unqualified_cases")}, indent=2))
    elif args.measurement:
        assert name is not None
        config = load_config(FROZEN_CONFIG if args.measurement == "stroke" else CONFIG,
                             merge(case_overrides(name, args.case_set), args.override or {}))
        if args.measurement == "stroke":
            result = run_frozen(config, args.output)
        else:
            from .cylinder_episode import run_episode
            result = run_episode(config, args.output)
        raise SystemExit(0 if result["feasible"] and result["valid_physics"] else 1)
    else:
        run_cases(args.output, [name] if name else None, args.override, args.case_set)


if __name__ == "__main__":
    main()
