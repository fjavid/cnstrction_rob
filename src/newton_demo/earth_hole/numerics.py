"""One-factor numerical sensitivity of one frozen stroke (Batch 6, `validate --check numerics`).

Every case runs the same stroke, cut from the settled bed, with one numerical factor changed
from the nominal setting; `refined_30mm` changes grid, time step and iterations together, and
`third_25mm` is a third, finer setting on the same path. Each case is a separate process
(`run_cases`), so GPU memory and caches start fresh. `validate_numerics` reads the saved runs,
recomputes the hole metrics from the saved particles with the current metric code, and
compares every case with the nominal one against the specification's targets: 10 % for
estimated energy and peak loads, 5 % of the required volume for terrain volumes, and the
task's bottom height tolerance for the mean final-surface difference in the bottom footprint.
The evaluation-grid factor needs no simulation: the nominal particles are measured again on a
10 mm metric grid.
"""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from newton_demo.common import ROOT, write_json
from newton_demo.earth_articulated.metrics import finite_json

from .pilot_report import GATED, INTER_SETTING_TARGET, METRICS, VOLUMES, VOLUME_TARGET, current_hole, pilot_row

CONFIG = ROOT/"configs/earth_hole/numerics.json"
NO_SNAPSHOTS = {"visualization": {"record_particles": False}}
CASES = {
    "nominal_40mm": ("40 mm grid, 27 per cell, 5 ms, 50 iterations (nominal)", {}),
    "dt_2p5ms": ("coupling step 2.5 ms", {"simulation": {"coupling_dt_s": .0025}}),
    "iterations_100": ("100 MPM iterations", {"simulation": {"mpm_iterations": 100}}),
    "grid_30mm": ("30 mm grid, 27 per cell", {"simulation": {"grid_spacing_m": .03, "particle_spacing_m": .01, "cells_per_world": 65536}}),
    "ppc_64": ("40 mm grid, 64 per cell", {"simulation": {"particle_spacing_m": .01}}),
    "seed_1": ("particle sampling seed 1", {"simulation": {"seed": 1}}),
    "seed_2": ("particle sampling seed 2", {"simulation": {"seed": 2}}),
    "graph_off": ("CUDA graphs off", {"simulation": {"cuda_graph": False}}),
    "deep_bed": ("floor 0.12 m lower", {"site": {"floor_z_m": -.12, "bed_height_m": .38, "wall_height_m": .38}}),
    "refined_30mm": ("30 mm, 27 per cell, 2.5 ms, 100 iterations", {"simulation": {
        "grid_spacing_m": .03, "particle_spacing_m": .01, "coupling_dt_s": .0025, "rigid_dt_s": .000625,
        "mpm_iterations": 100, "cells_per_world": 65536}}),
    "third_25mm": ("25 mm, 27 per cell, 2.5 ms, 100 iterations", {"simulation": {
        "grid_spacing_m": .025, "particle_spacing_m": .025/3, "coupling_dt_s": .0025, "rigid_dt_s": .000625,
        "mpm_iterations": 100, "cells_per_world": 131072}}),
}
SAMPLING = ["nominal_40mm", "seed_1", "seed_2"]
SETTINGS = ["nominal_40mm", "refined_30mm", "third_25mm"]


def merge(base, changes):
    out = dict(base)
    for key, value in changes.items():
        out[key] = merge(base.get(key, {}), value) if isinstance(value, dict) else value
    return out


def run_cases(output, names=None):
    """Run the cases one after another, each in its own process; skip a case whose summary exists."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in names or CASES:
        if (output/name/"summary.json").exists():
            continue
        override = json.dumps(merge(NO_SNAPSHOTS, CASES[name][1]))
        command = [sys.executable, "-m", "newton_demo.earth_hole.cli", "simulate", "--config", str(CONFIG.relative_to(ROOT)),
                   "--override", override, "--output", str(output/name)]
        started = time.perf_counter()
        with open(output/f"{name}.log", "w") as log:
            log.write(" ".join(command[:-3]+[f"'{override}'"]+command[-2:])+"\n")
            log.flush()
            code = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"{name}: exit {code}, {time.perf_counter()-started:.0f} s", flush=True)


def surface_difference(fields_a, fields_b):
    change = (fields_b["final_surface"]-fields_b["initial_surface"])-(fields_a["final_surface"]-fields_a["initial_surface"])
    weights = fields_a["weights"]
    out = {}
    for name, mask in (("bottom_footprint", weights["bottom_footprint"] >= .5), ("top_footprint", weights["top_footprint"] >= .5),
                       ("spoil_zone", weights["spoil"] >= .5)):
        out[name] = {"signed_mean_m": float(change[mask].mean()), "mean_absolute_m": float(np.abs(change[mask]).mean()),
                     "largest_absolute_m": float(np.abs(change[mask]).max())}
    return out


def compare(base, row, base_fields, fields):
    return {"relative": {key: row[key]/base[key]-1 for key in METRICS},
            "volume_fraction_of_required": {key: (row[key]-base[key])/base["required_volume_m3"] for key in VOLUMES},
            "mass_fraction_of_required": {key: (row[key]-base[key])/base["required_mass_kg"]
                                          for key in ["spoil_net_gain_kg", "excavation_net_loss_kg", "other_ground_net_gain_kg"]},
            "surface": surface_difference(base_fields, fields)}


def plot_numerics(rows, comparisons, tolerance, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, ink, muted = "#257de0", "#191919", "#666666"
    names = [row["case"] for row in rows if row["case"] != "nominal_40mm"]
    panels = [("Estimated pump energy", lambda c: 100*c["relative"]["estimated_pump_energy_j"], 100*INTER_SETTING_TARGET, "% of nominal"),
              ("Peak stick torque", lambda c: 100*c["relative"]["peak_stick_torque_nm"], 100*INTER_SETTING_TARGET, "% of nominal"),
              ("Soil delivered to the spoil zone", lambda c: 100*c["mass_fraction_of_required"]["spoil_net_gain_kg"], None, "% of required mass"),
              ("Missing volume", lambda c: 100*c["volume_fraction_of_required"]["missing_volume_m3"], 100*VOLUME_TARGET, "% of required volume"),
              ("Final surface, bottom footprint", lambda c: 1e3*c["surface"]["bottom_footprint"]["mean_absolute_m"], 1e3*tolerance, "mean |difference| (mm)")]
    figure, axes = plt.subplots(1, len(panels), figsize=(2.6*len(panels)+2.8, .42*len(names)+2.2), sharey=True)
    for axis, (title, value, limit, unit) in zip(axes, panels):
        values = [value(comparisons[name]) for name in names]
        axis.axvline(0, color=ink, linewidth=.8)
        if limit is not None:
            for edge in ((limit,) if title.startswith("Final") else (-limit, limit)):
                axis.axvline(edge, color=muted, linewidth=.8, linestyle="--")
        axis.scatter(values, range(len(names)), s=36, color=blue, edgecolor="white", linewidth=.6, zorder=3)
        for index, number in enumerate(values):
            axis.annotate(f"{number:+.1f}" if not title.startswith("Final") else f"{number:.1f}", (number, index),
                          xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color=ink)
        span = max(1.15*max(abs(v) for v in values), 1.2*(limit or 0), 5.)
        axis.set_xlim(-span if not title.startswith("Final") else 0, span)
        axis.set_title(title, fontsize=8.5, color=ink, loc="left")
        axis.set_xlabel(unit, fontsize=8, color=muted)
        axis.tick_params(labelsize=7.5, colors=muted, length=0)
        axis.grid(axis="x", color="#eeeeee", linewidth=.6)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([CASES.get(name, (name,))[0] for name in names], fontsize=8, color=ink)
    axes[0].set_ylim(len(names)-.4, -.8)
    figure.suptitle("One stroke, one numerical factor changed at a time: difference from the nominal setting. "
                    "Dashed: the specification's target where one is declared. Energy is a quasi-static estimate",
                    fontsize=9.5, color=ink, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def validate_numerics(output):
    from .metrics import evaluate_hole
    output = Path(output)
    missing = [name for name in CASES if not (output/name/"summary.json").exists()]
    assert not missing, f"Numerics runs missing: {missing}"
    holes = {name: current_hole(output/name) for name in CASES}
    rows = [pilot_row(output/name, holes[name][0]) for name in CASES]
    by = {row["case"]: row for row in rows}
    base = by["nominal_40mm"]
    comparisons = {name: compare(base, by[name], holes["nominal_40mm"][1], holes[name][1]) for name in CASES if name != "nominal_40mm"}
    config = json.loads((output/"nominal_40mm/scoop/config.json").read_text())
    tolerance = config["tolerances"]["bottom_height_m"]
    # Evaluation grid: the nominal particles measured on a 10 mm metric grid.
    run = output/"nominal_40mm/scoop"
    from .simulate import bucket_mask
    with np.load(run/"trajectory.npz") as data:
        initial, final, pose = data["initial_particles"], data["particles"][0], data["body_poses"][-1, 0, 3]
        masses = np.full(len(initial), float(data["particle_mass"]))
    carried = bucket_mask(final, pose, config)
    fine_metric, _ = evaluate_hole(initial, final, masses, config, in_bucket=carried, spacing=.01)
    evaluation = {key: (fine_metric[key]-holes["nominal_40mm"][0][key])/base["required_volume_m3"] for key in VOLUMES}

    def within(name):
        c = comparisons[name]
        return {"loads": max(abs(c["relative"][key]) for key in GATED) <= INTER_SETTING_TARGET,
                "volumes": max(abs(value) for value in c["volume_fraction_of_required"].values()) <= VOLUME_TARGET,
                "surface": c["surface"]["bottom_footprint"]["mean_absolute_m"] <= tolerance}
    targets = {name: within(name) for name in comparisons}
    sampling = {key: float(np.ptp([by[name][key] for name in SAMPLING])) for key in [*METRICS, *VOLUMES]}
    setting_steps = [compare(by[a], by[b], holes[a][1], holes[b][1]) for a, b in zip(SETTINGS, SETTINGS[1:])]
    checks = {
        "every_case_valid_and_feasible": all(row["valid_physics"] and row["feasible"] and row["settled"] for row in rows),
        "graph_parity": max(abs(value) for value in comparisons["graph_off"]["relative"].values()) <= 1e-3,
        "loads_within_target_for_every_factor": all(t["loads"] for t in targets.values()),
        "volumes_within_target_for_every_factor": all(t["volumes"] for t in targets.values()),
        "surface_within_tolerance_for_every_factor": all(t["surface"] for t in targets.values()),
        "evaluation_grid_within_volume_target": max(abs(value) for value in evaluation.values()) <= VOLUME_TARGET,
    }
    plot_numerics(rows, comparisons, tolerance, output/"numerics.png")
    sources = sorted((ROOT/"src/newton_demo/earth_hole").glob("*.py"))+[CONFIG]
    result = finite_json({
        "passed": all(checks.values()), "checks": checks, "targets_by_case": targets, "rows": rows,
        "comparisons_with_nominal": comparisons, "evaluation_grid_10mm_minus_20mm_fraction_of_required": evaluation,
        "sampling_range": sampling, "setting_steps": dict(zip(["nominal_to_refined", "refined_to_third"], setting_steps)),
        "cases": {name: description for name, (description, _) in CASES.items()},
        "declared_limits": {"inter_setting_target": INTER_SETTING_TARGET, "volume_target_fraction_of_required": VOLUME_TARGET,
                            "bottom_height_tolerance_m": tolerance},
        "note": "Hydraulic energy is a quasi-static estimate. Hole metrics are recomputed from saved particles.",
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    })
    write_json(output/"numerics_validation.json", result)
    return result
