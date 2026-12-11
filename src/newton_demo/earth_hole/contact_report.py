"""`validate --check contact`: tables, figures and checks from the saved contact diagnostics."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from newton_demo.common import provenance, write_csv, write_json
from .contact import FAILED_CASES, NUMERICS, SEEDS, momentum_balance

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
# Acceptance limits for the diagnostics. The first six were declared before the sweeps were run.
# The last two were written with the watertight repair: the load limit before its full stage ran
# (after one smoke test), the hold limit after the hold scenes had run.
LIMITS = {
    "reproduction_relative_difference": 1e-6,   # preserved failures rerun with their saved inputs
    "monitor_relative_difference": 1e-6,        # logging must not change the physics
    "static_force_relative_error": .01,         # soil force on the arm against the carried weight
    "static_moment_relative_error": .02,        # per joint: wrench against weight and controller
    "momentum_net_residual_fraction": .01,      # absolute residual over all three axes, as a fraction of the impulse on the moving bodies
    "closed_wall_passage_fraction_of_peak_cavity_mass": .01,
    "repair_mean_load_relative_change": .02,    # a numerical repair must leave mean peak force and energy alone
    "hold_carried_mass_relative_change": .01,   # cavity plus wall-skin mass over the 8 s hold
}
PATHS = {"nominal_k6": "baseline\nK6", "k6_cem": "CEM\nK6", "k6_finite_difference": "finite diff.\nK6",
         "k6_surrogate": "surrogate\nK6", "nominal_k8": "baseline\nK8", "k8_surrogate": "surrogate\nK8"}
METRICS = {"maximum_tracking_error_m": "Peak path error (m)",
           "maximum_final_bucket_wall_penetration_m": "Final wall-slab depth (m)",
           "retained_mass_kg": "Strict cavity mass (kg)", "carried_mass_kg": "Carried mass (kg)",
           "pump_energy_j": "Estimated pump input (J)", "peak_soil_force_n": "Peak soil force (N)"}


def read_rows(path):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if value in ("True", "False"):
                row[key] = value == "True"
            else:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def stage_rows(folder):
    """One row per world of every finished run of a stage, with the physical checks
    recomputed from the saved summaries and raw momentum and impulse arrays."""
    folder = Path(folder)
    rows, cache, position = read_rows(folder/"rows.csv"), {}, {}
    for row in rows:
        case = row["case"]
        if case not in cache:
            summary = json.loads((folder/case/"summary.json").read_text())
            with np.load(folder/case/"diagnostics.npz") as archive:
                balance = momentum_balance(archive["soil_momentum"], archive["collider_impulse"],
                    summary["total_particle_mass_kg"], summary["config"]["simulation"]["mpm_dt_s"])
            cache[case] = (summary, balance["residual_fraction_of_moving_body_impulse"])
        summary, momentum = cache[case]
        world = position.get(case, 0)
        position[case] = world+1
        source, sim = summary["rows"][world], summary["config"]["simulation"]
        static, passage = source["static"], source["passage"]
        scale = np.abs(static["weight_moment_nm"]).max()
        wrench = np.asarray(static["wrench_moment_nm"])
        row.update(
            static_force_relative_error=abs(static["soil_vertical_force_n"]+static["carried_weight_n"])/static["carried_weight_n"],
            static_moment_relative_error=float(max(np.abs(wrench-static["weight_moment_nm"]).max(),
                                                   np.abs(wrench+static["controller_moment_nm"]).max())/scale),
            momentum_residual_fraction=momentum,
            closed_wall_passage_fraction=(passage["closed_wall_outflow_mass_kg"]+passage["closed_wall_inflow_mass_kg"])
                /passage["maximum_cavity_mass_kg"],
            closed_wall_particle_count=passage["closed_wall_outflow_particle_count"]+passage["closed_wall_inflow_particle_count"],
            hold_outflow_mass_kg=passage["closed_wall_outflow_mass_during_hold_kg"],
            floor_leak=row["maximum_ground_penetration_m"] > .5*sim["grid_spacing_m"],
            tracking_limit_m=summary["config"]["objective"]["tracking_error_limit_m"],
            wall_penetration_limit_m=sim["maximum_bucket_wall_penetration_m"],
            floor_exits=source.get("floor_exits", {}).get("first", []))
    return rows


def gate_table(rows):
    """Per path and numerical reference: how many samplings trip each gate, and the metric ranges."""
    table = []
    for preset in NUMERICS:
        for trajectory in dict.fromkeys(row["trajectory"] for row in rows):
            group = [row for row in rows if row["preset"] == preset and row["trajectory"] == trajectory]
            if not group:
                continue
            entry = {"trajectory": trajectory, "preset": preset, "samplings": len(group),
                     "feasible": sum(row["feasible"] for row in group),
                     "tracking_failures": sum("tracking" in str(row["failure_reasons"]) for row in group),
                     "wall_penetration_failures": sum("bucket_wall_penetration" in str(row["failure_reasons"]) for row in group),
                     "floor_leaks": sum(row["floor_leak"] for row in group),
                     "passage_above_limit": sum(row["closed_wall_passage_fraction"]
                         > LIMITS["closed_wall_passage_fraction_of_peak_cavity_mass"] for row in group),
                     "hold_outflow_runs": sum(row["hold_outflow_mass_kg"] > 0 for row in group)}
            for key in [*METRICS, "closed_wall_passage_fraction", "static_force_relative_error",
                        "static_moment_relative_error", "momentum_residual_fraction", "maximum_wall_slab_depth_m"]:
                values = np.array([row[key] for row in group], dtype=float)
                entry.update({key+"_mean": float(values.mean()), key+"_std": float(values.std(ddof=1)) if len(values) > 1 else 0.,
                              key+"_min": float(values.min()), key+"_max": float(values.max())})
            table.append(entry)
    return table


def preset_shift(table):
    """Refined minus nominal mean of each metric, as a fraction and in units of sampling scatter."""
    shifts = []
    for trajectory in dict.fromkeys(entry["trajectory"] for entry in table):
        nominal, refined = [next(entry for entry in table if entry["trajectory"] == trajectory and entry["preset"] == preset)
                            for preset in ["nominal", "refined"]]
        row = {"trajectory": trajectory}
        for key in METRICS:
            scatter = np.sqrt(.5*(nominal[key+"_std"]**2+refined[key+"_std"]**2))
            row[key+"_relative_shift"] = refined[key+"_mean"]/nominal[key+"_mean"]-1
            row[key+"_shift_over_scatter"] = (refined[key+"_mean"]-nominal[key+"_mean"])/max(scatter, 1e-12)
        shifts.append(row)
    return shifts


def sweep_table(rows, table):
    """Each one-factor change against the same-sampling reference run.

    One run is compared with one run, so a change below about three sampling
    deviations cannot be told from resampling the particles.
    """
    reference = {row["trajectory"]: row for row in rows if row["factor"] == "reference"}
    scatter = {entry["trajectory"]: entry for entry in table if entry["preset"] == "refined"}
    result = []
    for row in rows:
        if row["factor"] == "reference":
            continue
        base, spread = reference[row["trajectory"]], scatter[row["trajectory"]]
        entry = {"factor": row["factor"], "trajectory": row["trajectory"],
                 "failure_reasons": row["failure_reasons"], "reference_failure_reasons": base["failure_reasons"],
                 "closed_wall_passage_fraction": row["closed_wall_passage_fraction"],
                 "maximum_wall_slab_depth_m": row["maximum_wall_slab_depth_m"], "floor_leak": row["floor_leak"],
                 "momentum_residual_fraction": row["momentum_residual_fraction"], "wall_seconds": row["wall_seconds"]}
        for key in METRICS:
            entry[key] = row[key]
            entry[key+"_relative_change"] = row[key]/base[key]-1 if base[key] else None
            entry[key+"_change_over_scatter"] = (row[key]-base[key])/max(spread[key+"_std"], 1e-12)
        result.append(entry)
    return result


def factor_summary(table):
    """Per factor: the largest relative change over the four paths, per metric."""
    rows = []
    for factor in dict.fromkeys(entry["factor"] for entry in table):
        group = [entry for entry in table if entry["factor"] == factor]
        row = {"factor": factor, "floor_leaks": sum(entry["floor_leak"] for entry in group),
               "largest_closed_wall_passage_fraction": max(entry["closed_wall_passage_fraction"] for entry in group),
               "largest_wall_slab_depth_m": max(entry["maximum_wall_slab_depth_m"] for entry in group),
               "largest_momentum_residual_fraction": max(entry["momentum_residual_fraction"] for entry in group)}
        for key in ["maximum_tracking_error_m", "peak_soil_force_n", "retained_mass_kg", "pump_energy_j"]:
            changes = np.array([entry[key+"_relative_change"] for entry in group], dtype=float)
            sigmas = np.array([entry[key+"_change_over_scatter"] for entry in group], dtype=float)
            row[key+"_mean_relative_change"] = float(changes.mean())
            row[key+"_largest_relative_change"] = float(changes[np.abs(changes).argmax()])
            row[key+"_largest_change_over_scatter"] = float(sigmas[np.abs(sigmas).argmax()])
        rows.append(row)
    return rows


def style(axis, title=None, xlabel=None, ylabel=None):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color="#e6e6e6", linewidth=.6)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8)
    if title:
        axis.set_title(title, fontsize=9, color=INK, loc="left")
    if xlabel:
        axis.set_xlabel(xlabel, fontsize=8, color=MUTED)
    if ylabel:
        axis.set_ylabel(ylabel, fontsize=8, color=MUTED)


def plot_failures(root, output):
    """Path error, soil force and deepest wall-slab particle for each preserved failure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(FAILED_CASES), 3, figsize=(11, 2.1*len(FAILED_CASES)), sharex=True)
    for row, case in enumerate(FAILED_CASES):
        folder = root/"reproduce"/case/"monitored"
        summary = json.loads((folder/"summary.json").read_text())
        sim, objective = summary["config"]["simulation"], summary["config"]["objective"]
        limit = sim["maximum_bucket_wall_penetration_m"]
        with np.load(folder/"diagnostics.npz") as archive:
            error, force, depth = archive["tracking_error"][:, 0], archive["body_force"][:, 0], archive["passage_depth"][:, 0]
        coupling = np.arange(len(depth))*sim["mpm_dt_s"]
        axes[row, 0].plot(np.arange(len(error))*sim["rigid_dt_s"], 1e3*error, color=BLUE, linewidth=1.2)
        axes[row, 0].axhline(1e3*objective["tracking_error_limit_m"], color=INK, linewidth=.8, linestyle="--")
        axes[row, 1].plot(coupling, np.linalg.norm(force, axis=-1), color=BLUE, linewidth=.8)
        axes[row, 2].plot(coupling, 1e3*depth, color=BLUE, linewidth=1.2)
        axes[row, 2].axhline(1e3*limit, color=INK, linewidth=.8, linestyle="--")
        reasons = ", ".join(summary["rows"][0]["failure_reasons"])
        style(axes[row, 0], f"{case}: path error (mm). Fails {reasons}")
        style(axes[row, 1], "Soil force on the arm (N)")
        style(axes[row, 2], "Deepest particle centre in a wall slab (mm)")
        for axis in axes[row]:
            axis.axvspan(sim["settle_s"], sim["settle_s"]+summary["config"]["trajectory"]["duration_s"],
                         color="#f2f2f2", zorder=0)
    for axis in axes[-1]:
        axis.set_xlabel("Time (s). Shaded: commanded motion. Dashed: preserved limit", fontsize=8, color=MUTED)
    figure.suptitle("Preserved finer-reference failures, rerun with saved inputs (30 mm grid, 2.5 ms coupling)",
                    fontsize=10, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(output/"failure_timelines.png", dpi=170)
    plt.close(figure)


def plot_variability(rows, limits, output):
    """Every sampling of every path at both references, one panel per metric."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trajectories = list(dict.fromkeys(row["trajectory"] for row in rows))
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for axis, (key, label) in zip(axes.ravel(), METRICS.items()):
        for offset, preset, color in [(-.16, "nominal", BLUE), (.16, "refined", ORANGE)]:
            for index, trajectory in enumerate(trajectories):
                values = [row[key] for row in rows if row["preset"] == preset and row["trajectory"] == trajectory]
                axis.scatter(np.full(len(values), index+offset), values, s=16, color=color, edgecolor="white",
                             linewidth=.5, label=preset if index == 0 else None, zorder=3)
        if key in limits:
            axis.axhline(limits[key], color=INK, linewidth=.8, linestyle="--")
        axis.set_xticks(range(len(trajectories)))
        axis.set_xticklabels([PATHS[name] for name in trajectories], fontsize=7)
        style(axis, label)
    axes[0, 0].legend(frameon=False, fontsize=8, title="Numerical reference", title_fontsize=8)
    figure.suptitle(f"Same paths over {len(SEEDS)} particle samplings: 40 mm grid, 5 ms (nominal) "
                    "against 30 mm, 2.5 ms (refined). Dashed: preserved limit", fontsize=10, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(output/"variability.png", dpi=170)
    plt.close(figure)


def plot_sweep(table, output):
    """Relative change of each metric for each one-factor change; one dot per path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    factors = list(dict.fromkeys(entry["factor"] for entry in table))
    figure, axes = plt.subplots(1, len(METRICS), figsize=(15, .32*len(factors)+1.6), sharey=True)
    for axis, (key, label) in zip(axes, METRICS.items()):
        for index, factor in enumerate(factors):
            values = [100*entry[key+"_relative_change"] for entry in table if entry["factor"] == factor]
            axis.scatter(values, np.full(len(values), index), s=14, color=BLUE, edgecolor="white", linewidth=.4, zorder=3)
        axis.axvline(0, color=INK, linewidth=.8)
        # Linear inside +-50 %, logarithmic beyond, so one outlier does not flatten the rest.
        axis.set_xscale("symlog", linthresh=50., linscale=2.5)
        axis.set_xticks([-50, -25, 0, 25, 50, 1000])
        axis.set_xticklabels(["-50", "-25", "0", "25", "50", "1000"])
        axis.set_xlim(-110, 1500)
        for bound in [-10, 10]:
            axis.axvline(bound, color=MUTED, linewidth=.6, linestyle="--")
        style(axis, label.split(" (")[0], "Change from reference (%)")
    axes[0].set_yticks(range(len(factors)))
    axes[0].set_yticklabels([factor.replace("_", " ") for factor in factors], fontsize=7)
    axes[0].invert_yaxis()
    figure.suptitle("Changes from the refined reference; one dot per path. Fixed-cloud rows change grid, particles per cell, step and iterations together. "
                    "Dashed: 10 % either way. Axis is linear to 50 %, logarithmic beyond",
                    fontsize=10, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(output/"sweep.png", dpi=170)
    plt.close(figure)


def plot_scenes(root, records, output):
    """Cavity mass, wall-slab depth and cumulative passages for the hold and dump scenes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 3, figsize=(13, 5.8), sharex="row")
    for row, scene in enumerate(["long_hold", "dump"]):
        for preset, color in [("nominal", BLUE), ("refined", ORANGE)]:
            for suffix, line, name in [("", "-", "boxes"), ("_watertight", "--", "watertight")]:
                folder = root/"scenes"/f"{scene}_{preset}{suffix}"
                sim = json.loads((folder/"summary.json").read_text())["config"]["simulation"]
                with np.load(folder/"diagnostics.npz") as archive:
                    series, depth = archive["passage_series"][:, 0].astype(float), archive["passage_depth"][:, 0]
                times = np.arange(len(series))*sim["mpm_dt_s"]
                axes[row, 0].plot(times, series[:, 0], color=color, linewidth=1.2, linestyle=line, label=f"{preset}, {name}")
                axes[row, 1].plot(times, 1e3*depth, color=color, linewidth=1.2, linestyle=line)
                axes[row, 2].plot(times, np.cumsum(series[:, 3]+series[:, 4]), color=color, linewidth=1.2, linestyle=line)
        name = scene.replace("_", " ")
        style(axes[row, 0], f"{name}: strict cavity mass (kg)")
        style(axes[row, 1], "Deepest particle centre in a wall slab (mm)")
        style(axes[row, 2], "Cumulative closed-wall passage, both directions (kg)", "Time (s)")
    axes[0, 0].legend(frameon=False, fontsize=7, title="Numerical reference, collider surfaces", title_fontsize=7)
    figure.suptitle("Static load and dump-like orientation on the preserved 3R machine. "
                    "Solid: preserved box colliders. Dashed: watertight surfaces of the same solids",
                    fontsize=10, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(output/"scenes.png", dpi=170)
    plt.close(figure)


def explain_failures(reproduction, table, shifts, repaired, crossings):
    """One diagnosis row per preserved failure, from measured quantities only.

    `repaired` is the gate table of the same paths and samplings with watertight
    collider surfaces (K6 paths only); `crossings` lists every logged wall crossing.
    """
    monitored = {record["case"]: record for record in reproduction if record["monitored"]}
    plain = {record["case"]: record for record in reproduction if not record["monitored"]}
    lookup = {(entry["trajectory"], entry["preset"]): entry for entry in table}
    fixed = {(entry["trajectory"], entry["preset"]): entry for entry in repaired}
    boxes = [row for row in crossings if not row["watertight"]]
    near_floor = sum(row["distance_above_cavity_floor_m"] <= .006 for row in boxes)
    rows = []
    for case in FAILED_CASES:
        nominal, refined = lookup[(case, "nominal")], lookup[(case, "refined")]
        shift = next(entry for entry in shifts if entry["trajectory"] == case)
        limit = monitored[case]["tracking_limit_m"]
        row = {
            "case": case, "preserved_failure_reasons": ",".join(plain[case]["saved_failure_reasons"]),
            "reproduced_same_reasons": plain[case]["same_failure_reasons"],
            "reproduction_relative_difference": plain[case]["maximum_relative_difference"],
            "monitor_relative_difference": monitored[case]["maximum_relative_difference"],
            "tracking_limit_m": limit,
            "tracking_nominal_mean_m": nominal["maximum_tracking_error_m_mean"],
            "tracking_refined_mean_m": refined["maximum_tracking_error_m_mean"],
            "tracking_sampling_std_m": max(nominal["maximum_tracking_error_m_std"], refined["maximum_tracking_error_m_std"]),
            "tracking_margin_nominal": 1-nominal["maximum_tracking_error_m_mean"]/limit,
            "tracking_relative_shift": shift["maximum_tracking_error_m_relative_shift"],
            "peak_force_relative_shift": shift["peak_soil_force_n_relative_shift"]}
        for gate in ["tracking_failures", "wall_penetration_failures", "floor_leaks", "feasible"]:
            for preset, entry in [("nominal", nominal), ("refined", refined)]:
                row[f"{gate}_{preset}"] = f'{entry[gate]}/{entry["samplings"]}'
        causes = []
        if "tracking" in row["preserved_failure_reasons"]:
            causes.append(f'tracking: at the nominal reference the path error is {1e3*row["tracking_nominal_mean_m"]:.1f} mm against a '
                          f'{1e3*limit:.0f} mm limit (margin {100*row["tracking_margin_nominal"]:+.0f} %, mean of six samplings); the finer '
                          f'reference raises it by {100*row["tracking_relative_shift"]:.0f} % with a '
                          f'{100*row["peak_force_relative_shift"]:.0f} % higher peak soil force, and it fails in '
                          f'{row["tracking_failures_refined"]} samplings there')
        if "bucket_wall_penetration" in row["preserved_failure_reasons"]:
            causes.append(f'wall penetration: a gate on the single deepest particle; it trips in {row["wall_penetration_failures_nominal"]} '
                          f'samplings at the nominal reference and {row["wall_penetration_failures_refined"]} at the finer one, '
                          'so it follows the particle sampling and not the refinement. The solver joins the bucket boxes into '
                          f'one collider mesh with faces left inside the solid; {near_floor} of {len(boxes)} logged wall crossings '
                          'sank through the top of the bottom plate, most of them within 15 mm of the back wall or a side wall, where a wall stands on the plate')
        if (case, "nominal") in fixed:
            for gate in ["tracking_failures", "wall_penetration_failures", "floor_leaks"]:
                for preset in NUMERICS:
                    row[f"{gate}_{preset}_watertight"] = f'{fixed[(case, preset)][gate]}/{fixed[(case, preset)]["samplings"]}'
            causes.append('with watertight collider surfaces of the same solids the same samplings give wall penetration '
                          f'{row["wall_penetration_failures_nominal_watertight"]} and {row["wall_penetration_failures_refined_watertight"]}, '
                          f'floor leaks {row["floor_leaks_nominal_watertight"]} and {row["floor_leaks_refined_watertight"]}, tracking '
                          f'{row["tracking_failures_nominal_watertight"]} and {row["tracking_failures_refined_watertight"]} '
                          '(nominal and finer reference)')
        row["explanation"] = "; ".join(causes)
        rows.append(row)
    return rows


def repair_table(root, baseline):
    """Each candidate change against the unrepaired runs of the same paths, samplings and reference."""
    rows = []
    for name, folder, verdict in CANDIDATES:
        if not (root/folder/"rows.csv").exists():
            continue
        changed = stage_rows(root/folder)
        for preset in NUMERICS:
            after = [row for row in changed if row["preset"] == preset]
            keys = {(row["trajectory"], row["seed"]) for row in after}
            before = [row for row in baseline if row["preset"] == preset and (row["trajectory"], row["seed"]) in keys]
            if not after:
                continue
            entry = {"candidate": name, "preset": preset, "pairs": len(after), "verdict": verdict}
            for label, group in [("before", before), ("after", after)]:
                entry.update({
                    f"wall_penetration_failures_{label}": sum("bucket_wall_penetration" in str(row["failure_reasons"]) for row in group),
                    f"tracking_failures_{label}": sum("tracking" in str(row["failure_reasons"]) for row in group),
                    f"floor_leaks_{label}": sum(row["floor_leak"] for row in group),
                    f"passage_above_limit_{label}": sum(row["closed_wall_passage_fraction"]
                        > LIMITS["closed_wall_passage_fraction_of_peak_cavity_mass"] for row in group),
                    f"largest_passage_fraction_{label}": max(row["closed_wall_passage_fraction"] for row in group),
                    f"largest_wall_slab_depth_m_{label}": max(row["maximum_wall_slab_depth_m"] for row in group),
                    f"largest_momentum_residual_fraction_{label}": max(row["momentum_residual_fraction"] for row in group),
                    f"mean_peak_soil_force_n_{label}": float(np.mean([row["peak_soil_force_n"] for row in group])),
                    f"mean_tracking_error_m_{label}": float(np.mean([row["maximum_tracking_error_m"] for row in group])),
                    f"mean_retained_mass_kg_{label}": float(np.mean([row["retained_mass_kg"] for row in group])),
                    f"mean_pump_energy_j_{label}": float(np.mean([row["pump_energy_j"] for row in group]))})
            rows.append(entry)
    return rows


def isolation_table(root):
    """Each preserved failure alone (one world) against the same path among other worlds, same sampling."""
    rows = []
    for case in FAILED_CASES:
        alone = json.loads((root/"reproduce"/case/"monitored"/"summary.json").read_text())["rows"][0]
        group = "k8" if case.startswith("k8") else "k6"
        batch = next(row for row in read_rows(root/"variability"/"rows.csv")
                     if row["case"] == f"{group}_refined_seed42" and row["trajectory"] == case)
        row = {"case": case, "worlds_in_batch": 2 if group == "k8" else 4}
        for key in METRICS:
            if key in alone:
                row[key+"_relative_difference"] = batch[key]/alone[key]-1
        rows.append(row)
    return rows


def depth_table(root):
    """The same paths and sampling over a floor 0.15 m lower, against the preserved bed depth."""
    shallow = {"nominal": ("variability", "k6_nominal_seed42"), "refined": ("variability", "k6_refined_seed42"),
               "refined_27_per_cell": ("sweep", "particles_27_per_cell")}
    rows = []
    for deep in stage_rows(root/"depth"):
        stage, case = shallow[deep["numerics"]]
        base = next(row for row in stage_rows(root/stage) if row["case"] == case and row["trajectory"] == deep["trajectory"])
        row = {"numerics": deep["numerics"], "trajectory": deep["trajectory"], "extra_bed_depth_m": deep["extra_bed_depth_m"],
               "failure_reasons": deep["failure_reasons"], "preserved_depth_failure_reasons": base["failure_reasons"],
               "floor_leak": deep["floor_leak"], "preserved_depth_floor_leak": base["floor_leak"],
               "closed_wall_passage_fraction": deep["closed_wall_passage_fraction"],
               "preserved_depth_closed_wall_passage_fraction": base["closed_wall_passage_fraction"]}
        for key in ["maximum_tracking_error_m", "peak_soil_force_n", "retained_mass_kg", "pump_energy_j"]:
            row.update({key: deep[key], "preserved_depth_"+key: base[key], key+"_relative_change": deep[key]/base[key]-1})
        rows.append(row)
    return rows


def scene_table(root, records):
    """Hold and dump scenes: what stays in the bucket, what crosses a wall and what the dump leaves behind.

    Carried mass is the strict cavity plus the particle centres inside the wall
    slabs. The strict cavity alone falls during a hold while centres settle a few
    millimetres into the wall faces, which is not a loss.
    """
    rows = []
    for record in records:
        suffix = "_watertight" if record["colliders"] == "watertight" else ""
        folder = root/"scenes"/f'{record["scene"]}_{record["preset"]}{suffix}'
        config = json.loads((folder/"summary.json").read_text())["config"]
        sim = config["simulation"]
        with np.load(folder/"diagnostics.npz") as archive:
            series = archive["passage_series"][:, 0].astype(float)
        start = int(np.ceil((sim["settle_s"]+config["trajectory"]["duration_s"])/sim["mpm_dt_s"]-1e-9))
        carried = series[:, 0]+series[:, 1]
        row = {"scene": record["scene"], "preset": record["preset"], "colliders": record["colliders"],
               "valid_physics": record["valid_physics"], "floor_leak": record["floor_leak"],
               "peak_cavity_mass_kg": record["maximum_cavity_mass_kg"],
               "closed_wall_passage_mass_kg": record["closed_wall_outflow_mass_kg"]+record["closed_wall_inflow_mass_kg"],
               "closed_wall_passage_during_hold_kg": float(series[start:, 3].sum()+series[start:, 4].sum()),
               "maximum_wall_slab_depth_m": record["maximum_wall_slab_depth_m"],
               "momentum_residual_fraction": record["momentum_balance"]["residual_fraction_of_moving_body_impulse"],
               "static_force_relative_error": abs(record["static"]["soil_vertical_force_n"]+record["static"]["carried_weight_n"])
                   /record["static"]["carried_weight_n"] if record["scene"] == "long_hold" else None,
               "hold_s": sim["hold_s"], "wall_seconds": record["wall_seconds"],
               # One set of columns for both scenes; a column that does not apply stays empty.
               "carried_mass_at_hold_start_kg": None, "carried_mass_at_hold_end_kg": None,
               "strict_cavity_mass_at_hold_start_kg": None, "strict_cavity_mass_at_hold_end_kg": None,
               "emptied_fraction_of_peak_cavity_mass": None, "carried_mass_at_end_kg": None}
        if record["scene"] == "long_hold":
            row.update(carried_mass_at_hold_start_kg=float(carried[start]), carried_mass_at_hold_end_kg=float(carried[-1]),
                       strict_cavity_mass_at_hold_start_kg=float(series[start, 0]),
                       strict_cavity_mass_at_hold_end_kg=float(series[-1, 0]))
        else:
            row.update(emptied_fraction_of_peak_cavity_mass=record["emptied_fraction_of_peak_cavity_mass"],
                       carried_mass_at_end_kg=float(carried[-1]))
        rows.append(row)
    return rows


def crossing_table(root):
    """Where wall-crossing particles left the cavity and where particles went through the ground."""
    crossings, exits = [], []
    for folder in sorted(root.glob("*/*/diagnostics.npz")):
        stage, case = folder.parts[-3], folder.parts[-2]
        summary = json.loads((folder.parent/"summary.json").read_text())
        sim, arm = summary["config"]["simulation"], summary["config"]["excavator"]
        with np.load(folder) as archive:
            if "passage_leave" not in archive.files:
                continue
            events, leave = archive["passage_event"], archive["passage_leave"]
            worlds = archive["passage_series"].shape[1]
        if sim.get("project_outside", False) or not sim.get("proxy_rewind", True):
            continue
        per_world = len(events)//worlds
        length, width, height = arm["bucket_size_m"]
        for particle in np.flatnonzero(events[:, 0]):
            point = leave[particle]
            crossings.append({"stage": stage, "case": case, "world": int(particle//per_world),
                "time_s": float((events[particle, 0]-1)*sim["mpm_dt_s"]), "exit_face": ["", "back", "bottom", "side"][events[particle, 1]],
                "left_cavity_x_m": float(point[0]), "left_cavity_y_m": float(point[1]), "left_cavity_z_m": float(point[2]),
                "distance_above_cavity_floor_m": float(point[2]+height), "distance_from_back_wall_m": float(-point[0]),
                "distance_from_side_wall_m": float(width/2-abs(point[1])), "wall_thickness_m": arm["wall_thickness_m"],
                "grid_spacing_m": sim["grid_spacing_m"], "watertight": bool(sim.get("watertight_colliders", False))})
        for world, row in enumerate(summary["rows"]):
            for leak in row.get("floor_exits", {}).get("first", []):
                exits.append({"stage": stage, "case": case, "world": world, "grid_spacing_m": sim["grid_spacing_m"],
                              "watertight": bool(sim.get("watertight_colliders", False)),
                              "coupling_dt_s": sim["mpm_dt_s"], "time_s": leak["time_s"],
                              "world_x_m": leak["world_xyz_m"][0], "world_y_m": leak["world_xyz_m"][1],
                              "bucket_x_m": leak["bucket_frame_xyz_m"][0], "bucket_y_m": leak["bucket_frame_xyz_m"][1],
                              "bucket_z_m": leak["bucket_frame_xyz_m"][2],
                              "bucket_lowest_point_height_m": leak["bucket_lowest_point_height_m"],
                              "under_bucket_footprint": leak["under_bucket_footprint"]})
    return crossings, exits


def plot_repairs(repairs, output):
    """Before and after each candidate, per reference: failures removed and what it does to the load."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("wall_penetration_failures", "Wall-penetration failures (count of path and sampling pairs)"),
              ("largest_passage_fraction", "Largest closed-wall passage (fraction of peak cavity mass)"),
              ("largest_momentum_residual_fraction", "Unaccounted soil momentum (fraction of the impulse on the arm)"),
              ("mean_peak_soil_force_n", "Mean peak soil force (N)")]
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    axes = axes.ravel()
    short = {"project_outside": "projection", "wall_40mm": "40 mm walls", "watertight": "watertight"}
    labels = [f'{short[row["candidate"]]}\n{row["preset"]}\n{row["pairs"]} pairs' for row in repairs]
    positions = np.arange(len(repairs))
    for axis, (key, title) in zip(axes, panels):
        axis.bar(positions-.19, [row[key+"_before"] for row in repairs], width=.36, color=BLUE, label="before")
        axis.bar(positions+.19, [row[key+"_after"] for row in repairs], width=.36, color=ORANGE, label="after")
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=7)
        style(axis, title)
    axes[2].axhline(LIMITS["momentum_net_residual_fraction"], color=INK, linewidth=.8, linestyle="--")
    axes[1].axhline(LIMITS["closed_wall_passage_fraction_of_peak_cavity_mass"], color=INK, linewidth=.8, linestyle="--")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Candidate changes on the preserved 3R machine, same paths and samplings. Dashed: declared limit",
                    fontsize=10, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(output/"repairs.png", dpi=170)
    plt.close(figure)


def plot_crossings(crossings, exits, config, output):
    """Where crossing particles left the bucket cavity (bucket side view) and where
    particles went through the ground (plan view of the bed and its walls)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from newton_demo.earth_articulated.scene import bucket_boxes
    arm, soil = config["excavator"], config["soil"]
    length, _, height = arm["bucket_size_m"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    # Bottom plate and back wall are cut by this view; the side walls lie in front of and behind the cavity.
    for box, (center, half) in enumerate(bucket_boxes(config)):
        corner = np.asarray(center)-[length, 0, height]-half
        axes[0].add_patch(Rectangle((corner[0], corner[2]), 2*half[0], 2*half[2], facecolor="#cccccc" if box < 2 else "#f3f3f3",
                                    edgecolor="#999999", linewidth=.6))
    bed, margin, thick = np.asarray(soil["bed_size_m"]), soil["wall_margin_m"], soil["wall_thickness_m"]
    inner = bed[:2]/2+margin
    axes[1].add_patch(Rectangle(-inner-thick, *(2*(inner+thick)), facecolor="#dddddd", edgecolor="#999999", linewidth=.6))
    axes[1].add_patch(Rectangle(-inner, *(2*inner), facecolor="white", edgecolor="#999999", linewidth=.6))
    axes[1].add_patch(Rectangle(-bed[:2]/2, *bed[:2], facecolor="none", edgecolor=MUTED, linewidth=.8, linestyle="--"))
    plain = [row for row in crossings if row["wall_thickness_m"] == arm["wall_thickness_m"] and not row["watertight"]]
    same_bed = [row for row in exits if row["stage"] != "depth" and not row["watertight"]]
    for grid, color in [(.04, BLUE), (.03, ORANGE)]:
        group = [row for row in plain if row["grid_spacing_m"] == grid]
        axes[0].scatter([row["left_cavity_x_m"] for row in group], [row["left_cavity_z_m"] for row in group], s=14,
                        color=color, edgecolor="white", linewidth=.4, label=f"{1e3*grid:.0f} mm grid ({len(group)} particles)", zorder=3)
        group = [row for row in same_bed if row["grid_spacing_m"] == grid]
        axes[1].scatter([row["world_x_m"] for row in group], [row["world_y_m"] for row in group], s=22, color=color,
                        edgecolor="white", linewidth=.4, label=f"{1e3*grid:.0f} mm grid ({len(group)} particles)", zorder=3)
    for axis in axes:
        axis.set_aspect("equal")
        axis.legend(frameon=False, fontsize=8, loc="center")
    axes[1].set_xlim(-inner[0]-.1, inner[0]+.1)
    axes[1].set_ylim(-inner[1]-.1, inner[1]+.1)
    style(axes[0], "Last cavity position of particles that crossed a closed wall", "Bucket frame x (m), side view; mouth on the left")
    style(axes[1], "Particles half a cell under the ground, when first seen", "World x (m), plan view; machine on the left")
    axes[0].set_ylabel("Bucket frame z (m)", fontsize=8, color=MUTED)
    axes[1].set_ylabel("World y (m)", fontsize=8, color=MUTED)
    figure.suptitle("Preserved box colliders. Left: bottom plate and back wall in grey, side walls in light grey. "
                    "Right: bed walls in grey, soil block before settling dashed",
                    fontsize=10, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(output/"crossings.png", dpi=170)
    plt.close(figure)


# Candidate changes tested on the preserved machine: (label, stage folder, verdict from the measured table).
CANDIDATES = [
    ("project_outside", "repair_project_outside",
     "rejected: it moves soil with no reaction on the arm, so the impulse accounting no longer closes and the load depends on the grid"),
    ("wall_40mm", "geometry_wall_40mm",
     "not adopted: a physical change of the bucket that leaves the seams between its boxes in place"),
    ("watertight", "repair_watertight",
     "adopted: the same solids with no collider face inside them; see the measured columns for what it changes"),
]


def physical_checks(row):
    """The declared physical checks of one path and sampling; True means passed."""
    return {"static_force": row["static_force_relative_error"] <= LIMITS["static_force_relative_error"],
            "static_moment": row["static_moment_relative_error"] <= LIMITS["static_moment_relative_error"],
            "impulse_accounting": row["momentum_residual_fraction"] <= LIMITS["momentum_net_residual_fraction"],
            "closed_wall_passage": row["closed_wall_passage_fraction"] <= LIMITS["closed_wall_passage_fraction_of_peak_cavity_mass"],
            "no_soil_through_floor_or_walls": not row["floor_leak"] and row["escaped_mass_kg"] == 0}


def conservative_table(rows):
    """Per numerical reference: how many path and sampling pairs pass each physical check,
    the worst value of each, and the metric means with their sampling scatter."""
    table = []
    for preset in NUMERICS:
        group = [row for row in rows if row["preset"] == preset]
        if not group:
            continue
        checks = [physical_checks(row) for row in group]
        entry = {"preset": preset, "pairs": len(group), "all_physical_checks_passed": sum(all(c.values()) for c in checks),
                 **{name+"_passed": sum(c[name] for c in checks) for name in checks[0]},
                 "preserved_gates_passed": sum(row["feasible"] for row in group),
                 "preserved_gate_failures": ";".join(sorted({str(row["failure_reasons"]) for row in group if not row["feasible"]}))}
        for key in ["static_force_relative_error", "static_moment_relative_error", "momentum_residual_fraction",
                    "closed_wall_passage_fraction", "maximum_wall_slab_depth_m", "maximum_tracking_error_m"]:
            entry["largest_"+key] = max(row[key] for row in group)
        for key in ["peak_soil_force_n", "pump_energy_j", "retained_mass_kg", "maximum_tracking_error_m"]:
            by_path = {}
            for row in group:
                by_path.setdefault(row["trajectory"], []).append(row[key])
            entry[key+"_mean"] = float(np.mean([np.mean(v) for v in by_path.values()]))
            # Sampling scatter: standard deviation over samplings, averaged over paths, relative to the mean.
            entry[key+"_relative_sampling_std"] = float(np.mean([np.std(v, ddof=1)/np.mean(v) for v in by_path.values()]))
            entry[key+"_largest_shift_from_nominal"] = None   # filled for the finer reference below
        table.append(entry)
    if len(table) == 2:
        for key in ["peak_soil_force_n", "pump_energy_j", "retained_mass_kg", "maximum_tracking_error_m"]:
            shifts = []
            for path in dict.fromkeys(row["trajectory"] for row in rows):
                means = [np.mean([row[key] for row in rows if row["preset"] == preset and row["trajectory"] == path])
                         for preset in NUMERICS]
                shifts.append(means[1]/means[0]-1)
            table[1][key+"_largest_shift_from_nominal"] = float(shifts[np.abs(shifts).argmax()])
    return table


def validate_contact(output):
    root = Path(output)
    report = root/"report"
    report.mkdir(parents=True, exist_ok=True)
    for stage in ["variability", "repair_project_outside", "sweep", "leak", "geometry_wall_40mm", "depth", "qualify",
                  "repair_watertight"]:
        assert (root/stage/"rows.csv").exists(), f"Run `diagnose --stage` for {stage} first"
    reproduction = json.loads((root/"reproduce"/"reproduction.json").read_text())["records"]
    scenes = json.loads((root/"scenes"/"scenes.json").read_text())["records"]
    settled = json.loads((root/"depth"/"settled_surface.json").read_text())["records"]
    rows = stage_rows(root/"variability")
    table = gate_table(rows)
    shifts = preset_shift(table)
    for record in reproduction:
        record["tracking_limit_m"] = rows[0]["tracking_limit_m"]
    repairs = repair_table(root, rows)
    sweep_rows = stage_rows(root/"sweep")
    sweep = sweep_table(sweep_rows, table)
    factors = factor_summary(sweep)
    isolation = isolation_table(root)
    crossings, exits = crossing_table(root)
    geometry, leak, dense, repaired = [stage_rows(root/name) for name in
                                       ["geometry_wall_40mm", "leak", "qualify", "repair_watertight"]]
    diagnosis = explain_failures(reproduction, table, shifts, gate_table(repaired), crossings)
    graph = [entry for entry in sweep if entry["factor"] == "no_cuda_graph"]
    # The conservative contact case: preserved machine, bed and K6 paths with watertight collider
    # surfaces, at the two preserved references (six samplings) and at 27 particles per cell (three).
    conservative = [{"particles_per_cell": 8, **entry} for entry in conservative_table(repaired)]
    conservative += [{"particles_per_cell": 27, **entry} for entry in conservative_table(dense)]
    preserved = conservative_table(rows)
    checks = {
        "preserved_failures_reproduced": all(record["same_failure_reasons"] and record["maximum_relative_difference"]
            <= LIMITS["reproduction_relative_difference"] for record in reproduction if not record["monitored"]),
        "logging_does_not_change_physics": all(record["maximum_relative_difference"] <= LIMITS["monitor_relative_difference"]
            for record in reproduction if record["monitored"]),
        "static_load_balances": max(row["static_force_relative_error"] for row in rows) <= LIMITS["static_force_relative_error"]
            and max(row["static_moment_relative_error"] for row in rows) <= LIMITS["static_moment_relative_error"],
        "impulse_accounting_closes": max(row["momentum_residual_fraction"] for row in rows) <= LIMITS["momentum_net_residual_fraction"],
        "graph_capture_changes_nothing": all(abs(entry[key+"_relative_change"]) <= 1e-6 for entry in graph for key in METRICS),
        "watertight_hold_keeps_the_load_and_dump_empties_the_bucket": all(
            row["closed_wall_passage_mass_kg"] == 0 and not row["floor_leak"]
            and (abs(row["carried_mass_at_hold_end_kg"]/row["carried_mass_at_hold_start_kg"]-1)
                 <= LIMITS["hold_carried_mass_relative_change"]
                 if row["scene"] == "long_hold" else row["carried_mass_at_end_kg"] == 0)
            for row in scene_table(root, scenes) if row["colliders"] == "watertight"),
        "conservative_case_passes_at_both_references": len(conservative) == 4 and all(
            row["all_physical_checks_passed"] == row["pairs"] for row in conservative),
        "repair_leaves_the_load_unchanged": all(abs(row[f"mean_{key}_after"]/row[f"mean_{key}_before"]-1)
                                                <= LIMITS["repair_mean_load_relative_change"]
            for row in repairs if row["candidate"] == "watertight" for key in ["peak_soil_force_n", "pump_energy_j"]),
    }
    plot_failures(root, report)
    plot_variability(rows, {"maximum_tracking_error_m": rows[0]["tracking_limit_m"],
                            "maximum_final_bucket_wall_penetration_m": rows[0]["wall_penetration_limit_m"]}, report)
    plot_sweep(sweep, report)
    plot_scenes(root, scenes, report)
    plot_repairs(repairs, report)
    plot_crossings(crossings, exits, json.loads((root/"variability"/rows[0]["case"]/"summary.json").read_text())["config"], report)
    strip = lambda items: [{key: value for key, value in row.items() if key != "floor_exits"} for row in items]
    tables = {"diagnosis": diagnosis, "variability": table, "preset_shift": shifts, "repairs": repairs, "sweep": sweep,
              "sweep_factors": factors, "isolation": isolation, "crossings": crossings, "floor_exits": exits,
              "geometry_wall_40mm": gate_table(geometry), "depth": depth_table(root), "leak": strip(leak),
              "depth_settled_surface": [{key: value for key, value in row.items() if key not in ("track_x_m", "surface_drop_m")}
                                        for row in settled],
              "qualify": strip(dense), "repair_watertight": gate_table(repaired),
              "conservative_case": conservative, "preserved_scene_physical_checks": preserved,
              "scenes": scene_table(root, scenes)}
    for name, data in tables.items():
        if data:
            write_csv(report/f"{name}.csv", data)
    figures = ["failure_timelines.png", "variability.png", "sweep.png", "scenes.png", "repairs.png", "crossings.png"]
    inputs = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted([*root.glob("*/rows.csv"), root/"reproduce"/"reproduction.json", root/"scenes"/"scenes.json",
                                  root/"depth"/"settled_surface.json"])}
    source = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob("*.py"))}
    result = {"check": "contact", "passed": bool(all(checks.values())), "checks": {key: bool(value) for key, value in checks.items()},
              "declared_limits": LIMITS, "conservative_case_definition": {"stages": ["repair_watertight", "qualify"],
                  "definition": "Preserved 3R machine, bed and K6 paths; links, bucket and bed walls keep their shape and the collider "
                  "surfaces are watertight unions of the preserved boxes (the chassis box and the ground outside the bed are left out; no soil reached them). Two preserved numerical references with 8 "
                  "particles per cell over six samplings, and the same two with 27 particles per cell over three."},
              "scope": "Preserved 3R machine and soil; preserved code not edited. A subclass adds read-only logging. Where a case sets "
                       "watertight_colliders (stages watertight and qualify, half of scenes) it replaces the soil's collider set; "
                       "where a case sets project_outside (stage repair, one sweep case) it projects particles. "
                       "Hydraulic energy is a quasi-static estimate. No convergence claim: two references and one-factor changes.",
              "reproduction": reproduction, "scene_records": scenes, **tables,
              "command": " ".join(sys.argv), "inputs_sha256": inputs,
              "artifacts_sha256": {name: hashlib.sha256((report/name).read_bytes()).hexdigest() for name in figures},
              "provenance": {**provenance(), "earth_hole_source_sha256": source}}
    from newton_demo.earth_articulated.metrics import finite_json
    write_json(report/"contact_validation.json", finite_json(result))
    return result
