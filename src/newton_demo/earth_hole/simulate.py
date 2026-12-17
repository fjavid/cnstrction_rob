"""`simulate`: run configured cycles of the four-joint machine and save actual states."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from newton_demo.common import provenance, write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import motion
from .episode import SCALARS, Episode, cycle_metrics, joint_field
from .machine import JOINTS, transform_points, world_point

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
JOINT_COLORS = [INK, BLUE, ORANGE, AQUA]


def style(axis, title, xlabel=None):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color="#e6e6e6", linewidth=.6)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8)
    axis.set_title(title, fontsize=9, color=INK, loc="left")
    if xlabel:
        axis.set_xlabel(xlabel, fontsize=8, color=MUTED)


def plot_cycle(record, reference, metrics, config, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    history = record["history"][:, 0].astype(float)
    times, dt = record["times"], config["simulation"]["control_dt_s"]
    target = world_point(reference["pose"], config)
    lip = record["lip_path"][:, 0]
    axis_xy = config["excavator"]["swing_axis_xy_m"]
    figure, axes = plt.subplots(2, 3, figsize=(15, 7.4))
    axes[0, 0].plot(target[:, 0], target[:, 1], color=BLUE, linewidth=1.6, label="reference")
    axes[0, 0].plot(lip[:, 0], lip[:, 1], color=ORANGE, linewidth=1., linestyle="--", label="actual")
    axes[0, 0].plot(*axis_xy, marker="+", color=INK, markersize=9, linestyle="none", label="swing axis")
    axes[0, 0].set_aspect("equal")
    axes[0, 0].legend(frameon=False, fontsize=8)
    style(axes[0, 0], "Lip path in plan: world x, y (m)")
    radius = np.linalg.norm(lip[:, :2]-axis_xy, axis=1)
    axes[0, 1].plot(reference["pose"][:, 0], reference["pose"][:, 1], color=BLUE, linewidth=1.6, label="reference")
    axes[0, 1].plot(radius, lip[:, 2], color=ORANGE, linewidth=1., linestyle="--", label="actual")
    axes[0, 1].set_aspect("equal")
    axes[0, 1].legend(frameon=False, fontsize=8)
    style(axes[0, 1], "Lip path in the arm plane: radius, height (m)")
    q = np.vstack([joint_field(history, "q"), record["final_q"][0]])
    from .machine import forward
    error = np.linalg.norm(world_point(forward(q, config), config)-target, axis=1)
    limit = 1e3*config["motion"]["tracking_error_limit_m"]
    axes[0, 2].plot(reference["times"], 1e3*error, color=BLUE, linewidth=1.2)
    if 1e3*error.max() > .3*limit:
        axes[0, 2].axhline(limit, color=INK, linewidth=.8, linestyle="--")
    style(axes[0, 2], f"Lip position error (mm). Limit {limit:.0f} mm", "Time (s). Grey lines: phase deadlines")
    torque = joint_field(history, "delivered_torque")
    for joint, name in enumerate(JOINTS):
        axes[1, 0].plot(times, torque[:, joint], color=JOINT_COLORS[joint], linewidth=1., label=name)
        axes[1, 1].plot(times, joint_field(history, "cap_pressure")[:, joint]/1e6, color=JOINT_COLORS[joint], linewidth=1., label=name)
    if "filtered_stick_torque_nm" in record:
        axes[1, 0].plot(times, record["filtered_stick_torque_nm"][:, 0], color=ORANGE,
                        linestyle=":", linewidth=1.4, label="filtered |stick|")
    axes[1, 0].legend(frameon=False, fontsize=8, ncol=2)
    style(axes[1, 0], "Delivered joint torque (N m)", "Time (s)")
    axes[1, 1].legend(frameon=False, fontsize=8, ncol=2)
    style(axes[1, 1], "Cylinder cap-side, swing-motor inlet pressure (MPa)", "Time (s)")
    axes[1, 2].plot(times, history[:, SCALARS["pump_power"]], color=BLUE, linewidth=1.)
    style(axes[1, 2], "Estimated pump input power (W)", f"Time (s). Total {metrics['estimated_pump_energy_j']:.0f} J, "
          f"of which swing {metrics['estimated_pump_energy_by_actuator_j'][0]:.0f} J")
    for axis in [axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]:
        for step in reference["deadline_steps"]:
            if np.isfinite(step):
                axis.axvline(step*dt, color="#bbbbbb", linewidth=.7, zorder=0)
        if metrics.get("early_curl"):
            axis.axvline(metrics["early_curl_trip_time_s"], color=AQUA, linestyle="--", linewidth=1.)
    if metrics.get("early_curl"):
        exit_pose = np.asarray(metrics["early_curl_exit_pose"])
        exit_point = world_point(exit_pose, config)
        axes[0, 0].plot(exit_point[0], exit_point[1], "o", color=AQUA, label="early curl exit")
        axes[0, 1].plot(exit_pose[0], exit_pose[1], "o", color=AQUA, label="early curl exit")
        for axis in axes[0, :2]:
            axis.legend(frameon=False, fontsize=8)
    figure.suptitle(f"{label}: actual Newton rigid states against the reference. Energy is a quasi-static estimate",
                    fontsize=10, color=INK, x=.01, ha="left")
    # At yaw zero an empty bucket can have a world-y span near 1e-24 m.
    # Equal aspect then collapses the plan axes before tight_layout inverts them.
    for axis in axes.flat:
        for limits, set_limits in ((axis.get_xlim, axis.set_xlim), (axis.get_ylim, axis.set_ylim)):
            low, high = limits()
            if high-low < .001:
                centre = (low+high)/2
                set_limits(centre-.001, centre+.001)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


SNAPSHOT_STEP_M = 1e-4


def save_cycle(output, name, config, reference, record, metrics, label, extra=None):
    """Write the actual states of one cycle and what a replay needs to draw them."""
    if "cycle_references" in record:
        reference = record["cycle_references"][0]
    if record.get("execution") == "flow_elastic_time":
        # Use the executed clock; finite_json exports unreached deadlines as null.
        progress = record["reference_progress"][:, 0]
        deadlines = record["phase_arrival_steps"][0, :len(reference["phase_names"])].astype(float)
        deadlines[deadlines < 0] = np.nan
        reference = {**reference, "pose": record["reference_pose"][:, 0],
                     "times": np.arange(len(progress))*config["simulation"]["control_dt_s"],
                     "phase": (record["reference_phase"][:, 0] if "reference_phase" in record else
                               reference["phase"][np.floor(progress).astype(int)]),
                     "deadline_steps": deadlines}
    output = Path(output)/name
    output.mkdir(parents=True, exist_ok=True)
    length, _, height = config["excavator"]["bucket_size_m"]
    dt, stride = config["simulation"]["control_dt_s"], round(config["simulation"]["coupling_dt_s"]/config["simulation"]["control_dt_s"])
    pump = np.r_[0., np.cumsum(record["history"][:, 0, SCALARS["pump_power"]].astype(float))*dt]
    record["lip_path"] = transform_points(record["body_poses"][:, :, 3], [-length, 0., -height])
    arrays = {key: np.asarray(value) for key, value in record.items() if isinstance(value, (np.ndarray, float))}
    if "particle_snapshots" in arrays:
        # Recording only. Snapshots are saved as whole steps of 0.1 mm from the first one, so the resting
        # bed compresses to almost nothing. Every metric uses the float32 `particles` and `initial_particles`.
        snapshots = arrays.pop("particle_snapshots")
        arrays["particle_snapshot_origin"], arrays["particle_snapshot_step_m"] = snapshots[0], np.asarray(SNAPSHOT_STEP_M)
        arrays["particle_snapshot_steps"] = np.clip(np.round((snapshots-snapshots[0])/SNAPSHOT_STEP_M), -32767, 32767).astype(np.int16)
    arrays.update(phase=reference["phase"], phase_names=np.array(reference["phase_names"]), label=np.array(label),
                  cumulative_pump_energy_j=pump[::stride], reference_times=reference["times"], **(extra or {}))
    np.savez_compressed(output/"trajectory.npz", **arrays)
    write_json(output/"config.json", config)
    plot_cycle(record, reference, metrics, config, output/"cycle.png", label)
    files = {file: hashlib.sha256((output/file).read_bytes()).hexdigest() for file in ["trajectory.npz", "cycle.png"]}
    write_json(output/"metrics.json", finite_json({"cycle": name, "metrics": metrics, "wall_seconds": record["wall_seconds"],
        "free_variables": reference["free_variables"], "phase_names": reference["phase_names"],
        "deadlines_s": (reference["deadline_steps"]*dt).tolist(), "command": " ".join(sys.argv),
        "artifacts_sha256": files, "provenance": provenance(),
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob("*.py"))}}))
    return output


def simulate_air(config, output, names=None):
    """Run the named cycles one after another in one persistent episode, with no soil."""
    names = names or list(config["cycles"])
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    rows = []
    for name in names:
        reference = motion.build(config["cycles"][name], config)
        record = episode.run_cycle([reference]*config["simulation"]["world_count"])
        metrics = cycle_metrics(record, reference, config)
        save_cycle(output, name, config, reference, record, metrics, f"Air cycle '{name}'")
        rows.append({"cycle": name, "wall_seconds": record["wall_seconds"], **metrics})
    summary = finite_json({"cycles": rows, "setup_seconds": episode.setup_seconds, "device": str(episode.device)})
    write_json(Path(output)/"summary.json", summary)
    return summary


def bucket_mask(points, bucket_pose, config):
    """Final particles the bucket still carries: centres in the cavity or its wall slabs."""
    from scipy.spatial.transform import Rotation
    length, width, height = config["excavator"]["bucket_size_m"]
    thick = config["excavator"]["wall_thickness_m"]
    local = Rotation.from_quat(bucket_pose[3:]).inv().apply(points-bucket_pose[:3])
    return ((local[:, 0] >= -length) & (local[:, 0] <= thick) & (np.abs(local[:, 1]) <= width/2+thick)
            & (local[:, 2] >= -height-thick) & (local[:, 2] <= 0))


def soil_checks(record, config, world=0, removed_mass_kg=0.):
    """Whole-cycle physics checks from the monitors of one world; limits are the contact-batch ones.

    `removed_mass_kg` is the soil taken out of the simulation in all worlds before this cycle
    (`Episode.remove_particles`). Gravity no longer acts on it, so the momentum balance leaves it out.
    """
    from .contact import momentum_balance
    from .contact_report import LIMITS
    sim = config["simulation"]
    series = record["passage_series"][:, world].astype(float)
    mass, peak = record["particle_mass"], series[:, 0].max()
    passage = float(series[:, 3].sum()+series[:, 4].sum())
    below_floor = float((record["floor_event"][world] > 0).sum()*mass)
    total = mass*record["particles"].shape[1]*record["particles"].shape[0]-removed_mass_kg
    balance = momentum_balance(record["soil_momentum"], record["collider_impulse"], total, sim["coupling_dt_s"])
    speed = np.linalg.norm(record["particle_velocities"][world], axis=1)
    checks = {"peak_cavity_mass_kg": float(peak), "closed_wall_passage_mass_kg": passage,
              "closed_wall_passage_fraction": passage/peak if peak > 0 else 0.,
              "maximum_wall_slab_depth_m": float(record["passage_depth"][:, world].max()),
              "below_floor_mass_kg": below_floor,
              "momentum_residual_fraction": balance["residual_fraction_of_moving_body_impulse"],
              "final_maximum_particle_speed_m_s": float(speed.max()),
              "final_p99_particle_speed_m_s": float(np.percentile(speed, 99)),
              "final_kinetic_energy_j": float(.5*mass*(speed**2).sum()),
              "finite": bool(np.isfinite(record["particles"]).all() and np.isfinite(record["history"]).all())}
    reasons = []
    if not checks["finite"]:
        reasons.append("nonfinite_state")
    if checks["closed_wall_passage_fraction"] > LIMITS["closed_wall_passage_fraction_of_peak_cavity_mass"]:
        reasons.append("bucket_wall_passage")
    if checks["momentum_residual_fraction"] > LIMITS["momentum_net_residual_fraction"]:
        reasons.append("unaccounted_soil_momentum")
    if below_floor > 0:
        reasons.append("soil_below_floor")
    # Not a physics failure: the terrain is measured too early if the soil is still moving.
    checks["settled"] = checks["final_p99_particle_speed_m_s"] <= config["tolerances"]["settled_p99_speed_m_s"]
    return {**checks, "valid_physics": not reasons, "invalid_reasons": reasons}


def plot_terrain(metrics, fields, config, path, label):
    """Measured surface change with the task regions, and sections through the hole and the spoil zone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from .validation import outline
    grid, target = fields["grid"], config["target"]
    dx, lo = grid["spacing"], grid["lo"]
    x, y = [lo[axis]+(np.arange(grid["shape"][axis])+.5)*dx for axis in range(2)]
    h0, h1 = fields["initial_surface"], fields["final_surface"]
    change = h1-h0
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    colours = LinearSegmentedColormap.from_list("lowered_raised", ["#1757ac", "#efefef", "#dc3c3d"])
    limit = max(float(np.abs(change).max()), 1e-3)
    image = axes[0].pcolormesh(x, y, change.T, cmap=colours, norm=TwoSlopeNorm(0., -limit, limit), shading="nearest")
    outline(axes[0], target["footprint"], 0., "solid", x, y)
    outline(axes[0], target["footprint"], target["top_margin_m"], "dashed", x, y)
    outline(axes[0], target["spoil"], 0., "dotted", x, y)
    axes[0].set_aspect("equal")
    figure.colorbar(image, ax=axes[0], shrink=.8, label="Surface change (m)")
    style(axes[0], "Surface change, plan view (m)", "World x (m)")
    axes[0].set_ylabel("World y (m)", fontsize=8, color=MUTED)
    centre, spoil = target["footprint"]["center_xy_m"], target["spoil"]["center_xy_m"]
    bottom = float(np.mean(h0[fields["weights"]["bottom_footprint"] >= .5]))-target["depth_m"]
    for axis, row, title in [(axes[1], int(np.argmin(np.abs(y-centre[1]))), f"Section through the hole centre, y = {centre[1]:.2f} m")]:
        axis.plot(x, h0[:, row], color=MUTED, linewidth=1., label="before")
        axis.plot(x, h1[:, row], color=BLUE, linewidth=1.6, label="after")
        half = target["footprint"]["size_m"][0]/2
        axis.plot([centre[0]-half, centre[0]+half], [bottom, bottom], color=INK, linewidth=1., linestyle="--", label="target bottom")
        axis.legend(frameon=False, fontsize=8)
        style(axis, title, "World x (m)")
    column = int(np.argmin(np.abs(x-spoil[0])))
    axes[2].plot(y, h0[column], color=MUTED, linewidth=1., label="before")
    axes[2].plot(y, h1[column], color=BLUE, linewidth=1.6, label="after")
    axes[2].legend(frameon=False, fontsize=8)
    style(axes[2], f"Section through the spoil centre, x = {spoil[0]:.2f} m", "World y (m)")
    figure.suptitle(f"{label}: terrain height (m) measured from particles. Spoil zone gained "
                    f"{metrics['spoil_net_gain_kg']:.2f} kg, {metrics['bucket_mass_kg']:.2f} kg stayed in the bucket, "
                    f"{metrics['escaped_mass_kg']:.3f} kg escaped\n"
                    "Plan view outlines: solid = hole bottom, dashed = allowed top edge, dotted = spoil zone",
                    fontsize=10, color=INK, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def simulate_soil(config, output, names=None):
    """Settle the bed once, then run the named cycles one after another without resetting anything."""
    from .metrics import evaluate_hole
    names = names or config.get("run_cycles", list(config["cycles"]))
    sim = config["simulation"]
    import time
    import warp as wp
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    start = time.perf_counter()
    initial = episode.settle(sim["settle_s"])
    settle_seconds = time.perf_counter()-start
    masses = np.full(initial["positions"].shape[1], initial["mass"])
    rows = []
    for name in names:
        reference = motion.build(config["cycles"][name], config)
        others = reference
        if config.get("other_worlds", "same") == "hold":     # isolation pilots: the other worlds keep the start pose
            start = config["cycles"][name][0]["points"][0]
            others = motion.build([{"name": "hold", "duration_s": float(reference["times"][-1]), "points": [start, start]}], config)
        record = episode.run_cycle([reference]+[others]*(sim["world_count"]-1))
        metrics = cycle_metrics(record, reference, config)
        checks = soil_checks(record, config)
        carried = bucket_mask(record["particles"][0], record["body_poses"][-1, 0, 3], config)
        hole, fields = evaluate_hole(initial["positions"][0], record["particles"][0], masses, config, in_bucket=carried)
        label = f"Soil cycle '{name}'"
        folder = save_cycle(output, name, config, reference, record, metrics, label,
                            extra={"statics": np.array(episode.statics, dtype=float), "initial_particles": initial["positions"][0]})
        plot_terrain(hole, fields, config, folder/"terrain.png", label)
        summary = {"cycle": name, "wall_seconds": record["wall_seconds"], "motion": metrics, "soil_checks": checks, "hole": hole,
                   "valid_physics": checks["valid_physics"], "feasible": metrics["feasible"] and checks["valid_physics"],
                   "task_success": bool(metrics["feasible"] and checks["valid_physics"] and checks["settled"]
                                        and hole["geometry_disposal_success"]),
                   "particles_per_world": int(len(masses)), "total_soil_mass_kg": float(masses.sum()),
                   "energy_kind": "quasi-static estimate, not measured consumption"}
        write_json(folder/"soil.json", finite_json(summary))
        rows.append(summary)
    simulated = sum(row["motion"]["duration_s"] for row in rows)
    result = finite_json({"cycles": rows, "setup_seconds": episode.setup_seconds, "settle_wall_seconds": settle_seconds,
        "cycle_wall_seconds": sum(row["wall_seconds"] for row in rows), "simulated_cycle_seconds": simulated,
        "wall_seconds_per_simulated_second": sum(row["wall_seconds"] for row in rows)/simulated,
        "worlds": sim["world_count"], "particles_per_world": int(len(masses)),
        "gpu_mempool_high_bytes": int(wp.get_mempool_used_mem_high(episode.device)), "device": str(episode.device)})
    write_json(Path(output)/"summary.json", result)
    return result


def simulate_heuristic(config, output):
    """Dig the target with the stroke heuristic: measure, choose a stroke, run one cycle, repeat.

    The soil is settled once and never reset. The episode stops at the first cycle that is not
    feasible or not valid, when the measured hole passes, when the heuristic finds nothing left
    to dig or no stroke it can run, or at the cycle budget. A final settling window checks that
    the measured hole holds. The final particles are saved so the final metrics can be recomputed.
    """
    import time
    import warp as wp
    from . import dig, heuristic
    from .metrics import evaluate_hole
    sim, budget = config["simulation"], config["episode"]
    assert sim["world_count"] == 1, "The heuristic runs one world"
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    start = time.perf_counter()
    initial = episode.settle(sim["settle_s"])
    settle_seconds = time.perf_counter()-start
    masses = np.full(initial["positions"].shape[1], initial["mass"])
    current, carried = initial["positions"][0], None
    hole, fields = evaluate_hole(initial["positions"][0], current, masses, config)
    rows, stop = [], "cycle_budget"
    for index in range(budget["maximum_cycles"]):
        candidates = heuristic.next_actions(fields, hole["target"], config)
        if not candidates:
            stop = "nothing_left_to_dig"
            break
        name, rejected, reference = f"cycle_{index+1:02d}", [], None
        for action, top, profile in candidates:
            try:
                reference = motion.build(dig.cycle(config, action, top), config)
            except AssertionError as error:
                rejected.append({"action": action, "reason": str(error)})
                continue
            stroke = np.isin(reference["phase"], [1, 2])
            planned = float(dig.plate_intrusion(reference["pose"][stroke], config, profile).max())
            if planned <= dig.PLATE_INTRUSION_LIMIT_M:
                break
            rejected.append({"action": action, "reason": f"plate {1e3*planned:.0f} mm below its own cut"})
            reference = None
        if reference is None:
            rows.append({"cycle": name, "rejected": rejected})
            stop = "no_feasible_stroke"
            break
        record = episode.run_cycle([reference])
        metrics, checks = cycle_metrics(record, reference, config), soil_checks(record, config)
        current = record["particles"][0]
        carried = bucket_mask(current, record["body_poses"][-1, 0, 3], config)
        hole, fields = evaluate_hole(initial["positions"][0], current, masses, config, in_bucket=carried)
        label = f"Heuristic {name}"
        folder = save_cycle(output, name, config, reference, record, metrics, label,
                            extra={"statics": np.array(episode.statics, dtype=float), "initial_particles": initial["positions"][0]})
        plot_terrain(hole, fields, config, folder/"terrain.png", label)
        row = {"cycle": name, "action": action, "top_z_m": top, "planned_plate_intrusion_m": planned, "rejected_candidates": rejected,
               "wall_seconds": record["wall_seconds"], "motion": metrics,
               "soil_checks": checks, "hole": hole, "valid_physics": checks["valid_physics"],
               "feasible": metrics["feasible"] and checks["valid_physics"]}
        write_json(folder/"soil.json", finite_json(row))
        rows.append(row)
        if not row["feasible"]:
            stop = "cycle_failed"
            break
        if hole["geometry_disposal_success"] and checks["settled"]:
            stop = "hole_passes"
            break
    # The measured hole must hold through a further settling window with the machine parked.
    held = episode.settle(budget["final_settle_s"])
    final, final_fields = evaluate_hole(initial["positions"][0], held["positions"][0], masses, config, in_bucket=carried)
    speed = np.linalg.norm(held["velocities"][0], axis=1)
    done = [row for row in rows if "motion" in row]
    feasible = bool(done) and len(done) == len(rows) and all(row["feasible"] for row in done)
    settled = float(np.percentile(speed, 99)) <= config["tolerances"]["settled_p99_speed_m_s"]
    result = finite_json({"method": "heuristic", "stop_reason": stop, "cycles": rows, "cycles_run": len(done),
        "final_hole": final, "hole_before_final_settle": hole,
        "final_settle": {"seconds": budget["final_settle_s"], "p99_particle_speed_m_s": float(np.percentile(speed, 99)), "settled": settled,
                         "largest_surface_change_m": float(np.abs(final_fields["final_surface"]-fields["final_surface"]).max())},
        "feasible": feasible, "valid_physics": bool(done) and all(row["valid_physics"] for row in done),
        "task_success": bool(feasible and settled and final["geometry_disposal_success"]),
        "estimated_pump_energy_j": sum(row["motion"]["estimated_pump_energy_j"] for row in done),
        "energy_kind": "quasi-static estimate, not measured consumption",
        "simulated_cycle_seconds": sum(row["motion"]["duration_s"] for row in done),
        "cycle_wall_seconds": sum(row["wall_seconds"] for row in done), "setup_seconds": episode.setup_seconds,
        "settle_wall_seconds": settle_seconds, "particles_per_world": int(len(masses)),
        "gpu_mempool_high_bytes": int(wp.get_mempool_used_mem_high(episode.device)), "device": str(episode.device)})
    plot_terrain(final, final_fields, config, Path(output)/"final_terrain.png", f"Heuristic episode, {len(done)} cycles")
    np.savez_compressed(Path(output)/"final_state.npz", initial_particles=initial["positions"][0], particles=held["positions"][0],
                        particle_velocities=held["velocities"][0], particle_mass=initial["mass"],
                        in_bucket=np.zeros(len(masses), dtype=bool) if carried is None else carried)
    write_json(Path(output)/"summary.json", result)
    return result

