"""Generate figures and short cable animations from recorded results."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


def save(figure, directory, name):
    figure.tight_layout()
    figure.savefig(directory / f"{name}.png", dpi=170)
    plt.close(figure)


def scaling_plot(records, directory):
    groups = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record["task"] == "ur10" and record.get("case", "").startswith("scaling_"):
            config = record["config"]
            label = f"{config['device']} · graph {config['graph']}"
            groups[label][config["world_count"]].append(record["world_steps_per_second"])
    if not groups:
        return
    figure, axes = plt.subplots(figsize=(7, 4.5))
    for label, worlds in sorted(groups.items()):
        counts = sorted(worlds)
        medians = np.array([np.median(worlds[count]) for count in counts])
        minimum = np.array([min(worlds[count]) for count in counts])
        maximum = np.array([max(worlds[count]) for count in counts])
        axes.errorbar(counts, medians, yerr=[medians - minimum, maximum - medians],
                      marker="o", capsize=3, label=label)
    axes.set(xscale="log", yscale="log", xlabel="Replicated worlds",
             ylabel="World physics steps / wall second", title="UR10 throughput · median and observed range")
    axes.grid(alpha=0.25)
    axes.legend()
    save(figure, directory, "ur10_scaling")


def accuracy_plot(records, directory):
    groups = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record["task"] == "ur10" and record.get("case", "").startswith("timestep_"):
            config = record["config"]
            groups[config["device"]][config["physics_dt"]].append(record["tracking_rmse_rad"])
    if not groups:
        return
    figure, axes = plt.subplots(figsize=(6, 4))
    for label, steps in sorted(groups.items()):
        dt = sorted(steps)
        axes.errorbar(np.array(dt) * 1000, [np.mean(steps[x]) for x in dt],
                      yerr=[np.std(steps[x]) for x in dt], marker="o", capsize=3, label=label)
    axes.set(xlabel="Physics step (ms)", ylabel="Joint tracking RMSE (rad)",
             title="UR10 accuracy · mean ± SD over reference phases")
    axes.grid(alpha=0.25)
    axes.legend()
    save(figure, directory, "ur10_accuracy")


def pendulum_plot(records, directory):
    candidates = [record for record in records if record["task"] == "validation"]
    if not candidates:
        return
    record = max(candidates, key=lambda item: item["config"]["duration"])
    data = record["results"]
    figure, axes = plt.subplots(figsize=(6, 4))
    axes.loglog([row["dt_s"] for row in data], [row["rmse_rad"] for row in data], "o-")
    axes.set(xlabel="Physics step (s)", ylabel="Angle RMSE (rad)",
             title="Newton Featherstone pendulum vs small-angle solution")
    axes.grid(alpha=0.25)
    save(figure, directory, "pendulum_convergence")


def cable_sensitivity_plot(records, directory, perturbed=False):
    groups = defaultdict(list)
    for record in records:
        if (record["task"] == "cable" and "case" in record
                and record["case"].startswith("perturbed_") == perturbed):
            groups[record["case"]].append(record)
    if not groups:
        return
    names = list(groups)
    figure, axes = plt.subplots(1, 2, figsize=(12, max(4, len(names) * 0.38)), sharey=True)
    for axis, metric, scale, xlabel in [
        (axes[0], "final_cable_position_error_m", 100, "Final midpoint error (cm)"),
        (axes[1], "maximum_relative_segment_stretch", 100, "Maximum joint gap / segment length (%)"),
    ]:
        values = [[row[metric] * scale for row in groups[name]] for name in names]
        axis.barh(names, [np.mean(value) for value in values],
                  xerr=[np.std(value) for value in values], capsize=3, color="#497e9b")
        axis.set_xlabel(xlabel)
        axis.grid(axis="x", alpha=0.25)
    axes[0].axvline(1.0, color="#bb542e", linestyle="--", label="Placement tolerance")
    axes[0].legend()
    axes[0].invert_yaxis()
    axes[0].set_title("Mean and standard deviation across repeats")
    axes[1].set_title("Seeded initial cable offsets" if perturbed else "Repeated identical initial conditions")
    save(figure, directory, "cable_perturbations" if perturbed else "cable_sensitivity")


def cable_trajectory(record, directory, name, animate):
    data = np.load(Path(record["_directory"]) / "trajectory.npz")
    cable = data["cable_centers"][:, 0]
    tool = data["tool_positions"][:, 0]
    times = data["time"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for frame in np.linspace(0, len(times) - 1, 6, dtype=int):
        axes[0].plot(cable[frame, :, 0], cable[frame, :, 1], label=f"{times[frame]:.1f} s")
    axes[0].plot([0.4], [0.25], "kx", markersize=9, label="Placement target")
    axes[0].set(xlabel="x (m)", ylabel="y (m)", title="Cable centerline snapshots", aspect="equal")
    axes[0].legend(fontsize=7)
    axes[1].plot(times, data["position_error"][:, 0] * 100, label="Midpoint placement error")
    axes[1].plot(times, data["tool_error"][:, 0] * 100, label="End-effector tracking error")
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Simulation time (s)", ylabel="Error (cm)", title=record.get("case", name))
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    save(figure, directory, name)
    if not animate:
        return
    figure = plt.figure(figsize=(6, 5))
    axis = figure.add_subplot(projection="3d")
    axis.set(xlim=(0.15, 0.8), ylim=(-0.25, 0.5), zlim=(0.23, 0.65),
             xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    line, = axis.plot([], [], [], "o-", markersize=3, label="Cable centers")
    gripper, = axis.plot([], [], [], "o", color="#be5c37", markersize=8, label="Gripper TCP")
    axis.scatter([0.4], [0.25], [0.256], marker="x", color="black", label="Placement target")
    axis.legend(loc="upper left", fontsize=8)
    title = axis.set_title("")

    def update(frame):
        line.set_data_3d(cable[frame, :, 0], cable[frame, :, 1], cable[frame, :, 2])
        gripper.set_data_3d([tool[frame, 0]], [tool[frame, 1]], [tool[frame, 2]])
        title.set_text(f"{name.replace('_', ' ')} · t = {times[frame]:.2f} s")
        return line, gripper, title

    stride = max(1, round(record["config"]["control_hz"] / 15))
    animation = FuncAnimation(figure, update, frames=range(0, len(times), stride))
    animation.save(directory / f"{name}.gif", writer=PillowWriter(fps=15), dpi=90)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-animation", action="store_true")
    args = parser.parse_args()
    output = args.output or args.input / "plots"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(args.input.rglob("metrics.json")):
        record = json.loads(path.read_text())
        if record["status"] == "ok" and (record["task"] == "validation" or "tracking_reference" in record):
            record["_directory"] = str(path.parent)
            records.append(record)
    scaling_plot(records, output)
    accuracy_plot(records, output)
    pendulum_plot(records, output)
    cable_sensitivity_plot(records, output)
    cable_sensitivity_plot(records, output, perturbed=True)
    for success, name in [(True, "cable_success"), (False, "cable_failure")]:
        candidates = [record for record in records if record["task"] == "cable"
                      and record.get("success") == success and record["config"]["duration"] >= 7.5]
        if candidates:
            preferred_case = "friction_low" if success else "baseline"
            matched_case = [record for record in candidates if record.get("case") == preferred_case]
            if matched_case:
                candidates = matched_case
            candidate = min(candidates, key=lambda item: (item.get("repeat", 0), item["final_cable_position_error_m"]))
            cable_trajectory(candidate, output, name, not args.no_animation)
            (output / f"{name}_source.txt").write_text(candidate["_directory"] + "\n")
    print(f"Figures saved in {output}")


if __name__ == "__main__":
    main()
