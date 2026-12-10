"""Figures and a headless excavation animation from recorded Newton particles."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from newton_demo.common import ROOT
from .scene import bucket_boxes


def box_faces(center, half, pose):
    signs = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                      [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]])
    local = np.array(center)+signs*np.array(half)
    a = 2*np.arctan2(pose[4], pose[6])
    c, s = np.cos(a), np.sin(a)
    rotation = np.array([[c,0,s], [0,1,0], [-s,0,c]])
    points = local@rotation.T+pose[:3]
    return [points[f] for f in [[0,1,2,3], [4,5,6,7], [0,1,5,4], [2,3,7,6], [0,3,7,4], [1,2,6,5]]]


def plot_rollout(run, animate=True):
    run = Path(run)
    meta = json.loads((run/"metrics.json").read_text())
    data = np.load(run/"trajectory.npz")
    config = meta["config"]
    t = data["times"][:-1]
    wrench = data["wrench"][:, 0]
    power = -np.sum(wrench*data["velocities"][:-1, 0], axis=1)
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(t, wrench[:, :3], label=["Fx", "Fy", "Fz"])
    axes[0].set_ylabel("Soil reaction (N)")
    axes[0].legend(ncol=3)
    axes[1].plot(t, wrench[:, 3:])
    axes[1].set_ylabel("Torque at tip (N m)")
    axes[2].plot(t, np.maximum(power, 0))
    axes[2].set_ylabel("Positive input power (W)")
    axes[2].set_xlabel("Time including initial settling (s)")
    fig.tight_layout()
    fig.savefig(run/"force_work.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(data["height_maps"][0].T, origin="lower", extent=(-0.4,0.4,-0.24,0.24), vmin=0)
    fig.colorbar(im, ax=ax, label="Particle-center terrain height (m)")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Final terrain particles below z = 0.30 m")
    fig.tight_layout()
    fig.savefig(run/"terrain.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111, projection="3d")
    sample = np.arange(0, data["snapshots"].shape[1], max(1, data["snapshots"].shape[1]//6000))
    def draw(frame):
        ax.clear()
        q = data["snapshots"][frame, sample]
        time = data["snapshot_times"][frame]
        pose = data["poses"][round(time/config["dt"]), 0]
        ax.scatter(q[:,0], q[:,1], q[:,2], s=2, c="#b88746", alpha=0.65, depthshade=False)
        for center, half in bucket_boxes(config):
            ax.add_collection3d(Poly3DCollection(box_faces(center, half, pose),
                facecolors="#48799b", edgecolors="#193c52", linewidths=0.4, alpha=0.25))
        ax.set(xlim=(-.4,.4), ylim=(-.24,.24), zlim=(0,.68), xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
        ax.set_box_aspect((.8,.48,.68))
        ax.view_init(elev=22, azim=-65)
        ax.set_title(f"Newton implicit MPM · prescribed bucket · t={time:.1f} s")
        fig.tight_layout()
    draw(len(data["snapshots"])-1)
    fig.savefig(run/"snapshot.png", dpi=140)
    if animate:
        animation = FuncAnimation(fig, draw, frames=len(data["snapshots"]), interval=100)
        animation.save(run/"excavation.gif", writer=PillowWriter(fps=10))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"results/newton_earth/baseline")
    parser.add_argument("--no-animation", action="store_true")
    parser.add_argument("--benchmark", type=Path, help="Plot a benchmark summary instead of an animation")
    parser.add_argument("--optimization", type=Path, help="Compare completed optimization results")
    args = parser.parse_args()
    if args.optimization:
        plot_optimization(args.optimization)
    elif args.benchmark:
        plot_benchmark(args.benchmark)
    else:
        plot_rollout(args.input, not args.no_animation)


def plot_benchmark(directory):
    directory = Path(directory)
    data = json.loads((directory/"summary.json").read_text())
    items = [item for item in data["scaling"] if item["status"] == "ok"]
    if items:
        n = np.array([item["world_count"] for item in items])
        times = np.array([[r["wall_seconds"] for r in item["records"]] for item in items])
        median = np.median(times,axis=1)
        wps = np.array([np.median([r["world_steps_per_second"] for r in item["records"]]) for item in items])
        fig,axes=plt.subplots(1,3,figsize=(13,3.8))
        axes[0].plot(n,wps,"o-")
        axes[0].set_ylabel("Aggregate world physics steps/s")
        axes[1].plot(n,n*median[0]/median,"o-")
        axes[1].set_ylabel("Speedup: N × T(1) / T(N)")
        memory=[item["memory"]["device_peak_sampled_mib"]/1024 for item in items]
        axes[2].plot(n,memory,"o-")
        axes[2].set_ylabel("Sampled whole-device peak (GiB)")
        for ax in axes:
            ax.set_xscale("log",base=2)
            ax.set_xticks(n,labels=n)
            ax.set_xlabel("Independent soil/bucket worlds")
            ax.grid(alpha=.25)
        fig.suptitle("A100 · CUDA graphs · median of three complete rollouts")
        fig.tight_layout()
        fig.savefig(directory/"scaling.png",dpi=160)
        plt.close(fig)
    items = []
    for original in data["sensitivity"]:
        item = dict(original)
        partial = directory/item["name"]/"records.json"
        if "records" not in item and partial.exists():
            item["records"] = json.loads(partial.read_text())
        if item.get("records"):
            items.append(item)
    if items:
        fig,axes=plt.subplots(1,3,figsize=(13,4.5))
        for ax,key,title in zip(axes,["retained_mass_kg","positive_work_j","peak_force_n"],
                                ["Retained mass (kg)","Positive work (J)","Peak force (N)"]):
            values=[np.median([r["metrics"][0][key] for r in item["records"]]) for item in items]
            colors=["#397bad" if item["status"] == "ok" else "#ce5b50" for item in items]
            bars=ax.bar(np.arange(len(items)),values,color=colors)
            for bar,item in zip(bars,items):
                if item["status"] != "ok":
                    bar.set_hatch("//")
            labels=[item["name"]+("\nINVALID" if item["status"] != "ok" else "") for item in items]
            ax.set_xticks(np.arange(len(items)),labels=labels,rotation=45,ha="right")
            ax.set_ylabel(title)
            ax.grid(axis="y",alpha=.2)
        fig.suptitle("Numerical sensitivity · red/hatching = rejected run, raw values only")
        fig.tight_layout()
        fig.savefig(directory/"sensitivity.png",dpi=160)
        plt.close(fig)


def plot_optimization(directory):
    from .dataset import METRICS
    from .surrogate import objective

    directory = Path(directory)
    methods = ["cem", "fd", "surrogate"]
    results = {name: json.loads((directory/name/"result.json").read_text()) for name in methods}
    baseline = json.loads((directory.parent/"baseline/metrics.json").read_text())["metrics"][0]
    config = results["cem"]["config"]
    base_values = [baseline[key] for key in METRICS]
    base_score = float(objective(np.array(base_values), config))
    rows = [{"method": "baseline", **dict(zip(METRICS, base_values)), "objective": base_score,
             "physics_calls": 1, "end_to_end_seconds": None}]
    for name, result in results.items():
        final = result["single_world_validation"]
        rows.append({"method": name, **dict(zip(METRICS, final["values"])),
                     "objective": final["objective"], "physics_calls": result["physics_calls"],
                     "end_to_end_seconds": result["end_to_end_seconds"]})
    with (directory/"comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    colors = ["#999999", "#377eb8", "#e6a02d", "#48a06a"]
    for ax, key, title in zip(axes, [*METRICS, "objective"],
                              ["Cavity mass (kg)", "Positive work (J)", "Peak reaction (N)", "Objective J"]):
        ax.bar([row["method"] for row in rows], [row[key] for row in rows], color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Common single-world Newton validation · 145 calls per optimizer · one seed")
    fig.tight_layout()
    fig.savefig(directory/"comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, color in zip(methods, colors[1:]):
        ledger = json.loads((directory/name/"search.json").read_text())
        search = [row for row in ledger if row["phase"] != "single_world_validation" and row["valid"]]
        best = np.maximum.accumulate([row["objective"] for row in search])
        final = results[name]["single_world_validation"]
        for ax, key in zip(axes, ["cumulative_physics_calls", "cumulative_seconds"]):
            ax.step([row[key] for row in search], best, where="post", label=name, color=color)
            ax.scatter([final[key]], [final["objective"]], marker="X", s=85, color=color, zorder=5)
    for ax, label in zip(axes, ["Cumulative Newton rollouts", "Cumulative end-to-end time (s)"]):
        ax.axhline(base_score, color="gray", ls=":", label="baseline")
        ax.set(xlabel=label, ylabel="Objective J")
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Lines: best observed batch/search objective · X: common final Newton check")
    fig.tight_layout()
    fig.savefig(directory/"search_curves.png", dpi=160)
    plt.close(fig)

    refined_path = directory.parent/"refined/summary.json"
    if refined_path.exists():
        refined = json.loads(refined_path.read_text())
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
        for ax, key, title in zip(axes, range(4), ["Cavity mass (kg)", "Positive work (J)", "Peak reaction (N)", "Objective J"]):
            nominal = [row[METRICS[key]] if key < 3 else row["objective"] for row in rows]
            reference = [row["values"][key] if key < 3 else row["objective"] for row in refined["records"]]
            x = np.arange(len(rows))
            ax.bar(x-.18, nominal, width=.36, label="25 mm, 10 ms, 50 iterations")
            ax.bar(x+.18, reference, width=.36, label="16.7 mm, 5 ms, 100 iterations")
            ax.set_xticks(x, labels=[row["method"] for row in rows], rotation=25)
            ax.set_title(title)
        axes[0].legend(fontsize=7)
        fig.suptitle("Numerical sensitivity of selected trajectories · no physical ground truth")
        fig.tight_layout()
        fig.savefig(directory/"refined_comparison.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
