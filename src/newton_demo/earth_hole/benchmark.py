"""Throughput of the coupled hole episode against the number of worlds (Batch 12, `benchmark`).

Each measurement is a fresh process: build the episode for `worlds` worlds, settle the bed, then time
the approach and cut of the frozen numerics stroke in every world (the part of a cycle where the soil
is in contact). The timed span is the stepping loop of `Episode.run_cycle` with the device synchronized
before and after; setup, settling and the host copy of the results are reported separately and not in
the rate. Rates are world-simulated seconds per wall second. The GPU pool high-water mark is Warp's.
No FLOPS are inferred from utilization.

With benchmark.dig_step=true in --config, time approach, cut, curl, 1 s hold,
removal and 1 s hold. Report stepping separately from total dig_step wall time
(including host copies, removal and metrics). Setup and initial settling are excluded.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from newton_demo.common import ROOT, write_json

CONFIG = ROOT/"configs/earth_hole/numerics.json"


def measure(worlds, graph, output, config_path=None, overrides=None):
    """Run in a child process: one timed approach and cut in `worlds` worlds."""
    import warp as wp
    from . import motion
    from .config import load_config
    from .episode import Episode
    config = load_config(config_path or CONFIG, overrides)
    config["simulation"].update(world_count=worlds, cuda_graph=graph)
    config["visualization"]["record_particles"] = False
    full = config.get("benchmark", {}).get("dig_step", False)
    started = time.perf_counter()
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    setup = time.perf_counter()-started
    started = time.perf_counter()
    episode.settle(config["simulation"]["settle_s"])
    settle = time.perf_counter()-started
    if full:
        from . import dig
        from .removal import END_RADIUS_M, RUN_M, LIP_DEPTH_M, dig_step, settled_surfaces
        surfaces = settled_surfaces(episode)
        references = [motion.build(dig.cycle_without_dump(config,
                      {"yaw_rad": 0., "end_radius_m": END_RADIUS_M, "run_m": RUN_M, "bottom_z_m": surface-LIP_DEPTH_M},
                      surface), config) for surface in surfaces]
        removed = np.zeros((worlds, episode.particles_per_world), dtype=bool)
    else:
        reference = motion.build(config["cycles"]["scoop"][:2], config)
    started = time.perf_counter()
    if full:
        record, metrics, checks, removed_kg = dig_step(episode, references, removed)
        episode.mpm.check_sparse_grid_rebuild_status()
        stepping, simulated = record["stepping_seconds"], metrics[0]["duration_s"]
    else:
        record = episode.run_cycle([reference]*worlds)
        stepping, simulated = record["wall_seconds"], float(reference["times"][-1])
    total = time.perf_counter()-started
    row = {"worlds": worlds, "cuda_graph": graph, "setup_seconds": setup, "settle_seconds": settle,
           "stepping_seconds": stepping, "run_cycle_seconds_with_host_copy": total, "simulated_seconds": simulated,
           "world_seconds_per_wall_second": worlds*simulated/stepping,
           "particles_per_world": int(episode.particles_per_world),
           "gpu_mempool_high_bytes": int(wp.get_mempool_used_mem_high(episode.device)) if episode.device.is_cuda else None,
           "device": str(episode.device), "captured_graph_used": episode.graph is not None,
           "config": config, "timed_span": "dig_step" if full else "approach_cut"}
    if full:
        row.update(seconds_per_cycle_per_world=total/worlds, stepping_seconds_per_cycle_per_world=stepping/worlds,
                   removed_kg=removed_kg.tolist(), feasible=[m["feasible"] for m in metrics],
                   valid_physics=[c["valid_physics"] for c in checks], metrics=metrics, checks=checks)
    write_json(Path(output), row)


def benchmark(output, counts=(1, 4, 8, 16, 32), repeats=3, graph=True, config_path=None, overrides=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for repeat in range(repeats):
        for worlds in counts:
            path = output/f"w{worlds:03d}_{'graph' if graph else 'nograph'}_r{repeat}.json"
            if not path.exists():
                code = (f"from newton_demo.earth_hole.benchmark import measure; measure({worlds}, {graph}, {str(path)!r}, "
                        f"{str(Path(config_path).resolve()) if config_path else None!r}, {overrides!r})")
                with open(path.with_suffix(".log"), "w") as log:
                    log.write(f"{sys.executable} -c \"{code}\"\n")
                    log.flush()
                    status = subprocess.call([sys.executable, *(["-O"] if sys.flags.optimize else []), "-c", code],
                                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                print(f"{path.name}: exit {status}", flush=True)
                if status:
                    failures.append({"worlds": worlds, "repeat": repeat, "exit_code": status})
                    report(output, rows, failures, complete=False)
                    continue
            rows.append(json.loads(path.read_text()))
            report(output, rows, failures, complete=False)
    result = report(output, rows, failures, complete=len(rows) == len(counts)*repeats)
    if failures:
        raise RuntimeError(f"{len(failures)} benchmark cases failed; see {output/'benchmark.json'} and case logs")
    return result


def report(output, rows, failures=(), complete=True):
    counts = sorted({row["worlds"] for row in rows})
    table = []
    for worlds in counts:
        mine = [row for row in rows if row["worlds"] == worlds]
        rate = np.array([row["world_seconds_per_wall_second"] for row in mine])
        memory = [r["gpu_mempool_high_bytes"] for r in mine if r["gpu_mempool_high_bytes"] is not None]
        table.append({"worlds": worlds, "repeats": len(mine), "rate_median": float(np.median(rate)), "rate_min": float(rate.min()),
                      "rate_max": float(rate.max()), "stepping_seconds_median": float(np.median([r["stepping_seconds"] for r in mine])),
                      "setup_seconds_median": float(np.median([r["setup_seconds"] for r in mine])),
                      "gpu_mempool_high_gb": float(max(memory))/1e9 if memory else None})
        if mine[0].get("timed_span") == "dig_step":
            table[-1]["seconds_per_cycle_per_world_median"] = float(np.median([r["seconds_per_cycle_per_world"] for r in mine]))
    chosen = None
    if complete and rows and all(r.get("timed_span") == "dig_step" and r.get("captured_graph_used")
                                     and all(r["feasible"]) and all(r["valid_physics"]) for r in rows):
        best = min(r["seconds_per_cycle_per_world_median"] for r in table)
        chosen = min(r["worlds"] for r in table if r["seconds_per_cycle_per_world_median"] <= 1.05*best)
    result = {"rows": rows, "table": table, "timing_scope": __doc__, "complete": complete, "failures": list(failures),
              "chosen_world_count": chosen,
              "selection_rule": "Smallest count within 5% of the best median total dig_step seconds per cycle per world; complete CUDA-graph runs with every world feasible and valid physics only."}
    write_json(Path(output)/"benchmark.json", result)
    if complete and table:
        plot(table, Path(output)/"throughput.png")
    return result


def plot(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, ink, muted = "#257de0", "#191919", "#666666"
    worlds = [row["worlds"] for row in table]
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    axes[0].plot(worlds, [row["rate_median"] for row in table], color=blue, marker="o", linewidth=2)
    axes[0].vlines(worlds, [row["rate_min"] for row in table], [row["rate_max"] for row in table], color=blue, linewidth=1)
    axes[0].set_title("Simulated world-seconds per wall second (median, range)", fontsize=9, loc="left", color=ink)
    axes[1].plot(worlds, [row["gpu_mempool_high_gb"] if row["gpu_mempool_high_gb"] is not None else np.nan for row in table], color=blue, marker="o", linewidth=2)
    axes[1].set_title("GPU pool high-water mark (GB)", fontsize=9, loc="left", color=ink)
    if all(row["gpu_mempool_high_gb"] is None for row in table):
        axes[1].text(.5, .5, "No GPU memory reading (CPU)", transform=axes[1].transAxes, ha="center", color=muted, fontsize=9)
    for axis in axes:
        axis.set_ylim(0, None)
        axis.set_xscale("log", base=2)
        axis.set_xlim(min(worlds)/1.2, max(worlds)*1.2)  # also defined when every CPU memory value is missing
        axis.set_xticks(worlds)
        axis.set_xticklabels([str(w) for w in worlds])
        axis.set_xlabel("Worlds", fontsize=8.5, color=muted)
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.text(.01, .01, "Stepping only; setup and host copies excluded. See benchmark.json for workload, particles, device and total cycle wall time.",
                fontsize=7.5, color=muted)
    figure.tight_layout(rect=(0, .06, 1, 1))
    figure.savefig(path, dpi=170)
    plt.close(figure)
