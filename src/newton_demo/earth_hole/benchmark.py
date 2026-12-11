"""Throughput of the coupled hole episode against the number of worlds (Batch 12, `benchmark`).

Each measurement is a fresh process: build the episode for `worlds` worlds, settle the bed, then time
the approach and cut of the frozen numerics stroke in every world (the part of a cycle where the soil
is in contact). The timed span is the stepping loop of `Episode.run_cycle` with the device synchronized
before and after; setup, settling and the host copy of the results are reported separately and not in
the rate. Rates are world-simulated seconds per wall second. The GPU pool high-water mark is Warp's.
No FLOPS are inferred from utilization.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from newton_demo.common import ROOT, write_json

CONFIG = ROOT/"configs/earth_hole/numerics.json"


def measure(worlds, graph, output):
    """Run in a child process: one timed approach and cut in `worlds` worlds."""
    import warp as wp
    from . import motion
    from .config import load_config
    from .episode import Episode
    config = load_config(CONFIG, {"simulation": {"world_count": worlds, "cuda_graph": graph},
                                  "visualization": {"record_particles": False}})
    started = time.perf_counter()
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    setup = time.perf_counter()-started
    started = time.perf_counter()
    episode.settle(config["simulation"]["settle_s"])
    settle = time.perf_counter()-started
    reference = motion.build(config["cycles"]["scoop"][:2], config)
    started = time.perf_counter()
    record = episode.run_cycle([reference]*worlds)
    total = time.perf_counter()-started
    simulated = float(reference["times"][-1])
    row = {"worlds": worlds, "cuda_graph": graph, "setup_seconds": setup, "settle_seconds": settle,
           "stepping_seconds": record["wall_seconds"], "run_cycle_seconds_with_host_copy": total, "simulated_seconds": simulated,
           "world_seconds_per_wall_second": worlds*simulated/record["wall_seconds"],
           "particles_per_world": int(episode.particles_per_world),
           "gpu_mempool_high_bytes": int(wp.get_mempool_used_mem_high(episode.device))}
    write_json(Path(output), row)


def benchmark(output, counts=(1, 4, 8, 16, 32), repeats=3, graph=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in range(repeats):
        for worlds in counts:
            path = output/f"w{worlds:03d}_{'graph' if graph else 'nograph'}_r{repeat}.json"
            if not path.exists():
                code = f"from newton_demo.earth_hole.benchmark import measure; measure({worlds}, {graph}, {str(path)!r})"
                with open(path.with_suffix(".log"), "w") as log:
                    log.write(f"{sys.executable} -c \"{code}\"\n")
                    log.flush()
                    status = subprocess.call([sys.executable, "-c", code], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                print(f"{path.name}: exit {status}", flush=True)
                if status:
                    continue
            rows.append(json.loads(path.read_text()))
    return report(output, rows)


def report(output, rows):
    counts = sorted({row["worlds"] for row in rows})
    table = []
    for worlds in counts:
        mine = [row for row in rows if row["worlds"] == worlds]
        rate = np.array([row["world_seconds_per_wall_second"] for row in mine])
        table.append({"worlds": worlds, "repeats": len(mine), "rate_median": float(np.median(rate)), "rate_min": float(rate.min()),
                      "rate_max": float(rate.max()), "stepping_seconds_median": float(np.median([r["stepping_seconds"] for r in mine])),
                      "setup_seconds_median": float(np.median([r["setup_seconds"] for r in mine])),
                      "gpu_mempool_high_gb": float(max(r["gpu_mempool_high_bytes"] for r in mine))/1e9})
    result = {"rows": rows, "table": table, "timing_scope": __doc__}
    write_json(Path(output)/"benchmark.json", result)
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
    axes[0].set_title("Simulated world-seconds per wall second (median, range of 3)", fontsize=9, loc="left", color=ink)
    axes[1].plot(worlds, [row["gpu_mempool_high_gb"] for row in table], color=blue, marker="o", linewidth=2)
    axes[1].set_title("GPU pool high-water mark (GB)", fontsize=9, loc="left", color=ink)
    for axis in axes:
        axis.set_ylim(0, None)
        axis.set_xscale("log", base=2)
        axis.set_xticks(worlds)
        axis.set_xticklabels([str(w) for w in worlds])
        axis.set_xlabel("Worlds", fontsize=8.5, color=muted)
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.text(.01, .01, "Workload: approach and cut of one scoop (5.5 s simulated) after a settled bed, 243,000 particles per world, "
                "CUDA graphs on; stepping only, setup and host copies excluded.", fontsize=7.5, color=muted)
    figure.tight_layout(rect=(0, .06, 1, 1))
    figure.savefig(path, dpi=170)
    plt.close(figure)
