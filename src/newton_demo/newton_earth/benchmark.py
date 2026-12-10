"""Isolated-process GPU scaling and numerical sensitivity experiments."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from newton_demo.common import ROOT, write_csv, write_json
from .rollout import EarthRollout, earth_provenance, load_settings


def case(args):
    config = load_settings(args.config, args.smoke)
    for key in ("voxel_size", "dt", "max_iterations"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    config["cells_per_world"] = max(8192, int(np.ceil(8192*(.025/config["voxel_size"])**3)))
    args.output.mkdir(parents=True, exist_ok=True)
    # Sample total device allocation, including CUDA context, separate from Warp
    # pool high-water accounting. Physics cases are run sequentially.
    with (args.output/"gpu_memory.csv").open("w") as log:
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                    "--loop-ms=200"], stdout=log, stderr=subprocess.DEVNULL)
        try:
            simulation = EarthRollout(config, args.case_worlds, args.device)
            records = []
            for repeat in range(args.repeats):
                for index in range(args.sequential_count):
                    result = simulation.run(save=args.output/"last_rollout" if repeat == args.repeats-1
                                            and index == args.sequential_count-1 else None)
                    result.update(repeat=repeat, sequential_index=index)
                    records.append(result)
                    write_json(args.output/"records.json", records)
                    print(f"worlds={args.case_worlds} repeat={repeat} rollout={index+1} "
                          f"seconds={result['wall_seconds']:.3f}", flush=True)
                    assert all(r["valid"] for r in result["metrics"]), "Invalid rollout; inspect saved record"
        finally:
            sampler.terminate()
            sampler.wait()
    samples = [int(v) for v in (args.output/"gpu_memory.csv").read_text().splitlines() if v.strip().isdigit()]
    write_json(args.output/"memory.json", {"device_peak_sampled_mib": max(samples) if samples else None,
                                         "sampling_interval_ms": 200,
                                         "scope": "whole device, including setup and CUDA context"})


def run_child(args, name, worlds=1, sequential_count=1, overrides=None):
    output = args.output/name
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "newton_demo.newton_earth.benchmark", "--case-worlds", str(worlds),
               "--device", args.device, "--repeats", str(args.repeats), "--output", str(output),
               "--sequential-count", str(sequential_count)]
    if args.config:
        command += ["--config", str(args.config)]
    if args.smoke:
        command += ["--smoke"]
    for key, value in (overrides or {}).items():
        command += ["--"+key.replace("_", "-"), str(value)]
    with (output/"run.log").open("w") as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    write_json(output/"command.json", {"command": command, "returncode": process.returncode})
    if process.returncode:
        return {"name": name, "status": "failed", "returncode": process.returncode, "log": str(output/"run.log")}
    return {"name": name, "status": "ok", "records": json.loads((output/"records.json").read_text()),
            "memory": json.loads((output/"memory.json").read_text())}


def benchmark(args):
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"provenance": earth_provenance(), "scaling": [], "sensitivity": []}
    if args.mode in ("scaling", "all"):
        for worlds in args.world_counts:
            item = run_child(args, f"worlds_{worlds}", worlds)
            item["world_count"] = worlds
            result["scaling"].append(item)
            write_json(args.output/"summary.json", result)
            print(f"{item['name']}: {item['status']}", flush=True)
            if item["status"] != "ok":
                break  # Do not proceed to larger memory/capacity workloads.
        successful = [x["world_count"] for x in result["scaling"] if x["status"] == "ok"]
        if successful:
            # A measured prefix of N serial full rollouts for every requested N.
            # Reuse the same prefix within each repeat instead of rerunning it.
            result["sequential"] = run_child(args, "sequential", 1, max(successful))
            write_json(args.output/"summary.json", result)
    if args.mode in ("sensitivity", "all"):
        for name, settings in [
            ("grid_50mm", {"voxel_size": .05}),
            ("grid_25mm", {"voxel_size": .025}),
            ("grid_16mm", {"voxel_size": 1/60}),
            ("dt_20ms", {"dt": .02}),
            ("dt_5ms", {"dt": .005}),
            ("iterations_100", {"max_iterations": 100}),
        ]:
            item = run_child(args, name, overrides=settings)
            result["sensitivity"].append(item)
            write_json(args.output/"summary.json", result)
            print(f"{name}: {item['status']}", flush=True)
    scaling_rows = []
    single = next((x for x in result["scaling"] if x["world_count"] == 1 and x["status"] == "ok"), None)
    sequential = result.get("sequential", {})
    if single:
        t1 = np.median([r["wall_seconds"] for r in single["records"]])
        for item in result["scaling"]:
            if item["status"] != "ok":
                continue
            n = item["world_count"]
            tn = np.median([r["wall_seconds"] for r in item["records"]])
            serial_times = [sum(r["wall_seconds"] for r in sequential.get("records", [])
                                if r["repeat"] == repeat and r["sequential_index"] < n)
                            for repeat in range(args.repeats)]
            serial = float(np.median(serial_times)) if sequential.get("status") == "ok" else None
            scaling_rows.append({"worlds": n, "wall_seconds_median": float(tn),
                                 "trajectories_per_second": float(n/tn),
                                 "world_steps_per_second": float(np.median([r["world_steps_per_second"] for r in item["records"]])),
                                 "speedup_N_T1_over_TN": float(n*t1/tn),
                                 "measured_sequential_seconds": serial,
                                 "measured_sequential_speedup": serial/tn if serial is not None else None,
                                 "setup_seconds": item["records"][0]["setup_seconds"],
                                 "device_peak_sampled_mib": item["memory"]["device_peak_sampled_mib"],
                                 "warp_pool_peak_mib": max(r["warp_pool_peak_bytes"] for r in item["records"])/2**20})
    write_csv(args.output/"scaling.csv", scaling_rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"results/newton_earth/benchmark")
    parser.add_argument("--world-counts", type=int, nargs="+", default=[1,2,4,8,16,32,64])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mode", choices=["all", "scaling", "sensitivity"], default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--case-worlds", type=int)
    parser.add_argument("--sequential-count", type=int, default=1)
    parser.add_argument("--voxel-size", type=float)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--max-iterations", type=int)
    args = parser.parse_args()
    if args.case_worlds is None:
        benchmark(args)
    else:
        case(args)


if __name__ == "__main__":
    main()
