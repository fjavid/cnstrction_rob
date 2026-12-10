"""Run isolated, sequential experiments and preserve every run's status."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from . import common


def experiment_cases(task, device, suite, world_counts):
    graph_modes = ["off", "on"] if device.startswith("cuda") else ["off"]
    cases = []
    if task == "ur10":
        if suite in ("all", "scaling"):
            counts = world_counts or ([1, 16, 64, 256, 1024] if device.startswith("cuda") else [1, 4])
            for worlds in counts:
                for graph in graph_modes:
                    cases.append((f"scaling_w{worlds}_graph_{graph}", {
                        "world_count": worlds, "graph": graph, "substeps": 10,
                    }))
        if suite in ("all", "sensitivity"):
            for substeps in (20, 10, 5):
                cases.append((f"timestep_substeps{substeps}", {
                    "world_count": 1, "graph": graph_modes[-1], "substeps": substeps,
                }))
    else:
        if suite == "scaling":
            raise ValueError("The cable experiment uses --suite sensitivity or all")
        variants = [
            ("baseline", {}),
            ("dt_half", {"substeps": 20}), ("dt_double", {"substeps": 5}),
            ("friction_low", {"friction": 0.2}), ("friction_high", {"friction": 2.0}),
            ("stretch_low", {"stretch_stiffness": 50.0}), ("stretch_high", {"stretch_stiffness": 200.0}),
            ("bend_low", {"bend_stiffness": 0.0002}), ("bend_high", {"bend_stiffness": 0.0008}),
            ("iterations_low", {"vbd_iterations": 10}), ("iterations_high", {"vbd_iterations": 40}),
        ]
        for name, changes in variants:
            cases.append((name, {"graph": graph_modes[-1], **changes}))
        # Selected cases repeat with controlled initial cable offsets as well.
        for name, changes in variants[:1] + variants[3:5]:
            cases.append((f"perturbed_{name}", {
                "graph": graph_modes[-1], "initial_offset_m": 0.002, **changes,
            }))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["ur10", "cable"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--world-counts", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--suite", choices=["all", "scaling", "sensitivity"], default="all")
    parser.add_argument("--case", action="append", help="Run only the named case (repeatable)")
    parser.add_argument("--timeout", type=float, default=3600, help="Wall seconds allowed for each process")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    output = common.output_directory(args, f"benchmark_{args.task}")
    cases = experiment_cases(args.task, args.device, args.suite, args.world_counts)
    if args.case:
        cases = [case for case in cases if case[0] in args.case]
        if len(cases) != len(set(args.case)):
            parser.error("Unknown or incompatible --case name")
    records = []
    for name, changes in cases:
        for repeat in range(args.repeats):
            run_name = f"{name}_repeat{repeat}"
            directory = output / run_name
            directory.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, "-u", "-m", f"newton_demo.{args.task}",
                "--device", args.device, "--output", str(directory),
                "--seed", str(repeat),
            ]
            if args.duration is not None:
                command += ["--duration", str(args.duration)]
            for key, value in changes.items():
                if key == "graph":
                    command += ["--graph", value]
                else:
                    command += ["--set", f"{key}={json.dumps(value)}"]
            metrics_path = directory / "metrics.json"
            common.write_json(metrics_path, {"task": args.task, "status": "running", "command": command})
            print(f"Running {run_name}", flush=True)
            start = time.perf_counter()
            timed_out = False
            with (directory / "run.log").open("w") as log:
                try:
                    process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                    returncode = process.returncode
                except subprocess.TimeoutExpired:
                    returncode = -1
                    timed_out = True
            record = json.loads(metrics_path.read_text())
            if record["status"] == "running" or (returncode != 0 and record["status"] != "skipped"):
                record.update({
                    "status": "failed", "returncode": returncode,
                    "reason": "Process timed out" if timed_out else "Process failed; see run.log",
                    "config": {"device": args.device, **changes},
                })
            record.update({
                "case": name, "repeat": repeat, "directory": str(directory.resolve()),
                "process_wall_seconds": time.perf_counter() - start,
            })
            common.write_json(metrics_path, record)
            records.append(record)
            common.write_json(output / "summary.json", {"task": args.task, "records": records})
            print(f"{run_name}: {record['status']}", flush=True)
    common.write_csv(output / "summary.csv", (
        {
            "case": record["case"], "repeat": record["repeat"], "status": record["status"],
            "world_count": record.get("config", {}).get("world_count"),
            "graph": record.get("config", {}).get("graph"),
            "physics_dt": record.get("config", {}).get("physics_dt"),
            "wall_seconds": record.get("wall_seconds"),
            "world_steps_per_second": record.get("world_steps_per_second"),
            "tracking_rmse_rad": record.get("tracking_rmse_rad"),
            "success": record.get("success"),
            "final_cable_position_error_m": record.get("final_cable_position_error_m"),
            "maximum_relative_segment_stretch": record.get("maximum_relative_segment_stretch"),
            "directory": record["directory"],
        }
        for record in records
    ))
    print(f"Results saved in {output}")
    return 1 if any(record["status"] == "failed" for record in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
