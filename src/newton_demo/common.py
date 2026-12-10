"""CLI configuration, provenance, and result files shared by the experiments."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import newton
import newton.config
import newton.viewer
import warp as wp

ROOT = Path(__file__).resolve().parents[2]


def parser_for(task):
    parser = argparse.ArgumentParser(description=f"Newton {task} experiment")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--viewer", action="store_true", help="Open the Newton OpenGL viewer")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--world-count", type=int)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / f"{task}.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--graph", choices=["on", "off"], default="off")
    parser.add_argument("--profile", action="store_true", help="Mark the timed CUDA range for Nsight Systems")
    steps = parser.add_mutually_exclusive_group()
    steps.add_argument("--substeps", type=int)
    steps.add_argument("--dt", type=float, help="Physics step in seconds, dividing the control interval")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    return parser


def load_config(args):
    config = json.loads(args.config.read_text())
    for key, value in vars(args).items():
        if key in config and value is not None:
            config[key] = value
    for override in args.set:
        key, value = override.split("=", 1)
        if key not in config:
            raise ValueError(f"Unknown configuration key {key!r}")
        config[key] = json.loads(value)
    frame_dt = 1.0 / config["control_hz"]
    if args.dt is not None:
        if not math.isfinite(args.dt) or args.dt <= 0:
            raise ValueError("--dt must be finite and positive")
        count = frame_dt / args.dt
        if not math.isclose(count, round(count), abs_tol=1e-6):
            raise ValueError("--dt must divide the control interval exactly")
        config["substeps"] = round(count)
    for key in ("world_count", "substeps", "control_hz"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["duration"] <= 0 or not math.isfinite(config["duration"]):
        raise ValueError("duration must be finite and positive")
    frame_count = config["duration"] * config["control_hz"]
    if not math.isclose(frame_count, round(frame_count), abs_tol=1e-6):
        raise ValueError("duration must contain a whole number of control intervals")
    minimum_warmup = 1
    if args.graph == "on":
        minimum_warmup += 1 + config["substeps"] % 2
    if config["warmup_frames"] < minimum_warmup:
        raise ValueError(f"warmup_frames must be at least {minimum_warmup} to warm compilation and graph replay")
    config["physics_dt"] = frame_dt / config["substeps"]
    config["device"] = args.device
    config["graph"] = args.graph
    config["viewer"] = args.viewer
    config["profile"] = args.profile
    return config


def initialize(device_name):
    cache = Path(sys.prefix) / "cache"
    wp.config.kernel_cache_dir = str(cache / "warp")
    newton.config.cache_dir_assets = str(cache / "newton")
    wp.init()
    if device_name != "cpu" and device_name != "cuda:0":
        raise ValueError("Supported device arguments are cpu and cuda:0")
    if device_name == "cuda:0" and not wp.is_cuda_available():
        return None
    return wp.get_device(device_name)


def output_directory(args, task):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "results" / f"{task}_{args.device.replace(':', '_')}_{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    return output


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def provenance():
    versions = {
        name: importlib.metadata.version(name)
        for name in ("newton", "warp-lang", "mujoco", "mujoco-warp", "numpy", "matplotlib")
    }
    gpu = None
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        gpu = result.stdout.strip()
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(__file__).parent.glob("*.py"))
    }
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "gpu": gpu,
        "versions": versions,
        "source_sha256": hashes,
        "command": [sys.executable, *sys.orig_argv[1:]],
        "working_directory": str(Path.cwd()),
    }


def preflight(args, task, config, output):
    device = initialize(args.device)
    reason = None
    if device is None:
        reason = f"Requested device {args.device} is unavailable"
    elif args.graph == "on" and device.is_cpu:
        reason = "CUDA graph benchmarking requires --device cuda:0"
    if reason:
        write_json(output / "metrics.json", {
            "task": task, "status": "skipped", "reason": reason,
            "config": config, "provenance": provenance(),
        })
        print(reason)
        return None
    return device


def make_viewer(enabled, frames):
    if enabled:
        return newton.viewer.ViewerGL()
    return newton.viewer.ViewerNull(num_frames=frames)


def synchronize(device):
    if device.is_cuda:
        wp.synchronize_device(device)


def timing_metrics(elapsed, frames, config):
    duration = frames / config["control_hz"]
    world_steps = frames * config["substeps"] * config["world_count"]
    return {
        "wall_seconds": elapsed,
        "measured_duration_s": duration,
        "world_steps_per_second": world_steps / elapsed,
        "simulated_seconds_per_wall_second": duration / elapsed,
        "aggregate_simulated_seconds_per_wall_second": duration * config["world_count"] / elapsed,
        "control_frame_latency_ms": 1000.0 * elapsed / frames,
        "warmup_frames": config["warmup_frames"],
        "timing_includes": "physics, control, device trajectory recording; viewer when enabled",
    }
