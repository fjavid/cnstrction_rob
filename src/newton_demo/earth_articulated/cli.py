"""Commands for articulated NewtonEarth; existing simulation commands stay intact."""

import argparse
import json
from pathlib import Path

from newton_demo.common import ROOT
from .config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["simulate", "replay", "plot", "benchmark", "validate", "collect", "train", "optimize"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"results/earth_articulated_corrected/baseline")
    parser.add_argument("--air", action="store_true")
    parser.add_argument("--world-count", type=int)
    parser.add_argument("--num-spline-points", type=int)
    parser.add_argument("--grid-size", type=float)
    parser.add_argument("--energy-weight", type=float)
    parser.add_argument("--viewer", choices=["null", "gl", "file", "usd"])
    parser.add_argument("--graph", choices=["on", "off"])
    parser.add_argument("--trajectory", choices=["spline", "five_parameter"])
    parser.add_argument("--hydraulics", choices=["quasistatic_limited", "postprocess"])
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--side", action="store_true")
    parser.add_argument("--egl-device", type=int)
    parser.add_argument("--world-counts", default="1,2,4,8,16,32,64")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--benchmark-mode", choices=["all", "scaling", "sensitivity", "report"], default="all")
    parser.add_argument("--check", choices=["physics", "worlds"], default="physics")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--method", choices=["surrogate", "cem", "finite_difference"], default="surrogate")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--force-limit", type=float)
    parser.add_argument("--parameters", type=Path, help="JSON parameter vector or world-by-parameter matrix for simulate")
    parser.add_argument("--search-config", type=Path, help="Optimization-only JSON overrides for a trained checkpoint")
    args = parser.parse_args()
    if args.command == "optimize":
        from .optimize import optimize
        assert args.checkpoint is not None, "optimize requires --checkpoint"
        optimize(args.checkpoint, args.output, args.method, args.seed, args.budget, args.energy_weight, args.force_limit,
                 args.search_config or args.config)
        return
    if args.command == "train":
        from .surrogate import train
        assert args.dataset is not None, "train requires --dataset DIRECTORY"
        train(args.dataset, args.output, args.seed, args.epochs)
        return
    if args.command == "plot":
        from .plots import plot_run
        assert args.run is not None, "plot requires --run"
        plot_run(args.run)
        return
    if args.command == "replay":
        from .viewer import replay
        assert args.run is not None, "replay requires --run"
        replay(args.run, args.viewer or "gl", record=args.record, side=args.side, egl_device=args.egl_device)
        return
    overrides = {"simulation": {}, "trajectory": {}, "objective": {}, "visualization": {}, "hydraulics": {}}
    for key, value in [("world_count", args.world_count), ("grid_spacing_m", args.grid_size)]:
        if value is not None: overrides["simulation"][key] = value
    if args.graph: overrides["simulation"]["cuda_graph"] = args.graph == "on"
    if args.num_spline_points: overrides["trajectory"]["num_control_points"] = args.num_spline_points
    if args.trajectory: overrides["trajectory"]["type"] = args.trajectory
    if args.energy_weight is not None: overrides["objective"]["energy_weight"] = args.energy_weight
    if args.viewer: overrides["visualization"]["viewer"] = args.viewer
    if args.hydraulics: overrides["hydraulics"]["mode"] = args.hydraulics
    config = load_config(args.config, overrides)
    if args.command == "collect":
        from .dataset import collect
        collect(config, args.samples, args.world_count or config["simulation"]["world_count"], args.seed, args.output, args.pilot)
        return
    if args.command == "benchmark":
        from .benchmark import benchmark
        benchmark(config, args.output, [int(x) for x in args.world_counts.split(',')], args.repeats, args.benchmark_mode)
        return
    if args.command == "validate":
        from .validation import physics, worlds
        (physics if args.check == "physics" else worlds)(args.output, config)
        return
    from .environment import Environment
    simulation = Environment(config, air=args.air)
    parameters = None
    if args.parameters is not None:
        import numpy as np
        parameters = np.asarray(json.loads(args.parameters.read_text()), dtype=float)
        if parameters.ndim == 1:
            parameters = np.tile(parameters, (config["simulation"]["world_count"], 1))
    viewer = None
    if config["visualization"]["viewer"] != "null":
        from .viewer import NativeViewer
        viewer = NativeViewer(simulation.model, config, args.output/"live", config["visualization"]["viewer"], args.record,
                              parameters[0] if parameters is not None else None)
    result = simulation.run(parameters, save=args.output, viewer=viewer)
    if viewer is not None:
        viewer.close()
    print(json.dumps({"wall_seconds": result["wall_seconds"], "metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
