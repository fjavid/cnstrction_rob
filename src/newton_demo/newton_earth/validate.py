"""Re-evaluate selected trajectories with one common, refined Newton setup."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from newton_demo.common import ROOT, write_json
from .dataset import METRICS
from .rollout import EarthRollout, earth_provenance, load_settings
from .surrogate import objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--optimization", type=Path, default=ROOT/"results/newton_earth/optimization")
    parser.add_argument("--output", type=Path, default=ROOT/"results/newton_earth/refined")
    args = parser.parse_args()
    config = load_settings(args.config)
    nominal_voxel = config["voxel_size"]
    config.update(voxel_size=1/60, dt=.005, max_iterations=100)
    config["cells_per_world"] = int(np.ceil(config["cells_per_world"]*(nominal_voxel/config["voxel_size"])**3))
    selected = {"baseline": config["baseline_parameters"]}
    for method in ["cem", "fd", "surrogate"]:
        result = json.loads((args.optimization/method/"result.json").read_text())
        selected[method] = result["single_world_validation"]["parameters"]
    begin = time.perf_counter()
    simulation = EarthRollout(config, 1, args.device)
    rows = []
    for method, theta in selected.items():
        result = simulation.run([theta], save=args.output/method)
        metric = result["metrics"][0]
        values = np.array([metric[key] for key in METRICS])
        rows.append({"method": method, "parameters": theta, "values": values.tolist(),
                     "valid": metric["valid"],
                     "objective": float(objective(values, config)) if metric["valid"] else None,
                     "physics_calls": 1, "wall_seconds": result["wall_seconds"]})
        print(json.dumps(rows[-1]), flush=True)
    write_json(args.output/"summary.json", {
        "config": config, "records": rows, "physics_calls": len(rows),
        "end_to_end_seconds": time.perf_counter()-begin, "setup_seconds": simulation.setup_seconds,
        "scope": "Additional numerical sensitivity checks outside the matched nominal search budget; not physical ground truth.",
        "provenance": earth_provenance(),
    })
    assert all(row["valid"] for row in rows), "A refined validation failed; inspect saved diagnostics"


if __name__ == "__main__":
    main()
