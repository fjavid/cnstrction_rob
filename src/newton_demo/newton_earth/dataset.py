"""Seeded trajectory sampling, batched Newton data, and explicit validity flags."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from newton_demo.common import ROOT, write_csv, write_json
from .rollout import EarthRollout, earth_provenance, load_settings

METRICS = ["retained_mass_kg", "positive_work_j", "peak_force_n"]


def latin_hypercube(count, bounds, seed):
    rng = np.random.default_rng(seed)
    unit = np.column_stack([(rng.permutation(count)+rng.random(count))/count for _ in bounds])
    bounds = np.asarray(bounds)
    return bounds[:,0]+unit*(bounds[:,1]-bounds[:,0])


def generate(config, samples, worlds, seed, output, device="cuda:0", pilot=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    source = earth_provenance()
    prior_count, prior_cost, prior_calls = 0, 0.0, 0
    prior_batches = []
    if pilot is not None:
        prior = np.load(Path(pilot)/"dataset.npz")
        prior_meta = json.loads((Path(pilot)/"metadata.json").read_text())
        assert prior_meta["config"] == config and prior_meta["complete"]
        prior_count = len(prior["theta"])
        assert samples > prior_count
        prior_cost = prior_meta["end_to_end_seconds"]
        prior_calls = prior_meta["physics_calls"]
        prior_batches = prior_meta["batches"]
    new_theta = latin_hypercube(samples-prior_count, config["parameter_bounds"], seed)
    theta = np.concatenate([prior["theta"], new_theta]) if prior_count else new_theta
    values = np.full((samples, 3), np.nan)
    valid = np.zeros(samples, dtype=bool)
    if prior_count:
        values[:prior_count], valid[:prior_count] = prior["values"], prior["valid"]
    simulation = EarthRollout(config, worlds, device)
    batches = list(prior_batches)
    calls = prior_calls
    for start in range(prior_count, samples, worlds):
        count = min(worlds, samples-start)
        parameters = theta[start:start+count]
        if count < worlds:
            parameters = np.concatenate([parameters, np.tile(config["baseline_parameters"], (worlds-count,1))])
        batch_start = time.perf_counter()
        # Sparse-capacity failures are expected experimental outcomes. Record
        # the complete failed batch, excluding it from regression.
        try:
            result = simulation.run(parameters, save=output/f"batch_{start:04d}")
            for w, row in enumerate(result["metrics"][:count]):
                values[start+w] = [row[key] for key in METRICS]
                valid[start+w] = row["valid"]
            safe_metrics = [{k: (None if isinstance(v,float) and not np.isfinite(v) else v)
                             for k,v in row.items()} for row in result["metrics"][:count]]
            status = {"status": "ok", "wall_seconds": result["wall_seconds"],
                      "physical_metrics": safe_metrics}
        except RuntimeError as error:
            status = {"status": "numerical_failure", "reason": str(error)}
        calls += worlds  # Includes actual padded full-world rollouts.
        batches.append({"start": start, "count": count, "computed_worlds": worlds,
                        "end_to_end_seconds": time.perf_counter()-batch_start,
                        "cumulative_seconds": prior_cost+time.perf_counter()-begin,
                        "physics_calls_after": calls, **status})
        end = start+count
        np.savez_compressed(output/"dataset.npz", theta=theta[:end], values=values[:end],
                            valid=valid[:end], trajectory_id=np.arange(end))
        rows = [dict(trajectory_id=i, valid=bool(valid[i]),
                     **dict(zip(config["parameter_names"], theta[i].tolist())),
                     **dict(zip(METRICS, values[i].tolist()))) for i in range(end)]
        write_csv(output/"dataset.csv", rows)
        meta = {"config": config, "sampling_seed": seed, "soil_seed": config["seed"],
                "samples": end, "requested_samples": samples, "complete": end == samples,
                "valid_samples": int(valid[:end].sum()), "failure_rate": float(1-valid[:end].mean()),
                "physics_calls": calls, "end_to_end_seconds": prior_cost+time.perf_counter()-begin,
                "incremental_seconds": time.perf_counter()-begin,
                "reused_pilot": str(pilot) if pilot else None,
                "world_count": worlds, "setup_seconds": simulation.setup_seconds,
                "batches": batches, "provenance": source}
        write_json(output/"metadata.json", meta)
        print(f"{end}/{samples}: valid {valid[:end].sum()}, physics calls {calls}", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--world-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"results/newton_earth/dataset")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    generate(load_settings(args.config, args.smoke), args.samples, args.world_count,
             args.seed, args.output, args.device, args.pilot)


if __name__ == "__main__":
    main()
