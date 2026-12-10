"""CEM, Newton finite differences, and surrogate autograd with matched budgets."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from newton_demo.common import ROOT, write_json
from .dataset import METRICS, latin_hypercube
from .rollout import EarthRollout, earth_provenance, load_settings
from .surrogate import gradient_check, load_model, objective, predict


class Evaluator:
    """A persistent Newton batch plus an explicit ledger of evaluated trajectories."""

    def __init__(self, config, worlds, output, device, start, base_calls=0, base_seconds=0):
        self.config, self.worlds, self.output = config, worlds, Path(output)
        self.start, self.base_seconds = start, base_seconds
        self.calls = base_calls
        self.physics_seconds = 0.0
        self.rows = []
        self.simulation = EarthRollout(config, worlds, device)

    def evaluate(self, parameters, phase):
        parameters = np.asarray(parameters)
        assert len(parameters) % self.worlds == 0
        added = []
        for offset in range(0,len(parameters),self.worlds):
            theta = parameters[offset:offset+self.worlds]
            output = self.output/f"batch_{self.calls:04d}"
            result = self.simulation.run(theta,save=output)
            self.calls += self.worlds
            self.physics_seconds += result["wall_seconds"]
            elapsed = self.base_seconds+time.perf_counter()-self.start
            for row in result["metrics"]:
                values = [row[key] for key in METRICS]
                record = {"parameters": row["parameters"], "values": values,
                          "valid": row["valid"], "objective": float(objective(np.array(values),self.config))
                          if row["valid"] else None, "phase": phase,
                          "cumulative_physics_calls": self.calls, "cumulative_seconds": elapsed}
                added.append(record)
                self.rows.append(record)
            write_json(self.output/"search.json",self.rows)
            print(f"{phase}: {self.calls} physics calls",flush=True)
        return added


def cem(evaluator, budget, seed):
    n = evaluator.worlds
    assert budget % n == 0
    bounds = np.asarray(evaluator.config["parameter_bounds"])
    rng = np.random.default_rng(seed)
    mean, std = np.full(3,.5), np.full(3,.3)
    unit = latin_hypercube(n,[[0,1]]*3,seed)
    for generation in range(budget//n):
        theta = bounds[:,0]+unit*(bounds[:,1]-bounds[:,0])
        rows = evaluator.evaluate(theta,f"cem_generation_{generation}")
        scores = np.array([r["objective"] if r["valid"] else -np.inf for r in rows])
        valid = np.flatnonzero(np.isfinite(scores))
        assert len(valid) >= 2, "CEM has insufficient feasible candidates"
        elite = unit[valid[np.argsort(scores[valid])[-max(2,n//4):]]]
        mean = .3*mean+.7*elite.mean(0)
        std = np.maximum(.04,.5*std+.5*elite.std(0))
        unit = np.clip(rng.normal(mean,std,(n,3)),0,1)


def finite_differences(evaluator, budget):
    # Three worlds, one coordinate per world. Plus/minus probes use the SAME
    # world slot in consecutive batches, avoiding world-layout rounding bias.
    assert evaluator.worlds == 3 and budget % 18 == 0
    config = evaluator.config
    bounds = np.asarray(config["parameter_bounds"])
    trace = []
    for h in [.01,.03,.10]:
        unit = (np.asarray(config["baseline_parameters"])-bounds[:,0])/(bounds[:,1]-bounds[:,0])
        for iteration in range(budget//18):
            plus = np.clip(unit+np.eye(3)*h,0,1)
            minus = np.clip(unit-np.eye(3)*h,0,1)
            a = evaluator.evaluate(bounds[:,0]+plus*(bounds[:,1]-bounds[:,0]),f"fd_h{h}_plus_{iteration}")
            b = evaluator.evaluate(bounds[:,0]+minus*(bounds[:,1]-bounds[:,0]),f"fd_h{h}_minus_{iteration}")
            grad = np.array([(a[j]["objective"]-b[j]["objective"])/(plus[j,j]-minus[j,j])
                             if a[j]["valid"] and b[j]["valid"] else 0 for j in range(3)])
            trace.append({"h_unit":h,"iteration":iteration,"unit_parameters":unit.tolist(),
                          "gradient_wrt_unit_parameters":grad.tolist()})
            step = .18/(1+.2*iteration)
            unit = np.clip(unit+step*grad/max(np.linalg.norm(grad),1e-12),0,1)
    write_json(evaluator.output/"finite_difference_history.json",trace)


def surrogate_candidates(model, checkpoint, config, count, seed):
    torch.set_num_threads(1)
    bounds = np.asarray(config["parameter_bounds"])
    low = torch.tensor(bounds[:,0])
    width = torch.tensor(bounds[:,1]-bounds[:,0])
    unit = torch.tensor(latin_hypercube(16,[[0,1]]*3,seed),requires_grad=True)
    optimizer = torch.optim.Adam([unit],lr=.03)
    pool = []
    begin = time.perf_counter()
    for iteration in range(250):
        optimizer.zero_grad()
        values = predict(model,low+unit*width,checkpoint["normalization"])
        loss = -objective(values,config).mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            unit.clamp_(0,1)
            if iteration % 10 == 0 or iteration == 249:
                theta = low+unit*width
                predictions = predict(model,theta,checkpoint["normalization"])
                scores = objective(predictions,config).numpy()
                for start,(x,y,score) in enumerate(zip(theta.numpy(),predictions.numpy(),scores)):
                    pool.append({"parameters":x.tolist(),"predicted_values":y.tolist(),
                                 "predicted_objective":float(score),"iteration":iteration,"start":start})
    candidates = []
    for item in sorted(pool,key=lambda x:x["predicted_objective"],reverse=True):
        x = (np.array(item["parameters"])-bounds[:,0])/(bounds[:,1]-bounds[:,0])
        if all(np.linalg.norm(x-(np.array(p["parameters"])-bounds[:,0])/(bounds[:,1]-bounds[:,0]))>.02
               for p in candidates):
            candidates.append(item)
        if len(candidates) == count:
            break
    assert len(candidates) == count, "Insufficient distinct candidates for this validation budget"
    return candidates, time.perf_counter()-begin


def dataset_ledger(data, metadata, config):
    rows = []
    for batch in metadata["batches"]:
        for i in range(batch["start"],batch["start"]+batch["count"]):
            values = data["values"][i]
            valid = bool(data["valid"][i])
            rows.append({"parameters":data["theta"][i].tolist(),
                         "values":[float(v) if np.isfinite(v) else None for v in values],
                         "valid":valid,"objective":float(objective(values,config)) if valid else None,
                         "phase":"dataset","cumulative_physics_calls":batch["physics_calls_after"],
                         "cumulative_seconds":batch["cumulative_seconds"]})
    return rows


def optimize(args):
    begin = time.perf_counter()
    config = load_settings(args.config)
    output = args.output or ROOT/"results/newton_earth/optimization"/args.method
    output.mkdir(parents=True,exist_ok=True)
    base_calls, base_seconds, base_physics = 0, 0.0, 0.0
    model = checkpoint = None
    prior_rows = []
    details = {}
    if args.method == "surrogate":
        model, checkpoint = load_model(args.model)
        for key in config:
            if key not in ("objective_weights","objective_scales"):
                assert config[key] == checkpoint["config"][key], f"Surrogate physics mismatch: {key}"
        training = json.loads(args.model.with_name("training.json").read_text())
        dataset_path = Path(checkpoint["dataset"])
        data = np.load(dataset_path/"dataset.npz")
        metadata = json.loads((dataset_path/"metadata.json").read_text())
        base_calls = metadata["physics_calls"]
        base_seconds = metadata["end_to_end_seconds"]+training["training_seconds"]
        base_physics = sum(b.get("wall_seconds",0) for b in metadata["batches"])
        prior_rows = dataset_ledger(data,metadata,config)
        check = gradient_check(model,checkpoint["normalization"],config)
        assert check["passed"]
        details["gradient_check"] = check
        details["dataset_seconds"] = metadata["end_to_end_seconds"]
        details["training_seconds"] = training["training_seconds"]
        count = args.budget-base_calls
        assert count > 0 and count % args.world_count == 0
        candidates, seconds = surrogate_candidates(model,checkpoint,config,count,args.seed)
        details.update(multistarts=16,adam_iterations=250,surrogate_gradient_seconds=seconds)
        write_json(output/"surrogate_candidates.json",candidates)
    worlds = 3 if args.method == "fd" else args.world_count
    evaluator = Evaluator(config,worlds,output,args.device,begin,base_calls,base_seconds)
    evaluator.rows = prior_rows
    if args.method == "cem":
        cem(evaluator,args.budget,args.seed)
    elif args.method == "fd":
        finite_differences(evaluator,args.budget)
    else:
        rows = evaluator.evaluate([x["parameters"] for x in candidates],"surrogate_validation")
        details["candidate_validation"] = [{**p,"observed_values":r["values"],
                                            "observed_objective":r["objective"],"valid":r["valid"]}
                                           for p,r in zip(candidates,rows)]
    assert evaluator.calls == args.budget
    best = max((row for row in evaluator.rows if row["valid"]),key=lambda row:row["objective"])
    # Common nominal evaluation protocol for every method, independent of its
    # batching layout. Count this extra full Newton rollout and its setup time.
    validation = EarthRollout(config,1,args.device)
    verified = validation.run([best["parameters"]],save=output/"best")
    row = verified["metrics"][0]
    assert row["valid"], "Selected trajectory failed common Newton validation"
    values = [row[key] for key in METRICS]
    elapsed = base_seconds+time.perf_counter()-begin
    final = {"parameters":best["parameters"],"values":values,"valid":True,
             "objective":float(objective(np.asarray(values),config)),"phase":"single_world_validation",
             "cumulative_physics_calls":evaluator.calls+1,"cumulative_seconds":elapsed}
    evaluator.rows.append(final)
    write_json(output/"search.json",evaluator.rows)
    best_config = dict(config,baseline_parameters=best["parameters"])
    write_json(output/"best_config.json",best_config)
    if model is not None:
        with torch.no_grad():
            prediction = predict(model,torch.tensor([best["parameters"]],dtype=torch.float64),
                                 checkpoint["normalization"]).numpy()[0]
        details["selected_prediction"] = prediction.tolist()
        details["selected_predicted_objective"] = float(objective(prediction,config))
    result = {"method":args.method,"config":config,"seed":args.seed,
              "physics_calls":evaluator.calls+1,"end_to_end_seconds":elapsed,
              "reused_model_optimization_and_validation_seconds":time.perf_counter()-begin if model is not None else None,
              "physics_wall_seconds":base_physics+evaluator.physics_seconds+verified["wall_seconds"],
              "best_search_observed":best,"single_world_validation":final,
              "details":details,"provenance":earth_provenance(),
              "scope":"fixed nominal simulator; single-world final check; no real-world calibration or MPC"}
    write_json(output/"result.json",result)
    print(json.dumps({k:result[k] for k in ["method","physics_calls","end_to_end_seconds","single_world_validation"]},indent=2))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",choices=["cem","fd","surrogate"],required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--world-count",type=int,default=16,help="CEM/surrogate batch size; FD uses paired three-world batches")
    parser.add_argument("--budget",type=int,default=144,help="Full Newton rollouts before the common one-rollout final check")
    parser.add_argument("--seed",type=int,default=13)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--model",type=Path,default=ROOT/"results/newton_earth/surrogate/model.pt")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    optimize(args)


if __name__ == "__main__":
    main()
