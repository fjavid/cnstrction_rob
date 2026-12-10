"""Small smooth terminal-metric MLP; differentiation never crosses Newton MPM."""

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from newton_demo.common import ROOT, write_json
from .dataset import METRICS


def make_model():
    return nn.Sequential(nn.Linear(3,64), nn.SiLU(), nn.Linear(64,64), nn.SiLU(), nn.Linear(64,3)).double()


def normalizer(x, y):
    return {"x_mean": x.mean(0).tolist(), "x_std": np.maximum(x.std(0), 1e-12).tolist(),
            "y_mean": y.mean(0).tolist(), "y_std": np.maximum(y.std(0), 1e-8).tolist()}


def predict(model, theta, norm):
    constants = {key: torch.as_tensor(value, dtype=theta.dtype, device=theta.device) for key,value in norm.items()}
    return model((theta-constants["x_mean"])/constants["x_std"])*constants["y_std"]+constants["y_mean"]


def objective(values, config):
    coefficients = np.asarray(config["objective_weights"])*np.array([1,-1,-1])/config["objective_scales"]
    if isinstance(values, torch.Tensor):
        coefficients = torch.as_tensor(coefficients, dtype=values.dtype, device=values.device)
    return (values*coefficients).sum(-1)


def gradient_check(model, norm, config, seed=19, count=8):
    bounds = np.asarray(config["parameter_bounds"])
    rng = np.random.default_rng(seed)
    theta = bounds[:,0]+rng.uniform(.1,.9,(count,3))*(bounds[:,1]-bounds[:,0])
    x = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    grad = torch.autograd.grad(objective(predict(model,x,norm),config).sum(), x)[0].detach().numpy()
    finite = np.empty_like(grad)
    for j in range(3):
        h = 1e-5*(bounds[j,1]-bounds[j,0])
        delta = np.zeros_like(theta)
        delta[:,j] = h
        with torch.no_grad():
            plus = objective(predict(model,torch.tensor(theta+delta),norm),config).numpy()
            minus = objective(predict(model,torch.tensor(theta-delta),norm),config).numpy()
        finite[:,j] = (plus-minus)/(2*h)
    relative = np.linalg.norm(grad-finite,axis=1)/np.maximum(np.linalg.norm(finite,axis=1),1e-10)
    return {"scope": "central differences of the surrogate, not Newton",
            "maximum_relative_l2_error": float(relative.max()),
            "maximum_absolute_error": float(np.abs(grad-finite).max()),
            "parameters": theta.tolist(), "autograd": grad.tolist(), "finite_difference": finite.tolist(),
            "passed": bool(relative.max() < 1e-5)}


def train(dataset, output, seed=7, epochs=3000):
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = np.load(Path(dataset)/"dataset.npz")
    meta = json.loads((Path(dataset)/"metadata.json").read_text())
    assert meta["complete"]
    eligible = np.flatnonzero(data["valid"] & np.isfinite(data["values"]).all(1))
    assert len(eligible) >= 24, "Collect enough valid trajectories before fitting a surrogate"
    groups = data["trajectory_id"][eligible]
    assert len(np.unique(groups)) == len(groups), "One terminal record per trajectory is required"
    order = np.random.default_rng(seed).permutation(eligible)
    ntrain, nval = int(.70*len(order)), max(4,int(.15*len(order)))
    splits = {"train": order[:ntrain], "validation": order[ntrain:ntrain+nval], "test": order[ntrain+nval:]}
    x, y = data["theta"], data["values"]
    norm = normalizer(x[splits["train"]],y[splits["train"]])
    xn = torch.tensor((x-norm["x_mean"])/norm["x_std"], dtype=torch.float64)
    yn = torch.tensor((y-norm["y_mean"])/norm["y_std"], dtype=torch.float64)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=1e-5)
    best, best_epoch, saved = float("inf"), 0, None
    history = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = (model(xn[splits["train"]])-yn[splits["train"]]).square().mean()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = float((model(xn[splits["validation"]])-yn[splits["validation"]]).square().mean())
        history.append([epoch,float(loss.detach()),validation])
        if validation < best-1e-7:
            best, best_epoch, saved = validation, epoch, copy.deepcopy(model.state_dict())
        if epoch-best_epoch >= 200:
            break
    model.load_state_dict(saved)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    with torch.no_grad():
        predictions = predict(model,torch.tensor(x,dtype=torch.float64),norm).numpy()
    metrics = {}
    for split, ids in splits.items():
        error = predictions[ids]-y[ids]
        metrics[split] = {"count": len(ids), "mae": np.abs(error).mean(0).tolist(),
                          "rmse": np.sqrt((error**2).mean(0)).tolist(),
                          "training_mean_predictor_rmse": np.sqrt(((y[ids]-norm["y_mean"])**2).mean(0)).tolist()}
    check = gradient_check(model,norm,meta["config"])
    assert check["passed"]
    checkpoint = {"state_dict": model.state_dict(), "normalization": norm, "config": meta["config"],
                  "splits": {k:v.tolist() for k,v in splits.items()}, "seed": seed,
                  "dataset": str(Path(dataset).resolve()), "metric_names": METRICS}
    torch.save(checkpoint,output/"model.pt")
    np.savez_compressed(output/"predictions.npz", observed=y, predicted=predictions,
                        theta=x, **splits)
    report = {"metrics": metrics, "metric_names": METRICS, "normalization": norm,
              "split_trajectory_ids": {k:data["trajectory_id"][v].tolist() for k,v in splits.items()},
              "best_epoch": best_epoch, "epochs_run": len(history), "history": history,
              "gradient_check": check, "training_seconds": time.perf_counter()-start,
              "dataset_end_to_end_seconds": meta["end_to_end_seconds"],
              "dataset_physics_calls": meta["physics_calls"],
              "torch_version": torch.__version__, "device": "cpu", "dtype": "float64",
              "scope": "fixed soil terminal-output regression; no state transition model or MPC"}
    write_json(output/"training.json",report)
    parity_plot(output)
    print(json.dumps({"test":metrics["test"],"gradient_check_relative":check["maximum_relative_l2_error"],
                      "training_seconds":report["training_seconds"]},indent=2))
    return report


def load_model(path):
    # Checkpoints created by this experiment contain tensors and primitive data.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


def parity_plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = np.load(Path(output)/"predictions.npz")
    fig, axes = plt.subplots(1,3,figsize=(12,3.8))
    for j,(ax,label) in enumerate(zip(axes,["Retained mass (kg)","Positive work (J)","Peak force (N)"])):
        ids = data["test"]
        actual, predicted = data["observed"][ids,j], data["predicted"][ids,j]
        ax.scatter(actual,predicted,s=25)
        limits = [min(actual.min(),predicted.min()),max(actual.max(),predicted.max())]
        ax.plot(limits,limits,"k--",linewidth=1)
        ax.set(xlabel=f"Newton: {label}",ylabel="Surrogate prediction",title=f"Held-out test: n={len(ids)}")
    fig.tight_layout()
    fig.savefig(Path(output)/"heldout_predictions.png",dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--dataset",type=Path,default=ROOT/"results/newton_earth/dataset")
    parser.add_argument("--output",type=Path,default=ROOT/"results/newton_earth/surrogate")
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--epochs",type=int,default=3000)
    args=parser.parse_args()
    train(args.dataset,args.output,args.seed,args.epochs)


if __name__ == "__main__":
    main()
