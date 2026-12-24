"""One-cycle cylinder dynamics, independent of the hole target (Batch 9).

Inputs are height relative to the settled bed, the settled surface (absolute z),
and five physical action parameters. Outputs are height change, five physical
scalars and a feasibility logit. No fill, target, thickness or cycle is an input.
"""

import copy
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from newton_demo.common import write_json
from . import surrogate

LABELS = ["estimated_pump_energy_j", "peak_boom_torque_nm", "peak_stick_torque_nm",
          "peak_bucket_torque_nm", "removed_mass_kg"]
# Union of the frozen search boxes for the 0.3 m holes, depths .05/.10/.15 m.
# One common box: normalizing by each row's target would leak the target.
# Entry top is terrain-derived, not searched; scale it over the bed's z extent.
ACTION_BOUNDS = np.array([[-np.arcsin(.15/.9), np.arcsin(.15/.9)],
                          [.67, .99], [.06, .26], [.07, .25], [-.24, .26]])
CHANGED_M = 1e-6


def load(datasets):
    paths = list(dict.fromkeys(Path(p).resolve() for p in datasets))
    parts = []
    for number, path in enumerate(paths):
        with np.load(path) as saved:
            names = saved["label_names"].tolist()
            part = {k: saved[k] for k in ("run", "world", "cycle", "held", "action")}
            height = saved["height_before"]
            assert height.shape[1:] == (80, 80) and np.isclose(saved["grid_spacing"], .02)
            assert np.allclose(saved["grid_lo"][:2], [-.5, -.8])
            bed = np.broadcast_to(saved["settled_surface"], height.shape)
            part.update(images=np.stack([height, bed], axis=1),
                        field=saved["height_after"]-height,
                        scalars=saved["labels"][:, [names.index(n) for n in LABELS]],
                        feasible=saved["labels"][:, names.index("feasible")],
                        valid=saved["labels"][:, names.index("valid_physics")] > .5,
                        file=np.full(len(height), number))
            parts.append(part)
    data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    data["trajectory"] = np.unique(np.stack([data[k] for k in ("file", "run", "world")], 1),
                                   axis=0, return_inverse=True)[1]
    data["usable"] = ~data["held"] & data["valid"]
    data["regression"] = data["usable"] & (data["feasible"] > .5)
    for key in ("images", "action", "feasible"):
        assert np.isfinite(data[key][data["usable"]]).all(), f"Nonfinite usable {key}"
    for key in ("field", "scalars"):
        assert np.isfinite(data[key][data["regression"]]).all(), f"Nonfinite feasible {key}"
    return data


def scales(data, train):
    """Fit input scales on usable training rows, target scales on feasible ones."""
    usable = train[data["usable"][train]]
    regression = train[data["regression"][train]]
    images = data["images"][usable]
    field = data["field"][regression].reshape(len(regression), -1)
    values = np.concatenate([field, data["scalars"][regression]], axis=1)
    scale = surrogate.scales(values, 80*80)
    return {"image_mean": images.mean(axis=(0, 2, 3))[:, None, None],
            "image_scale": np.maximum(images.std(axis=(0, 2, 3)), .001)[:, None, None],
            "field_mean": field.mean(0).reshape(80, 80), "field_scale": scale[0],
            "scalar_mean": values[:, 6400:].mean(0),
            "scalar_scale": np.maximum(scale[6400:], 1e-3),
            "action_low": ACTION_BOUNDS[:, 0], "action_width": np.diff(ACTION_BOUNDS)[:, 0]}


class HeightNet(nn.Module):
    def __init__(self, width=6):
        super().__init__()
        w = width
        self.enc1 = nn.Sequential(nn.Conv2d(4, w, 3, padding=1), nn.SiLU())
        self.enc2 = nn.Sequential(nn.Conv2d(w, 2*w, 3, stride=2, padding=1), nn.SiLU())
        self.enc3 = nn.Sequential(nn.Conv2d(2*w, 4*w, 3, stride=2, padding=1), nn.SiLU())
        self.film = nn.Linear(5, 8*w)
        self.middle = nn.Sequential(nn.Conv2d(4*w, 4*w, 3, padding=1), nn.SiLU())
        self.dec2 = nn.Sequential(nn.Conv2d(6*w, 2*w, 3, padding=1), nn.SiLU())
        self.dec1 = nn.Sequential(nn.Conv2d(3*w, w, 3, padding=1), nn.SiLU())
        self.field = nn.Conv2d(w, 1, 1)
        self.scalars = nn.Sequential(nn.Linear(4*w+5, 32), nn.SiLU(), nn.Linear(32, 6))
        xy = torch.linspace(-1, 1, 80)
        self.register_buffer("coordinates", torch.stack(torch.meshgrid(xy, xy, indexing="ij"))[None])

    def forward(self, images, action):
        # Fixed coordinates locate a stroke even on a completely flat bed.
        one = self.enc1(torch.cat([images, self.coordinates.expand(len(images), -1, -1, -1)], 1))
        two = self.enc2(one)
        gamma, beta = self.film(action).chunk(2, dim=1)
        middle = self.middle(self.enc3(two)*(1+gamma[:, :, None, None])+beta[:, :, None, None])
        two_out = self.dec2(torch.cat([F.interpolate(middle, size=(40, 40), mode="bilinear", align_corners=False), two], 1))
        one_out = self.dec1(torch.cat([F.interpolate(two_out, size=(80, 80), mode="bilinear", align_corners=False), one], 1))
        scalars = self.scalars(torch.cat([middle.mean((2, 3)), action], 1))
        return self.field(one_out)[:, 0], scalars[:, :5], scalars[:, 5]


class PooledMLP(nn.Module):
    """First-study MLP, with exact 4x4 pooling instead of its 3x3 edge crop."""
    def __init__(self):
        super().__init__()
        self.net = surrogate.make_model(2*20*20+5, 20*20+6).float()

    def forward(self, images, action):
        pooled = F.avg_pool2d(images, 4).flatten(1)
        out = self.net(torch.cat([pooled, action], 1))
        field = F.interpolate(out[:, :400].reshape(-1, 1, 20, 20), size=(80, 80), mode="bilinear", align_corners=False)
        return field[:, 0], out[:, 400:405], out[:, 405]


class Ensemble:
    def __init__(self, members, norm, config):
        self.members, self.norm, self.config = members, norm, config

    def tensors(self, images, action):
        parameter = next(self.members[0].parameters())
        convert = lambda a: torch.as_tensor(a, dtype=parameter.dtype, device=parameter.device)
        return convert(images), convert(action), {k: convert(v) for k, v in self.norm.items()}

    def predict(self, images, action, *, return_logits=False):
        """Physical predictions, member axis first; probability (or raw logit for planning)."""
        images, action, n = self.tensors(images, action)
        images = (images-n["image_mean"])/n["image_scale"]
        action = 2*(action-n["action_low"])/n["action_width"]-1  # no clipping; preserve gradients
        outputs = [member(images, action) for member in self.members]
        field, scalars, logits = [torch.stack(items) for items in zip(*outputs)]
        return (field*n["field_scale"]+n["field_mean"],
                scalars*n["scalar_scale"]+n["scalar_mean"], logits if return_logits else logits.sigmoid())


def bootstrap(data, train, seed):
    """Sample whole training trajectories with replacement, preserving multiplicity."""
    trajectories = np.unique(data["trajectory"][train])
    chosen = np.random.default_rng(seed).choice(trajectories, len(trajectories), replace=True)
    return np.concatenate([train[data["trajectory"][train] == t] for t in chosen]), chosen


def fit_ensemble(data, splits, seed=0, epochs=80, members=3, width=6, batch_size=32,
                 patience=12, device="cpu", kind="heightnet"):
    started = time.perf_counter()
    torch.set_num_threads(4)
    fit = {k: rows[data["usable"][rows]] for k, rows in splits.items()}
    for name in ("train", "validation"):
        assert len(fit[name]) and data["regression"][fit[name]].any(), f"No feasible {name} rows"
    assert epochs > 0 and members > 0
    norm = scales(data, fit["train"])
    if kind == "mlp":
        mean = torch.as_tensor(norm["field_mean"])[None, None]
        norm["field_mean"] = F.interpolate(F.avg_pool2d(mean, 4), size=(80, 80), mode="bilinear", align_corners=False)[0, 0].numpy()
    config = dict(seed=seed, epochs=epochs, members=members, width=width, batch_size=batch_size,
                  patience=patience, kind=kind)
    const = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in norm.items()}
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    images = (tensor(data["images"])-const["image_mean"])/const["image_scale"]
    actions = 2*(tensor(data["action"])-const["action_low"])/const["action_width"]-1
    # Only index regression targets on feasible rows; infeasible labels may be NaN.
    field = tensor((data["field"]-norm["field_mean"])/norm["field_scale"])
    scalars = tensor((data["scalars"]-norm["scalar_mean"])/norm["scalar_scale"])
    feasible = tensor(data["feasible"])
    trained, histories, best_epochs, samples = [], [], [], []
    for member in range(members):
        torch.manual_seed(seed+101*member)
        model = (HeightNet(width) if kind == "heightnet" else PooledMLP()).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
        ids, trajectories = bootstrap(data, fit["train"], seed+member)
        samples.append(trajectories.tolist())
        rng = np.random.default_rng(seed+member)

        def loss_of(rows):
            f, s, logit = model(images[rows], actions[rows])
            keep = feasible[rows] > .5
            loss = F.binary_cross_entropy_with_logits(logit, feasible[rows])
            if keep.any():
                loss = loss+F.mse_loss(f[keep], field[rows][keep])+F.mse_loss(s[keep], scalars[rows][keep])
            return loss

        def validation_loss():
            # Weight each head by its own population, independently of batch composition.
            sums, counts = np.zeros(3), np.zeros(3)
            with torch.no_grad():
                for start in range(0, len(fit["validation"]), batch_size):
                    rows = fit["validation"][start:start+batch_size]
                    f, s, logit = model(images[rows], actions[rows])
                    keep = feasible[rows] > .5
                    n = int(keep.sum())
                    sums[2] += float(F.binary_cross_entropy_with_logits(logit, feasible[rows], reduction="sum"))
                    counts[2] += len(rows)
                    if n:
                        sums[:2] += [float(F.mse_loss(f[keep], field[rows][keep]))*n,
                                     float(F.mse_loss(s[keep], scalars[rows][keep]))*n]
                        counts[:2] += n
            return float((sums/counts).sum())

        history = [{"epoch": -1, "validation_loss": validation_loss()}]
        best, best_epoch, saved = history[0]["validation_loss"], -1, copy.deepcopy(model.state_dict())
        for epoch in range(epochs):
            total = 0.
            order = rng.permutation(ids)
            for start in range(0, len(order), batch_size):
                rows = order[start:start+batch_size]
                optimizer.zero_grad()
                loss = loss_of(rows)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())*len(rows)
            validation = validation_loss()
            assert np.isfinite(validation), "Nonfinite training loss"
            history.append(dict(epoch=epoch, train_loss=total/len(ids), validation_loss=validation))
            if validation < best-1e-6:
                best, best_epoch, saved = validation, epoch, copy.deepcopy(model.state_dict())
            if epoch-best_epoch >= patience:
                break
        model.load_state_dict(saved)
        model.eval().requires_grad_(False)
        trained.append(model)
        histories.append(history)
        best_epochs.append(best_epoch)
    report = {"training_seconds": time.perf_counter()-started, "histories": histories,
              "best_epochs": best_epochs, "bootstrap_trajectories": samples,
              "parameters_per_member": sum(p.numel() for p in trained[0].parameters()),
              "device": str(device), "torch_version": str(torch.__version__), "config": config}
    return Ensemble(trained, norm, config), report


def save_ensemble(ensemble, output, metadata=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in ensemble.members],
                "norm": ensemble.norm, "config": ensemble.config, "metadata": metadata or {}}, output/"ensemble.pt")


def load_ensemble(output, device="cpu"):
    checkpoint = torch.load(Path(output)/"ensemble.pt", map_location=device, weights_only=False)
    config = checkpoint["config"]
    members = []
    for state in checkpoint["state_dicts"]:
        model = (HeightNet(config["width"]) if config["kind"] == "heightnet" else PooledMLP()).to(device)
        model.load_state_dict(state)
        members.append(model.eval().requires_grad_(False))
    return Ensemble(members, checkpoint["norm"], config), checkpoint["metadata"]


def predictions(ensemble, data, rows):
    chunks = []
    with torch.no_grad():
        for start in range(0, len(rows), 32):
            ids = rows[start:start+32]
            chunks.append([p.mean(0).cpu().numpy() for p in ensemble.predict(data["images"][ids], data["action"][ids])])
    return tuple(np.concatenate(values) for values in zip(*chunks))


def metrics(data, rows, predicted):
    f, s, probability = predicted
    regression = data["regression"][rows]
    error = f[regression]-data["field"][rows][regression]
    changed = np.abs(data["field"][rows][regression]) > CHANGED_M
    scalar_error = s[regression]-data["scalars"][rows][regression]
    rmse = lambda a: float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) if a.size else None
    actual = data["feasible"][rows] > .5
    return {"rows": len(rows), "regression_rows": int(regression.sum()),
            "image_rmse_m": rmse(error), "changed_cells_rmse_m": rmse(error[changed]),
            "changed_cells": int(changed.sum()),
            "scalar_rmse": {n: rmse(scalar_error[:, j]) for j, n in enumerate(LABELS)},
            "feasibility_accuracy": float(((probability > .5) == actual).mean()) if len(rows) else None,
            "actual_infeasible": int((~actual).sum()),
            "false_feasible": int(((probability > .5) & ~actual).sum())}


def evaluate(ensemble, data, rows):
    rows = rows[data["usable"][rows]]
    assert len(rows), "No usable evaluation rows"
    return metrics(data, rows, predictions(ensemble, data, rows))


def gradient_check(ensemble, images, actions):
    """Autograd versus central differences of sum(scalar prediction / train scale).

    This diagnostic score has no target and is not the future planner objective.
    Use float64 copies to separate derivative correctness from float32 cancellation.
    Derivatives are with respect to physical action units, including entry top.
    """
    model = copy.deepcopy(ensemble)
    model.members = [m.cpu().double() for m in model.members]
    results = []
    for image, action in zip(images, actions):
        point = torch.tensor(action, dtype=torch.float64, requires_grad=True)
        def score(a):
            scalar = model.predict(image[None], a[None])[1].mean(0)
            return (scalar/torch.as_tensor(model.norm["scalar_scale"])).sum()
        analytic = torch.autograd.grad(score(point), point)[0].numpy()
        numeric = []
        for j, width in enumerate(model.norm["action_width"]):
            step = 1e-5*width
            offset = torch.zeros(5, dtype=torch.float64)
            offset[j] = step
            with torch.no_grad():
                numeric.append(float((score(point+offset)-score(point-offset))/(2*step)))
        error = float(np.linalg.norm(analytic-numeric)/max(np.linalg.norm(numeric), 1e-12))
        results.append({"autograd": analytic.tolist(), "finite_difference": numeric, "relative_l2_error": error})
    worst = max(row["relative_l2_error"] for row in results)
    return {"maximum_relative_l2_error": worst, "passed": worst < 1e-4, "rows": results,
            "score": "sum of five predicted physical scalars divided by train scalar scales; float64; physical actions"}


def dataset_fingerprints(datasets):
    return [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in dict.fromkeys(Path(p).resolve() for p in datasets)]


def train(datasets, output, **options):
    data = load(datasets)
    splits = surrogate.split(data["trajectory"], options.get("seed", 0))
    ensemble, report = fit_ensemble(data, splits, **options)
    report.update(sources=dataset_fingerprints(datasets), splits={k: v.tolist() for k, v in splits.items()},
                  split_trajectories={k: np.unique(data["trajectory"][v]).tolist() for k, v in splits.items()},
                  split_counts={k: {"usable": int(data["usable"][v].sum()),
                                    "regression": int(data["regression"][v].sum())} for k, v in splits.items()},
                  metrics={k: evaluate(ensemble, data, v) for k, v in splits.items()})
    test = splits["test"][data["usable"][splits["test"]]][:3]
    report["gradient_check"] = gradient_check(ensemble, data["images"][test], data["action"][test])
    save_ensemble(ensemble, output, report)
    write_json(Path(output)/"training.json", report)
    return report


def check(datasets, output, device="cpu", **options):
    """Train if needed, then compare identical test rows/cells and fit learning curves."""
    started = time.perf_counter()
    output = Path(output)
    if not (output/"ensemble.pt").exists():
        train(datasets, output, device=device, **options)
    ensemble, training = load_ensemble(output, device)
    assert training["sources"] == dataset_fingerprints(datasets), "Checkpoint was fitted on different datasets/order"
    data = load(datasets)
    splits = {k: np.asarray(v) for k, v in training["splits"].items()}
    owners = [set(data["trajectory"][v]) for v in splits.values()]
    disjoint = not any(a & b for i, a in enumerate(owners) for b in owners[i+1:])
    complete = sorted(np.concatenate(list(splits.values())).tolist()) == list(range(len(data["action"])))
    assert disjoint and complete
    config = dict(ensemble.config, device=device)
    reference, reference_training = fit_ensemble(data, splits, **{**config, "kind": "mlp"})
    save_ensemble(reference, output/"mlp", reference_training)
    test = splits["test"][data["usable"][splits["test"]]]
    predicted = {"heightnet": predictions(ensemble, data, test), "mlp": predictions(reference, data, test)}
    # No-change's scalar/feasibility references are constant training means.
    train_rows = splits["train"][data["usable"][splits["train"]]]
    predicted["no_change"] = (np.zeros((len(test), 80, 80)),
        np.broadcast_to(ensemble.norm["scalar_mean"], (len(test), 5)),
        np.full(len(test), data["feasible"][train_rows].mean()))
    by_cycle = []
    for cycle in np.unique(data["cycle"][data["usable"]]):
        keep = data["cycle"][test] == cycle
        scores = {name: metrics(data, test[keep], tuple(v[keep] for v in values)) for name, values in predicted.items()}
        model = scores["heightnet"]["image_rmse_m"]
        comparison = {name: model is not None and model < scores[name]["image_rmse_m"] for name in ("no_change", "mlp")}
        by_cycle.append({"cycle": int(cycle), "scores": scores, "beats": comparison, "passed": all(comparison.values())})
    curve = []
    trajectories = np.random.default_rng(config["seed"]).permutation(np.unique(data["trajectory"][train_rows]))
    for fraction in (.25, .5, 1.):
        chosen = trajectories[:max(1, round(fraction*len(trajectories)))]
        subset = {**splits, "train": train_rows[np.isin(data["trajectory"][train_rows], chosen)]}
        model = ensemble if fraction == 1. else fit_ensemble(data, subset, **config)[0]
        curve.append({"fraction": fraction, "trajectories": len(chosen), "transitions": len(subset["train"]),
                      "validation": evaluate(model, data, splits["validation"]), "test": evaluate(model, data, splits["test"])})
    accepted = bool(by_cycle) and all(row["passed"] for row in by_cycle)
    failed = [row["cycle"] for row in by_cycle if not row["passed"]]
    result = {"accepted": accepted,
              "acceptance_rule": "strictly lower 80x80 image RMSE than both references at every test cycle index; unscorable indices fail",
              "conclusion": ("Model beats both references at every test cycle index." if accepted else
                             f"Model is not accurate enough: failed or unscorable cycle indices {failed}. Do not proceed to planning."),
              "splits_disjoint_and_complete": disjoint and complete,
              "test": {name: metrics(data, test, values) for name, values in predicted.items()},
              "test_error_by_cycle": by_cycle, "learning_curve": curve,
              "gradient_check": gradient_check(ensemble, data["images"][test[:3]], data["action"][test[:3]]),
              "training": training, "mlp_training": reference_training,
              "changed_cell_threshold_m": CHANGED_M,
              "evaluation_rows": "non-held valid physics for feasibility; feasible subset for image/scalar regression, identical for all methods",
              "scope": "one-step held-out trajectories; synthetic results do not establish simulator accuracy; ensemble spread is not calibrated",
              "check_seconds": time.perf_counter()-started}
    write_json(output/"checks.json", result)
    plot_checks(result, output)
    return result


def plot_checks(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = result["test_error_by_cycle"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for axis, metric, title in zip(axes, ("image_rmse_m", "changed_cells_rmse_m"), ("All 80×80 cells", "Cells with actual change > 1 µm")):
        for name in ("heightnet", "mlp", "no_change"):
            axis.plot([r["cycle"] for r in rows], [1000*r["scores"][name][metric] if r["scores"][name][metric] is not None else np.nan for r in rows], marker="o", label=name)
        axis.set(title=title, xlabel="Test cycle index", ylabel="Height change RMSE (mm)", ylim=(0, None))
        axis.legend()
    figure.tight_layout()
    figure.savefig(output/"errors_by_cycle.png", dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    curve = result["learning_curve"]
    for split in ("validation", "test"):
        axes[0].plot([r["trajectories"] for r in curve], [1000*r[split]["image_rmse_m"] for r in curve], marker="o", label=split)
    axes[0].set(xlabel="Training trajectories", ylabel="Height change RMSE (mm)", title="25 / 50 / 100% of training trajectories")
    axes[0].legend()
    for j, history in enumerate(result["training"]["histories"]):
        axes[1].plot([h["epoch"] for h in history], [h["validation_loss"] for h in history], label=f"member {j+1}")
    axes[1].set(xlabel="Epoch (-1 = initialization)", ylabel="Normalized validation loss", title="Early stopping")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output/"learning_curve.png", dpi=150)
    plt.close(figure)
