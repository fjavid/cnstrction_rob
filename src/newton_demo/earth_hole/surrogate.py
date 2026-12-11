"""Learned model of one dig cycle (Batch 9): soil mass map and action in, next mass map and cycle labels out.

A transition is one world and one cycle of a planner run (`planning.Planner.run`): the soil per metric
column before the cycle as a thickness at bulk density (its mass map), the dig action with the entry
height the template read from the terrain, the mass map after the cycle and the cycle's labels. The
model sees the map's change from the settled bed, pooled `POOL` x `POOL` to 60 mm cells, and the action;
it predicts the pooled change of the map over the cycle, the labels in `LABELS` and the probability
that the cycle is feasible. Held cycles (no stroke) are not transitions of an action and are left out.
Cycles with invalid physics give no labels: they are counted and kept out of fitting.

Three small MLPs are fitted on bootstrap samples of the training trajectories, with early stopping on
the validation trajectories. Splits group whole trajectories (one world of one run), so no state of a
test trajectory is seen in training. The ensemble spread is disagreement, not a calibrated interval.
Nothing here differentiates through Newton MPM: gradients are those of this model.
"""

import copy
import json
import time
from pathlib import Path

import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json

POOL = 3
LABELS = ["estimated_pump_energy_j", "peak_boom_torque_nm", "peak_stick_torque_nm", "peak_bucket_torque_nm",
          "spoil_gain_kg", "missing_change_m3", "over_change_m3", "misplaced_change_kg"]
ACTION_SIZE = 5            # dig.ACTION and the entry height
BULK_DENSITY = 1600.       # kg/m3: the mass maps are thicknesses at the settled bed's bulk density
MAP_SCALE_FLOOR_M = 1e-3   # 1 mm: the smallest normalization scale of a map cell


def pool(maps):
    maps = np.asarray(maps, dtype=float)
    nx, ny = (maps.shape[-2]//POOL)*POOL, (maps.shape[-1]//POOL)*POOL
    cropped = maps[..., :nx, :ny]
    return cropped.reshape(*maps.shape[:-2], nx//POOL, POOL, ny//POOL, POOL).mean(axis=(-3, -1))


def load(paths):
    """All transitions of the given files, with a trajectory id per transition (file, run, world)."""
    parts = []
    for number, path in enumerate(paths):
        with np.load(path) as data:
            names = [str(n) for n in data["label_names"]]
            part = {key: data[key] for key in ("source", "run", "world", "cycle", "held", "action", "thickness_before",
                                               "thickness_after", "labels")}
            part["settled"] = np.repeat(data["settled_thickness"][None], len(part["run"]), axis=0)
            part["cell_area"] = np.full(len(part["run"]), (POOL*float(data["grid_spacing"]))**2)
            part["label_names"] = names
            part["file"] = np.full(len(part["run"]), number)
            parts.append(part)
    names = parts[0]["label_names"]
    assert all(part["label_names"] == names for part in parts), "Transition files with different label sets"
    data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0] if key != "label_names"}
    data["label_names"] = names
    data["trajectory"] = np.unique(np.stack([data["file"], data["run"], data["world"]], 1), axis=0, return_inverse=True)[1].ravel()
    return data


def features(thickness, initial, action):
    """Model input: the pooled change of the mass map from the settled bed, then the action."""
    thickness, action = np.asarray(thickness), np.atleast_2d(action)
    return np.concatenate([pool(thickness-initial).reshape(len(action), -1), action], axis=1)


def arrays(data):
    """(x, field target, label target, feasible, usable mask, valid mask) for every transition."""
    names = data["label_names"]
    column = {name: names.index(name) for name in [*LABELS, "feasible", "valid_physics"]}
    x = features(data["thickness_before"], data["settled"], data["action"])
    field = pool(data["thickness_after"]-data["thickness_before"]).reshape(len(data["run"]), -1)
    labels = data["labels"][:, [column[name] for name in LABELS]]
    feasible = data["labels"][:, column["feasible"]]
    valid = data["labels"][:, column["valid_physics"]] > .5
    usable = ~data["held"] & np.isfinite(data["action"]).all(axis=1) & valid & np.isfinite(labels).all(axis=1)
    return x, field, labels, feasible, usable, valid


def split(trajectories, seed, fractions=(.7, .15)):
    order = np.random.default_rng(seed).permutation(np.unique(trajectories))
    ntrain = int(round(fractions[0]*len(order)))
    nval = max(1, int(round(fractions[1]*len(order))))
    sets = {"train": order[:ntrain], "validation": order[ntrain:ntrain+nval], "test": order[ntrain+nval:]}
    return {name: np.flatnonzero(np.isin(trajectories, ids)) for name, ids in sets.items()}


def scales(values, map_cells):
    """Per-column standard deviations, except that the first `map_cells` columns (a mass map) share one.

    A cell the training data barely moved (far field, or a heap that grows late) would otherwise get a
    scale near zero, and a few mm of soil there at planning time would become an input of 1e3 or more.
    The shared map scale is floored at `MAP_SCALE_FLOOR_M`.
    """
    scale = values.std(0)
    if map_cells:
        scale[:map_cells] = max(float(values[:, :map_cells].std()), MAP_SCALE_FLOOR_M)
    return scale+1e-9


def make_model(inputs, outputs, width=256):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs)).double()


class Ensemble:
    """Trained members with their normalization; `predict` works on numpy or torch inputs."""

    def __init__(self, members, norm, field_size):
        self.members, self.norm, self.field_size = members, norm, field_size

    def raw(self, x):
        import torch
        constants = {key: torch.as_tensor(value, dtype=torch.float64) for key, value in self.norm.items()}
        z = (x-constants["x_mean"])/constants["x_scale"]
        return torch.stack([member(z) for member in self.members])

    def predict(self, x):
        """Per member: (field change [m], labels, feasible probability)."""
        import torch
        constants = {key: torch.as_tensor(value, dtype=torch.float64) for key, value in self.norm.items()}
        out = self.raw(x)
        y = out[..., :-1]*constants["y_scale"]+constants["y_mean"]
        return y[..., :self.field_size], y[..., self.field_size:], torch.sigmoid(out[..., -1])


def train(paths, output, seed=7, epochs=3000, members=3):
    import torch
    started = time.perf_counter()
    torch.set_num_threads(4)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = load(paths)
    x, field, labels, feasible, usable, valid = arrays(data)
    splits = split(data["trajectory"], seed)
    fit = {name: ids[usable[ids]] for name, ids in splits.items()}
    assert len(fit["train"]) >= 16 and len(fit["validation"]) >= 4 and len(fit["test"]) >= 4, {k: len(v) for k, v in fit.items()}
    ensemble, histories, best_epochs = fit_ensemble(x, field, labels, feasible, fit, seed, epochs, members)
    trained, norm, y = ensemble.members, ensemble.norm, np.concatenate([field, labels], axis=1)
    report = evaluate(ensemble, data, x, field, labels, feasible, usable, valid, splits)
    report.update({"labels": LABELS, "pool": POOL, "inputs": int(x.shape[1]), "field_cells": int(field.shape[1]),
                   "transitions": int(len(x)), "usable": int(usable.sum()), "invalid_physics_excluded": int((~valid).sum()),
                   "held_excluded": int(data["held"].sum()), "split_trajectories": {k: np.unique(data["trajectory"][v]).tolist() for k, v in splits.items()},
                   "split_transitions": {k: int(len(v)) for k, v in fit.items()}, "best_epochs": best_epochs,
                   "training_seconds": time.perf_counter()-started, "sources": [str(p) for p in paths],
                   "gradient_check": gradient_check(ensemble, x[fit["test"][:3]]),
                   "scope": "one soil, one round target, nominal numerics; held-out trajectories only, no held-out soil or shape",
                   "uncertainty_note": "ensemble spread is disagreement, not a calibrated interval"})
    torch.save({"state_dicts": [m.state_dict() for m in trained], "norm": norm, "inputs": int(x.shape[1]),
                "outputs": int(y.shape[1]+1), "field_size": int(field.shape[1]), "labels": LABELS, "pool": POOL,
                "splits": {k: v.tolist() for k, v in splits.items()},
                "sources": [str(p) for p in paths]}, output/"ensemble.pt")
    write_json(output/"training.json", finite_json({**report, "histories": histories}))
    plot_training(report, output/"surrogate.png")
    return report


def fit_ensemble(x, field, labels, feasible, fit, seed, epochs=3000, members=3):
    """Members fitted on bootstrap samples of the rows fit["train"], each stopped early on fit["validation"]."""
    import torch
    y = np.concatenate([field, labels], axis=1)
    norm = {"x_mean": x[fit["train"]].mean(0), "x_scale": scales(x[fit["train"]], x.shape[1]-ACTION_SIZE),
            "y_mean": y[fit["train"]].mean(0), "y_scale": scales(y[fit["train"]], field.shape[1])}
    # The field gets one share of the loss and every label another, so 600 cells do not drown 8 labels.
    weight = np.concatenate([np.full(field.shape[1], 1/field.shape[1]), np.full(labels.shape[1], 1/labels.shape[1])])
    xx, yy, ff = (torch.tensor(a, dtype=torch.float64) for a in (x, (y-norm["y_mean"])/norm["y_scale"], feasible))
    ww = torch.tensor(weight)
    trained, histories, best_epochs = [], [], []
    for member in range(members):
        torch.manual_seed(seed+101*member)
        model = make_model(x.shape[1], y.shape[1]+1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        ids = torch.as_tensor(np.random.default_rng(seed+member).choice(fit["train"], len(fit["train"]), replace=True))
        val = torch.as_tensor(fit["validation"])
        z = (xx-torch.tensor(norm["x_mean"]))/torch.tensor(norm["x_scale"])

        def loss_of(rows):
            out = model(z[rows])
            regression = ((out[:, :-1]-yy[rows]).square()*ww).sum(1).mean()
            return regression+torch.nn.functional.binary_cross_entropy_with_logits(out[:, -1], ff[rows])

        best, best_epoch, saved, history = float("inf"), 0, None, []
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss = loss_of(ids)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                validation = float(loss_of(val))
            history.append([epoch, float(loss.detach()), validation])
            if validation < best-1e-6:
                best, best_epoch, saved = validation, epoch, copy.deepcopy(model.state_dict())
            if epoch-best_epoch >= 300:
                break
        model.load_state_dict(saved)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        trained.append(model)
        histories.append(history)
        best_epochs.append(best_epoch)
    return Ensemble(trained, norm, field.shape[1]), histories, best_epochs


def load_ensemble(path):
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    members = []
    for state in checkpoint["state_dicts"]:
        model = make_model(checkpoint["inputs"], checkpoint["outputs"])
        model.load_state_dict(state)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        members.append(model)
    return Ensemble(members, checkpoint["norm"], checkpoint["field_size"]), checkpoint


def evaluate(ensemble, data, x, field, labels, feasible, usable, valid, splits):
    import torch
    with torch.no_grad():
        f, l, p = (t.numpy() for t in ensemble.predict(torch.tensor(x, dtype=torch.float64)))
    f_mean, l_mean, p_mean = f.mean(0), l.mean(0), p.mean(0)
    cell = data["cell_area"][:, None]
    out = {}
    for name, ids in splits.items():
        ids = ids[usable[ids]]
        if not len(ids):
            continue
        error = f_mean[ids]-field[ids]
        moved = np.abs(field[ids]) > .005
        predicted_feasible = p_mean[ids] > .5
        out[name] = {
            "count": int(len(ids)),
            "field_mae_m": float(np.abs(error).mean()), "field_mae_where_soil_moved_m": float(np.abs(error[moved]).mean()) if moved.any() else None,
            "no_change_baseline_mae_m": float(np.abs(field[ids]).mean()),
            "label_mae": dict(zip(LABELS, np.abs(l_mean[ids]-labels[ids]).mean(0).tolist())),
            "label_mean_baseline_mae": dict(zip(LABELS, np.abs(labels[ids]-labels[splits["train"][usable[splits["train"]]]].mean(0)).mean(0).tolist())),
            "mass_change_predicted_kg": float((f_mean[ids]*cell[ids]).sum(1).mean()*BULK_DENSITY),
            "mass_change_actual_kg": float((field[ids]*cell[ids]).sum(1).mean()*BULK_DENSITY),
            "mass_balance_error_mae_kg": float(np.abs(((f_mean[ids]-field[ids])*cell[ids]).sum(1)).mean()*BULK_DENSITY),
            "ensemble_field_spread_m": float(f[:, ids].std(0).mean()),
            "actual_feasible": int((feasible[ids] > .5).sum()), "predicted_feasible": int(predicted_feasible.sum()),
            "false_feasible": int((predicted_feasible & (feasible[ids] < .5)).sum()),
            "actual_infeasible": int((feasible[ids] < .5).sum())}
    out["multi_cycle_drift"] = drift(ensemble, data, x, field, splits["test"][usable[splits["test"]]])
    return {"metrics": out}


def drift(ensemble, data, x, field, test):
    """Roll the model over consecutive test cycles of one trajectory, feeding its own map back in."""
    import torch
    initial = data["settled"]
    rows = []
    for trajectory in np.unique(data["trajectory"][test]):
        ids = np.sort(test[data["trajectory"][test] == trajectory])
        ids = ids[np.argsort(data["cycle"][ids])]
        if len(ids) < 2 or np.any(np.diff(data["cycle"][ids]) != 1):
            continue
        state = x[ids[0], :-ACTION_SIZE].copy()
        for step, index in enumerate(ids):
            features = np.concatenate([state, x[index, -ACTION_SIZE:]])
            with torch.no_grad():
                change = ensemble.predict(torch.tensor(features[None], dtype=torch.float64))[0].numpy().mean(0)[0]
            state = state+change
            actual = pool(data["thickness_after"][index]-initial[index]).ravel()
            rows.append({"trajectory": int(trajectory), "step": step+1, "mae_m": float(np.abs(state-actual).mean()),
                         "one_step_mae_m": float(np.abs(change-field[index]).mean())})
    return rows


def gradient_check(ensemble, x):
    """Autograd against central differences of the mean predicted labels with respect to the action inputs."""
    import torch
    worst = 0.
    for row in x:
        point = torch.tensor(row, dtype=torch.float64, requires_grad=True)
        value = lambda p: ensemble.predict(p[None])[1].mean(0).sum()
        grad = torch.autograd.grad(value(point), point)[0][-ACTION_SIZE:].numpy()
        numeric = []
        for j in range(len(row)-ACTION_SIZE, len(row)):
            step = 1e-6*max(1., abs(row[j]))
            plus, minus = row.copy(), row.copy()
            plus[j] += step
            minus[j] -= step
            with torch.no_grad():
                numeric.append(float((value(torch.tensor(plus))-value(torch.tensor(minus)))/(2*step)))
        numeric = np.array(numeric)
        worst = max(worst, float(np.linalg.norm(grad-numeric)/max(np.linalg.norm(numeric), 1e-12)))
    return {"maximum_relative_l2_error": worst, "passed": worst < 1e-4}


def member_spread(values):
    """Spread of an M-member ensemble (members on axis 0) scaled so that a calibrated ensemble's RMS spread
    equals the RMS error of its mean: sample standard deviation times sqrt((M+1)/M). With the population
    standard deviation a calibrated 3-member ensemble would show error/spread = sqrt((M+1)/(M-1)) = 1.41."""
    count = values.shape[0]
    return values.std(0, ddof=1)*np.sqrt((count+1)/count)


def calibrated_reference(members):
    """What `spread_calibration` reads for a calibrated ensemble: the error over `member_spread` is Student t
    with M-1 degrees of freedom."""
    from scipy.stats import t
    return {"error_over_spread": 1., "within_one_spread": float(2*t.cdf(1, members-1)-1),
            "within_two_spreads": float(2*t.cdf(2, members-1)-1)}


def size_matched(trajectory, rows, count, seed):
    """Whole training trajectories drawn at random from every bed until the row count is closest to `count`."""
    order = np.random.default_rng(seed).permutation(np.unique(trajectory[rows]))
    sizes = np.cumsum([np.sum(trajectory[rows] == t) for t in order])
    return rows[np.isin(trajectory[rows], order[:int(np.argmin(np.abs(sizes-count)))+1])]


def spread_calibration(error, spread):
    """How the ensemble's spread (`member_spread`) compares with the mean prediction's actual error."""
    error, spread = np.abs(np.ravel(error)), np.ravel(spread)
    return {"rms_error": float(np.sqrt((error**2).mean())), "rms_spread": float(np.sqrt((spread**2).mean())),
            "error_over_spread": float(np.sqrt((error**2).mean())/max(np.sqrt((spread**2).mean()), 1e-15)),
            "within_one_spread": float((error <= spread).mean()), "within_two_spreads": float((error <= 2*spread).mean())}


def check(run, epochs=3000, members=3):
    """Batch 9 checks of a trained ensemble on its own transition files, written to `run`/checks.json.

    Split integrity; spread against error on validation and test; one-step field error by cycle
    index (does the map lose information as digging history grows?); a learning curve from a quarter,
    half and all of the training trajectories; and leave-one-bed-out refits, which test the error
    when the initial bed (scene) was never seen, since the grouped splits share each scene's bed.
    Each bed refit trains on fewer rows than the main model, so each gets a size-matched control:
    a refit on as many rows of whole training trajectories drawn from every bed, the bed included.
    """
    import torch
    torch.set_num_threads(4)
    run = Path(run)
    ensemble, checkpoint = load_ensemble(run/"ensemble.pt")
    data = load([Path(p) for p in checkpoint["sources"]])
    x, field, labels, feasible, usable, valid = arrays(data)
    splits = {name: np.asarray(ids) for name, ids in checkpoint["splits"].items()}
    owners = [set(data["trajectory"][ids].tolist()) for ids in splits.values()]
    disjoint = all(not (a & b) for i, a in enumerate(owners) for b in owners[i+1:])
    covered = sorted(np.concatenate(list(splits.values())).tolist()) == list(range(len(x)))
    fit = {name: ids[usable[ids]] for name, ids in splits.items()}
    missing = LABELS.index("missing_change_m3")

    def scores(model, rows):
        with torch.no_grad():
            f, l, _ = (t.numpy() for t in model.predict(torch.tensor(x[rows], dtype=torch.float64)))
        return {"field_mae_m": float(np.abs(f.mean(0)-field[rows]).mean()), "no_change_mae_m": float(np.abs(field[rows]).mean()),
                "missing_change_mae_m3": float(np.abs(l.mean(0)[:, missing]-labels[rows, missing]).mean()),
                "missing_change_mean_baseline_m3": float(np.abs(labels[rows, missing]-labels[fit["train"], missing].mean()).mean())}, f, l

    calibration = {}
    for name in ("validation", "test"):
        _, f, l = scores(ensemble, fit[name])
        # Cells chosen on the predicted change, not the actual one: selecting on the outcome inflates the error.
        moved = np.abs(f.mean(0)) > .005
        calibration[name] = {"missing_change_m3": spread_calibration(l.mean(0)[:, missing]-labels[fit[name], missing], member_spread(l)[:, missing]),
                             "field_where_change_predicted_m": spread_calibration((f.mean(0)-field[fit[name]])[moved], member_spread(f)[moved])}
    _, f, _ = scores(ensemble, fit["test"])
    by_cycle = []
    for cycle in np.unique(data["cycle"][fit["test"]]):
        rows = data["cycle"][fit["test"]] == cycle
        by_cycle.append({"cycle": int(cycle), "count": int(rows.sum()), "field_mae_m": float(np.abs(f.mean(0)[rows]-field[fit["test"]][rows]).mean()),
                         "no_change_mae_m": float(np.abs(field[fit["test"]][rows]).mean())})
    curve = []
    trajectories = np.unique(data["trajectory"][fit["train"]])
    for fraction in (.25, .5, 1.):
        chosen = np.random.default_rng(0).permutation(trajectories)[:max(2, int(round(fraction*len(trajectories))))]
        rows = {"train": fit["train"][np.isin(data["trajectory"][fit["train"]], chosen)], "validation": fit["validation"]}
        model = ensemble if fraction == 1. else fit_ensemble(x, field, labels, feasible, rows, 7, epochs, members)[0]
        curve.append({"fraction": fraction, "trajectories": int(len(chosen)), "transitions": int(len(rows["train"])),
                      "validation": scores(model, fit["validation"])[0]})
    beds = []
    for bed in np.unique(data["file"]):
        rows = {name: fit[name][data["file"][fit[name]] != bed] for name in ("train", "validation")}
        held = np.flatnonzero(usable & (data["file"] == bed))
        tested = fit["test"][data["file"][fit["test"]] == bed]
        model = fit_ensemble(x, field, labels, feasible, rows, 7, epochs, members)[0]
        matched = size_matched(data["trajectory"], fit["train"], len(rows["train"]), int(bed))
        control = fit_ensemble(x, field, labels, feasible, {"train": matched, "validation": rows["validation"]}, 7, epochs, members)[0]
        # The same rows for all three models: the main model's test rows of this bed. The held-out-bed model
        # is also scored on every usable row of the bed, which is what the checks use.
        never, seen = scores(model, tested)[0], scores(control, tested)[0]
        beds.append({"held_out_source": checkpoint["sources"][int(bed)], "count": int(len(held)), "test_rows": int(len(tested)),
                     "train_rows": {"held_out_bed": int(len(rows["train"])), "size_matched": int(len(matched)), "main": int(len(fit["train"]))},
                     "held_out_bed": scores(model, held)[0], "held_out_bed_on_test_rows": never,
                     "size_matched_on_test_rows": seen, "main_model_on_test_rows": scores(ensemble, tested)[0],
                     "bed_effect_field_mae_m": never["field_mae_m"]-seen["field_mae_m"]})
    checks = {"splits_disjoint_and_complete": disjoint and covered,
              "test_field_beats_no_change": scores(ensemble, fit["test"])[0]["field_mae_m"] < scores(ensemble, fit["test"])[0]["no_change_mae_m"],
              "held_out_beds_field_beat_no_change": all(b["held_out_bed"]["field_mae_m"] < b["held_out_bed"]["no_change_mae_m"] for b in beds),
              "held_out_beds_remaining_volume_beats_mean": all(b["held_out_bed"]["missing_change_mae_m3"] < b["held_out_bed"]["missing_change_mean_baseline_m3"] for b in beds)}
    result = {"passed": all(checks.values()), "checks": checks, "calibration": calibration,
              "calibrated_reference": calibrated_reference(len(ensemble.members)), "test_error_by_cycle": by_cycle,
              "learning_curve": curve, "leave_one_bed_out": beds,
              "feasibility": {"actual_infeasible_usable": int((feasible[usable] < .5).sum()), "usable": int(usable.sum()),
                              "note": ("false-feasible rate is not measurable without infeasible examples" if not (feasible[usable] < .5).any()
                                       else "false-feasible counts per split are in training.json")},
              "note": (f"spread is the sample standard deviation of the {len(ensemble.members)} members times sqrt((M+1)/M), so a "
                       "calibrated ensemble reads error_over_spread about 1 and, for Gaussian scatter, the within-spread fractions of "
                       "calibrated_reference; error_over_spread > 1 means the spread understates the error. Field cells are those whose "
                       "predicted change exceeds 5 mm. bed_effect_field_mae_m comes from one refit per model on 13 to 50 test rows, "
                       "so its sign and size are within single-refit noise unless they exceed the learning-curve differences.")}
    write_json(run/"checks.json", finite_json(result))
    plot_checks(result, run/"surrogate_checks.png")
    return result


def plot_checks(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, grey, ink, muted = "#257de0", "#e0782a", "#b8b8b8", "#191919", "#666666"
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    rows = result["test_error_by_cycle"]
    axes[0].plot([r["cycle"] for r in rows], [1e3*r["field_mae_m"] for r in rows], color=blue, marker="o", markersize=3, label="model")
    axes[0].plot([r["cycle"] for r in rows], [1e3*r["no_change_mae_m"] for r in rows], color=grey, marker="o", markersize=3, label="no change")
    axes[0].set_xlabel("Cycle index of the held-out transition", fontsize=8, color=muted)
    axes[0].set_ylabel("One-cycle mass-map error (mm)", fontsize=8, color=muted)
    axes[0].set_title("One-cycle error by digging history (test)", fontsize=8.5, loc="left", color=ink)
    axes[0].legend(fontsize=7.5, frameon=False)
    curve = result["learning_curve"]
    axes[1].plot([c["transitions"] for c in curve], [1e3*c["validation"]["field_mae_m"] for c in curve], color=blue, marker="o", markersize=3, label="model")
    axes[1].axhline(1e3*curve[-1]["validation"]["no_change_mae_m"], color=grey, linestyle="--", linewidth=.8, label="no change")
    axes[1].set_xlabel("Training transitions", fontsize=8, color=muted)
    axes[1].set_ylabel("Validation mass-map error (mm)", fontsize=8, color=muted)
    axes[1].set_title("Learning curve", fontsize=8.5, loc="left", color=ink)
    axes[1].legend(fontsize=7.5, frameon=False)
    beds = result["leave_one_bed_out"]
    names = [f"{Path(b['held_out_source']).parent.name.replace('_', ' ')}\n{b['train_rows']['held_out_bed']}, {b['train_rows']['size_matched']}, "
             f"{b['train_rows']['main']}" for b in beds]
    position = np.arange(len(beds))
    axes[2].bar(position-.27, [1e3*b["held_out_bed_on_test_rows"]["field_mae_m"] for b in beds], .27, color=orange, label="bed never seen")
    axes[2].bar(position, [1e3*b["size_matched_on_test_rows"]["field_mae_m"] for b in beds], .27, color=blue, label="bed seen, same training size")
    axes[2].bar(position+.27, [1e3*b["main_model_on_test_rows"]["field_mae_m"] for b in beds], .27, color=grey, label="bed seen, all training rows")
    for i, b in enumerate(beds):
        axes[2].hlines(1e3*b["main_model_on_test_rows"]["no_change_mae_m"], i-.42, i+.42, color=muted, linestyle="--", linewidth=.8)
    axes[2].set_xticks(position)
    axes[2].set_xticklabels(names, fontsize=7.5)
    axes[2].set_ylabel("Mass-map error (mm)", fontsize=8, color=muted)
    axes[2].set_xlabel("Held-out bed; training rows of the three models", fontsize=8, color=muted)
    axes[2].set_title("Leave one bed out, same test rows (dashed: no change)", fontsize=8.5, loc="left", color=ink)
    axes[2].legend(fontsize=7, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(.5, -.3))
    for axis in axes:
        axis.set_ylim(bottom=0)
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_training(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, grey, ink, muted = "#257de0", "#b8b8b8", "#191919", "#666666"
    test = report["metrics"].get("test")
    if test is None:
        return
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    names = LABELS
    model = [test["label_mae"][n]/max(test["label_mean_baseline_mae"][n], 1e-12) for n in names]
    axes[0].barh(range(len(names)), model, color=blue, height=.6)
    axes[0].axvline(1, color=muted, linestyle="--", linewidth=.8)
    for i, v in enumerate(model):
        axes[0].annotate(f"{v:.2f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, color=ink)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([n.replace("_", " ") for n in names], fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_title("Held-out label error / error of predicting the training mean (dashed: 1)", fontsize=8.5, loc="left", color=ink)
    drift_rows = report["metrics"]["multi_cycle_drift"]
    for trajectory in sorted({r["trajectory"] for r in drift_rows}):
        rows = [r for r in drift_rows if r["trajectory"] == trajectory]
        axes[1].plot([r["step"] for r in rows], [1e3*r["mae_m"] for r in rows], color=blue, alpha=.6, marker="o", markersize=3)
    axes[1].axhline(1e3*test["no_change_baseline_mae_m"], color=grey, linestyle="--", linewidth=.8)
    axes[1].set_xlabel("Cycles rolled with the model's own map", fontsize=8, color=muted)
    axes[1].set_ylabel("Mass-map error (mm of soil)", fontsize=8, color=muted)
    axes[1].set_title("Multi-cycle drift on held-out trajectories (dashed: one-cycle no-change error)", fontsize=8.5, loc="left", color=ink)
    for axis in axes:
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)
