"""Cylinder height model: synthetic learning, trajectory isolation and derivatives."""

import json
import sys

import numpy as np
import pytest

from newton_demo.earth_hole import cli, cylinder_collection, surrogate
from newton_demo.earth_hole.heightnet_synthetic import generate


@pytest.fixture(scope="module")
def heightnet():
    # Delay torch until a heightnet test runs, as the first study's tests do.
    from newton_demo.earth_hole import heightnet
    return heightnet


@pytest.fixture(scope="module")
def trained(tmp_path_factory, heightnet):
    folder = tmp_path_factory.mktemp("heightnet")
    paths = [generate(folder/f"scene_{seed}.npz", runs=4, worlds=4, cycles=3, seed=seed) for seed in (1, 2)]
    result = heightnet.check(paths, folder/"model", epochs=16, width=4, batch_size=32, patience=8)
    return paths, folder/"model", result


def test_synthetic_learning_and_common_test_cells(trained):
    paths, output, report = trained
    assert report["test"]["heightnet"]["image_rmse_m"] < report["test"]["no_change"]["image_rmse_m"]
    for history in report["training"]["histories"]:
        assert min(h["validation_loss"] for h in history[1:]) < history[0]["validation_loss"]
        assert history[-1]["train_loss"] < history[1]["train_loss"]
    for row in report["test_error_by_cycle"]:
        scores = row["scores"]
        assert len({(s["rows"], s["regression_rows"], s["changed_cells"]) for s in scores.values()}) == 1
        for reference in ("no_change", "mlp"):
            assert row["beats"][reference] == (scores["heightnet"]["image_rmse_m"] < scores[reference]["image_rmse_m"])
    assert report["accepted"] == all(r["passed"] for r in report["test_error_by_cycle"])
    if not report["accepted"]:
        assert "not accurate enough" in report["conclusion"]
    assert [r["fraction"] for r in report["learning_curve"]] == [.25, .5, 1.]
    assert (output/"errors_by_cycle.png").stat().st_size > 1000
    assert (output/"learning_curve.png").stat().st_size > 1000
    assert json.loads((output/"checks.json").read_text())["accepted"] == report["accepted"]


def test_missing_test_cycle_fails_acceptance(trained, heightnet, tmp_path, monkeypatch):
    paths, output, _ = trained
    ensemble, training = heightnet.load_ensemble(output)
    reference, reference_training = heightnet.load_ensemble(output/"mlp")
    data = heightnet.load(paths)
    splits = {k: np.array(v) for k, v in training["splits"].items()}
    missing_cycle = int(data["cycle"][data["usable"]].max())
    keep = np.ones(len(data["cycle"]), dtype=bool)
    keep[splits["test"][data["cycle"][splits["test"]] == missing_cycle]] = False
    assert not keep.all()
    # Remove test rows and remap every split, retaining whole-trajectory ownership.
    new_indices = np.cumsum(keep)-1
    training["splits"] = {k: new_indices[rows[keep[rows]]].tolist() for k, rows in splits.items()}
    data = {k: values[keep] for k, values in data.items()}
    assert missing_cycle in data["cycle"][data["usable"]]
    assert missing_cycle not in data["cycle"][training["splits"]["test"]]

    (tmp_path/"ensemble.pt").touch()
    monkeypatch.setattr(heightnet, "load", lambda paths: data)
    monkeypatch.setattr(heightnet, "load_ensemble", lambda *a, **kw: (ensemble, training))
    monkeypatch.setattr(heightnet, "fit_ensemble", lambda *a, **kw:
                        (reference, reference_training) if kw["kind"] == "mlp" else (ensemble, training))
    monkeypatch.setattr(heightnet, "save_ensemble", lambda *a, **kw: None)
    monkeypatch.setattr(heightnet, "gradient_check", lambda *a: training["gradient_check"])
    monkeypatch.setattr(heightnet, "plot_checks", lambda *a: None)
    report = heightnet.check(paths, tmp_path)

    assert report["accepted"] is False
    assert report["splits_disjoint_and_complete"]
    missing = next(row for row in report["test_error_by_cycle"] if row["cycle"] == missing_cycle)
    assert missing["passed"] is False
    assert not any(missing["beats"].values())
    for scores in missing["scores"].values():
        assert scores["rows"] == scores["regression_rows"] == 0
        assert scores["image_rmse_m"] is None


def test_batch8_split_and_bootstrap_keep_whole_trajectories(trained, heightnet):
    paths, _, report = trained
    data = heightnet.load(paths)
    manifest = cylinder_collection.check_collection(paths)
    splits = {k: np.array(v) for k, v in report["training"]["splits"].items()}
    for name, ids in splits.items():
        expected = {(str(paths[int(data["file"][i])].resolve()), int(data["run"][i]), int(data["world"][i])) for i in ids}
        actual = {(r["file"], r["run"], r["world"]) for r in manifest["splits"][name]["trajectories"]}
        assert expected == actual
    train = splits["train"][data["usable"][splits["train"]]]
    sampled, chosen = heightnet.bootstrap(data, train, seed=0)
    for t in np.unique(data["trajectory"]):
        for row in train[data["trajectory"][train] == t]:
            assert (sampled == row).sum() == (chosen == t).sum()
    assert report["splits_disjoint_and_complete"]
    assert data["held"].any() and (~data["valid"]).any()
    assert (data["usable"] & ~data["regression"]).any()


def test_train_only_scales_and_infeasible_regression_mask(trained, heightnet):
    paths, _, report = trained
    data = heightnet.load(paths)
    splits = {k: np.array(v) for k, v in report["training"]["splits"].items()}
    original = heightnet.scales(data, splits["train"])
    # Infeasible/held/invalid targets must never influence regression, even when NaN.
    data["field"][~data["regression"]] = np.nan
    data["scalars"][~data["regression"]] = np.nan
    masked = heightnet.scales(data, splits["train"])
    for key in original:
        np.testing.assert_array_equal(masked[key], original[key])
    _, fit = heightnet.fit_ensemble(data, splits, epochs=1, members=1, width=2)
    assert np.isfinite(fit["histories"][0][-1]["train_loss"])
    held_out = np.concatenate([splits["validation"], splits["test"]])
    for key in ("images", "field", "scalars"):
        data[key][held_out] = 1e6
    after = heightnet.scales(data, splits["train"])
    for key in original:
        np.testing.assert_array_equal(after[key], original[key])


def test_save_load_and_action_gradient(trained, tmp_path, heightnet):
    import torch
    paths, output, report = trained
    ensemble, metadata = heightnet.load_ensemble(output)
    data = heightnet.load(paths)
    ids = np.flatnonzero(data["usable"])[:3]
    with torch.no_grad():
        expected = ensemble.predict(data["images"][ids], data["action"][ids])
    heightnet.save_ensemble(ensemble, tmp_path, metadata)
    reloaded, _ = heightnet.load_ensemble(tmp_path)
    with torch.no_grad():
        actual = reloaded.predict(data["images"][ids], data["action"][ids])
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert expected[0].shape == (3, 3, 80, 80)
    assert expected[1].shape == (3, 3, 5)
    assert report["gradient_check"]["passed"]
    assert max(np.linalg.norm(row["autograd"]) for row in report["gradient_check"]["rows"]) > 1e-3


def test_cli_routes_both_models(monkeypatch, tmp_path, capsys, heightnet):
    calls = []
    def train(paths, output, **options):
        calls.append((paths, output, options))
        return dict(training_seconds=1., parameters_per_member=1, metrics={}, gradient_check={})
    monkeypatch.setattr(heightnet, "train", train)
    monkeypatch.setattr(sys, "argv", ["cli", "train", "--model", "heightnet", "--dataset", "A.npz", "--dataset", "B.npz", "--output", str(tmp_path)])
    cli.main()
    assert len(calls[0][0]) == 2 and calls[0][2]["device"] == "cpu"
    monkeypatch.setattr(heightnet, "check", lambda *a, **kw: dict(accepted=False, conclusion="not accurate enough", test={}, gradient_check={}))
    monkeypatch.setattr(sys, "argv", ["cli", "validate", "--check", "heightnet", "--dataset", "A.npz", "--output", str(tmp_path)])
    cli.main()
    assert '"accepted": false' in capsys.readouterr().out
    monkeypatch.setattr(surrogate, "train", lambda *a, **kw: dict(metrics={}, gradient_check={}))
    monkeypatch.setattr(sys, "argv", ["cli", "train", "--dataset", "A.npz", "--output", str(tmp_path)])
    cli.main()
    assert len(calls) == 1
