"""Batch 9: the transition model on synthetic transitions with a known answer."""

import numpy as np
import pytest

from newton_demo.earth_hole import planning, surrogate


def fake_transitions(rng, runs=12, worlds=3, cycles=3, shape=(12, 18)):
    rows = []
    for run in range(runs):
        for world in range(worlds):
            thickness = np.full(shape, .25)
            for cycle in range(cycles):
                action = rng.uniform(size=5)
                after = thickness.copy()
                after[3:9, 3:9] -= .02*action[2]                    # the run length sets how much leaves the hole
                after[3:9, 12:18] += .02*action[2]                   # and lands on the spoil cells
                labels = {"estimated_pump_energy_j": 4000+1000*action[2], "peak_boom_torque_nm": 300+100*action[3],
                          "peak_stick_torque_nm": 250., "peak_bucket_torque_nm": 100+50*action[0],
                          "spoil_gain_kg": 5*action[2], "missing_change_m3": -.001*action[2], "over_change_m3": .0005*max(action[4]-.6, 0.),
                          "misplaced_change_kg": .5*action[1],
                          "feasible": float(action[0] < .7), "valid_physics": 1.}
                rows.append({"source": "fake", "run": run, "world": world, "cycle": cycle, "held": False, "action": action.tolist(),
                             "thickness_before": thickness.astype(np.float32), "thickness_after": after.astype(np.float32),
                             "surface_before": thickness.astype(np.float32), "surface_after": after.astype(np.float32), "labels": labels})
                thickness = after
    return rows


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("surrogate")
    planning.save_transitions(fake_transitions(np.random.default_rng(0)), folder/"transitions.npz",
                              {"settled_thickness": np.full((12, 18), .25, dtype=np.float32), "grid_spacing": .02})
    return folder, surrogate.train([folder/"transitions.npz"], folder/"model", seed=3, epochs=1500)


def test_surrogate_learns_a_known_transition_and_splits_whole_trajectories(trained):
    tmp_path, report = trained
    test = report["metrics"]["test"]
    assert test["field_mae_m"] < .5*test["no_change_baseline_mae_m"]
    assert test["label_mae"]["estimated_pump_energy_j"] < .5*test["label_mean_baseline_mae"]["estimated_pump_energy_j"]
    assert report["gradient_check"]["passed"]
    groups = report["split_trajectories"]
    assert not set(groups["train"]) & set(groups["test"]) and not set(groups["train"]) & set(groups["validation"])
    assert report["metrics"]["multi_cycle_drift"]                         # held-out trajectories were rolled forward
    ensemble, _ = surrogate.load_ensemble(tmp_path/"model/ensemble.pt")
    assert len(ensemble.members) == 3 and (tmp_path/"model/surrogate.png").exists()


def test_checks_refit_without_each_bed_and_compare_spread_with_error(tmp_path):
    paths = []
    for seed in (1, 2):
        paths.append(tmp_path/f"bed_{seed}.npz")
        planning.save_transitions(fake_transitions(np.random.default_rng(seed), runs=8), paths[-1],
                                  {"settled_thickness": np.full((12, 18), .25, dtype=np.float32), "grid_spacing": .02})
    surrogate.train(paths, tmp_path/"model", seed=3, epochs=600)
    result = surrogate.check(tmp_path/"model", epochs=600)
    assert result["checks"]["splits_disjoint_and_complete"]
    assert result["checks"]["test_field_beats_no_change"] and result["checks"]["held_out_beds_field_beat_no_change"]
    assert [b["held_out_source"] for b in result["leave_one_bed_out"]] == [str(p) for p in paths]
    assert [c["fraction"] for c in result["learning_curve"]] == [.25, .5, 1.]
    assert result["learning_curve"][0]["transitions"] < result["learning_curve"][-1]["transitions"]
    assert result["calibration"]["test"]["missing_change_m3"]["rms_spread"] > 0
    for bed in result["leave_one_bed_out"]:                               # the control trains on about as many rows as the bed refit
        rows = bed["train_rows"]
        assert rows["held_out_bed"] < rows["main"] and abs(rows["size_matched"]-rows["held_out_bed"]) <= 9
        assert bed["bed_effect_field_mae_m"] == pytest.approx(bed["held_out_bed_on_test_rows"]["field_mae_m"]-bed["size_matched_on_test_rows"]["field_mae_m"])
    assert result["feasibility"]["actual_infeasible_usable"] > 0          # the fake labels mark action[0] >= .7 infeasible
    assert (tmp_path/"model/checks.json").exists() and (tmp_path/"model/surrogate_checks.png").exists()


def test_gradient_search_and_model_cem_improve_the_predicted_merit_with_equal_evaluations(trained):
    import torch
    from newton_demo.earth_hole import surrogate_planning as sp
    folder, _ = trained
    ensemble, _ = surrogate.load_ensemble(folder/"model/ensemble.pt")
    search = {"horizon_cycles": 2, "energy_weight": .05, "energy_ref_j_per_cycle": 5000., "minimum_std_unit": .05}
    options = {"starts": 8, "steps": 60, "learning_rate": .1, "cem_population": 16, "cem_elite": 4,
               "penalties": {"uncertainty": .5, "infeasible": 1.}}
    bounds = np.array([[0., 1.]]*4)
    state = {"change": np.zeros(ensemble.members[0][0].in_features-5), "missing_m3": .007, "over_m3": 0., "misplaced_kg": 0.,
             "required_volume_m3": .007, "required_mass_kg": 11., "surface_z_m": .5, "labels": surrogate.LABELS}
    unit, merit, used = sp.gradient_search(ensemble, state, bounds, search, options, seed=1)
    with torch.no_grad():
        start = sp.predicted_merit(ensemble, torch.tensor(np.random.default_rng(1).uniform(size=(8, 2, 4))), state, bounds,
                                   search, options["penalties"]).numpy()
    assert merit[0] < np.median(start) and np.all(np.diff(merit) >= 0) and used == 8*61
    cem_unit, cem_merit, cem_used = sp.model_cem(ensemble, state, bounds, search, options, seed=1, evaluations=used)
    assert cem_used <= used and cem_merit[0] < np.median(start)
    # In the fake data a longer run moves more soil out of the hole, so both should push the run long.
    assert unit[0][:, 2].mean() > .6 and cem_unit[0][:, 2].mean() > .6
    plans, predicted = sp.shortlist(unit, merit, 3)
    assert len(plans) <= 3 and all(np.abs(a-b).max() > .05 for i, a in enumerate(plans) for b in plans[i+1:])


def test_a_calibrated_three_member_ensemble_reads_a_spread_ratio_of_one():
    # Truth and members drawn from one distribution per row: the ensemble is calibrated by construction.
    rng = np.random.default_rng(0)
    centre, width = rng.normal(size=200_000), rng.uniform(.5, 2., size=200_000)
    members, truth = centre+width*rng.normal(size=(3, 200_000)), centre+width*rng.normal(size=200_000)
    result = surrogate.spread_calibration(members.mean(0)-truth, surrogate.member_spread(members))
    reference = surrogate.calibrated_reference(3)
    assert result["error_over_spread"] == pytest.approx(1., abs=.02)
    assert result["within_one_spread"] == pytest.approx(reference["within_one_spread"], abs=.01)
    assert result["within_two_spreads"] == pytest.approx(reference["within_two_spreads"], abs=.01)
    population = surrogate.spread_calibration(members.mean(0)-truth, members.std(0))
    assert population["error_over_spread"] == pytest.approx(np.sqrt(2.), abs=.03)   # the bias the scaling removes


def test_size_matched_control_takes_whole_trajectories_from_every_bed():
    trajectory = np.repeat(np.arange(12), 5)                              # 12 trajectories of 5 rows; 0 to 5 in bed 0, 6 to 11 in bed 1
    rows = np.arange(60)
    chosen = surrogate.size_matched(trajectory, rows, 23, seed=1)
    kept = np.unique(trajectory[chosen])
    assert len(chosen) == 25 and all(np.sum(trajectory[chosen] == t) == 5 for t in kept)
    assert (kept < 6).any() and (kept >= 6).any()


def test_map_cells_share_one_floored_scale():
    rng = np.random.default_rng(1)
    values = np.concatenate([np.zeros((50, 4)), rng.normal(0, 1e-5, (50, 2)), rng.normal(0, 3., (50, 2))], axis=1)
    scale = surrogate.scales(values, 6)
    # Cells that never moved in training get the shared map scale, not 1e-9, so a few mm there stays a modest input.
    assert np.allclose(scale[:6], surrogate.MAP_SCALE_FLOOR_M+1e-9) and np.allclose(scale[6:], values[:, 6:].std(0), rtol=1e-6)
    assert .003/scale[0] < 10


def test_predicted_merit_scores_a_plan_as_the_planning_merit_does():
    import torch
    from newton_demo.earth_hole import surrogate_planning

    class Fixed:
        def predict(self, x):
            labels = torch.zeros(3, x.shape[0], len(surrogate.LABELS), dtype=torch.float64)
            for name, value in {"estimated_pump_energy_j": 5000., "missing_change_m3": -.002, "over_change_m3": .0005,
                                "misplaced_change_kg": .3}.items():
                labels[..., surrogate.LABELS.index(name)] = value
            return torch.zeros(3, x.shape[0], 4, dtype=torch.float64), labels, torch.full((3, x.shape[0]), .9, dtype=torch.float64)

    state = {"change": np.zeros(4), "missing_m3": .007, "over_m3": .001, "misplaced_kg": 1., "required_volume_m3": .007,
             "required_mass_kg": 11., "surface_z_m": .5, "labels": surrogate.LABELS}
    search = {"energy_weight": .05, "energy_ref_j_per_cycle": 5000., "horizon_cycles": 2}
    predicted = float(surrogate_planning.predicted_merit(Fixed(), torch.full((1, 2, 4), .5, dtype=torch.float64), state,
                                                         np.array([[0., 1.]]*4), search, {"uncertainty": 1., "infeasible": 2.})[0])
    # Two cycles: missing .007-.004, over .001+.001, outside 1+.6 kg, energy 10 kJ; members agree and predict feasible.
    simulated = planning.merit({"missing_volume_m3": .003, "over_excavation_volume_m3": .002, "required_volume_m3": .007,
                                "material_outside_spoil_zone_kg": 1.6, "required_mass_kg": 11., "estimated_pump_energy_j": 1e4,
                                "completed": True}, search)
    assert abs(predicted-simulated) < 1e-9
