"""Height-field objective, action gradients, ranking gate and cylinder episode plumbing.

Tests with `torch` in their name import it lazily; the rest run in the sandbox.
The small training fixture and parked CPU episode are not physics qualification.
"""

import copy
import inspect
import itertools
import json
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from newton_demo.earth_hole import cli, cylinder_planning, heightnet_planning as hp, motion, planning
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.metrics import cylinder_fill, make_grid
from newton_demo.earth_hole.synthetic import bed_particles
from newton_demo.earth_hole.target import coverage, footprint_distance


def config():
    return load_config("configs/earth_hole_v2/heightnet_shallow.json")


def state(cfg, surface=.205):
    grid = make_grid(cfg)
    x, y = [grid["lo"][a]+(np.arange(80)+.5)*grid["spacing"] for a in (0, 1)]
    points = np.stack(np.meshgrid(x, y, indexing="ij"), -1)
    target = {**cfg["target"], "surface_z_m": .26, "bottom_z_m": .16}
    fields = {"grid": grid, "initial_surface": np.full((80, 80), .26),
              "final_surface": np.full((80, 80), surface),
              "footprint_weights": coverage(footprint_distance(points, target["footprint"]), .02)}
    return hp.model_state(SimpleNamespace(fields=fields, target=target))


def test_pilot_config_preserves_frozen_scene_and_cem_reference():
    cfg = config()
    cem = load_config("configs/earth_hole_v2/cem_shallow.json")
    assert cfg["simulation"] == cem["simulation"]
    assert cfg["target"] == cem["target"]
    assert cfg["episode"] == cem["episode"]
    assert cfg["search"]["horizon_cycles"] == 1 and cem["search"]["horizon_cycles"] == 2
    assert cfg["search"]["cylinder_fill_penalty_weight"] == cem["search"]["cylinder_fill_penalty_weight"] == 100
    assert cfg["heightnet_search"]["shortlist"] == cfg["simulation"]["world_count"] == 8


@pytest.mark.parametrize("fill", [1., 0., .5])
def test_predicted_fill_torch_matches_flat_particle_columns(fill):
    import torch
    cfg = config()
    initial, masses = bed_particles(cfg, .02)
    top = .16+.1*fill
    removed = initial[:, 2]+.01 > top+1e-10
    final = initial.copy()
    final[~removed, 2] += top-(initial[~removed, 2]+.01).max()
    measured, fields = cylinder_fill(initial, final, masses, cfg, removed)
    assert measured["cylinder_fill_fraction"] == pytest.approx(fill, abs=1e-8)
    actual = hp.predicted_fill(torch.tensor(fields["final_surface"]), measured["target"], fields["footprint_weights"])
    assert float(actual) == pytest.approx(measured["cylinder_fill_fraction"], abs=.0035)
    assert abs(float(actual)-fill) <= .0005*np.log(2)/.1+1e-8


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from newton_demo.earth_hole import heightnet, surrogate
    from newton_demo.earth_hole.heightnet_synthetic import generate
    folder = tmp_path_factory.mktemp("heightnet_planner")
    path = generate(folder/"transitions.npz", runs=3, worlds=4, cycles=3, seed=3)
    data = heightnet.load([path])
    model, report = heightnet.fit_ensemble(data, surrogate.split(data["trajectory"], 0),
                                          epochs=8, members=2, width=2, batch_size=16, patience=8)
    assert all(min(r["validation_loss"] for r in history[1:]) < history[0]["validation_loss"]
               for history in report["histories"])
    heightnet.save_ensemble(model, folder/"model")
    return model, folder/"model"


def test_full_score_torch_action_gradient_includes_image_head(trained):
    import torch
    model = copy.deepcopy(trained[0])
    model.members = [member.double() for member in model.members]
    cfg, terrain = config(), state(config())
    point = torch.tensor([.02, .83, .16, .20, .24], dtype=torch.float64, requires_grad=True)
    score, parts = hp.score_actions(model, point[None], terrain, cfg["search"], cfg["heightnet_search"])
    analytic = torch.autograd.grad(score.sum(), point, retain_graph=True)[0]
    image_gradient = torch.autograd.grad(parts["predicted_fill"].sum(), point)[0]
    assert image_gradient.norm() > 1e-6, "Must exercise gradients through the image head"
    numeric = []
    for index, width in enumerate(model.norm["action_width"]):
        step = 1e-5*width
        offset = torch.zeros_like(point)
        offset[index] = step
        with torch.no_grad():
            plus = hp.score_actions(model, (point+offset)[None], terrain, cfg["search"], cfg["heightnet_search"])[0]
            minus = hp.score_actions(model, (point-offset)[None], terrain, cfg["search"], cfg["heightnet_search"])[0]
        numeric.append(float((plus-minus)[0]/(2*step)))
    relative = np.linalg.norm(analytic.numpy()-numeric)/max(np.linalg.norm(numeric), 1e-12)
    assert relative < 1e-4
    with torch.no_grad():
        image = torch.tensor(terrain["images"])[None]
        probability = model.predict(image, point[None])[2]
        logits = model.predict(image, point[None], return_logits=True)[2]
    torch.testing.assert_close(probability, logits.sigmoid())


def test_full_score_torch_adds_cycle_delta_and_all_penalties():
    import torch
    cfg, terrain = config(), state(config())
    actions = torch.zeros((1, 5), dtype=torch.float64)

    def predict(images, actions, return_logits):
        assert return_logits
        delta = actions.new_tensor([-.01, -.03])[:, None, None, None].expand(2, 1, 80, 80)
        scalars = actions.new_tensor([[500., 0, 0, 0, 0], [1500., 0, 0, 0, 0]])[:, None]
        return delta, scalars, actions.new_tensor([[0.], [2.]])

    score, parts = hp.score_actions(SimpleNamespace(predict=predict), actions, terrain,
                                    cfg["search"], cfg["heightnet_search"])
    # Current surface .205 plus the two deltas gives .195/.175: fill .35/.15.
    spread = np.sqrt(.1**2+1e-12)-1e-6
    expected = 1000/5000+100*.25+10*(np.log(2)+np.logaddexp(0, -2))/2+100*spread
    assert float(parts["predicted_fill"][0]) == pytest.approx(.25, abs=1e-10)
    assert float(score[0]) == pytest.approx(expected, abs=1e-8)


def test_search_torch_improves_random_starts_and_verifies_distinct_in_box_actions(trained, tmp_path):
    import torch
    cfg, terrain = config(), state(config())
    options = {**cfg["heightnet_search"], "starts": 12, "steps": 10}
    cfg["heightnet_search"] = options
    model = trained[0]
    bounds = planning.unit_bounds(cfg, terrain["target"])
    initial = np.random.default_rng(4).uniform(.05, .95, (12, 4))
    with torch.no_grad():
        initial_scores = hp.score_actions(model, hp.model_actions(torch.tensor(initial, dtype=torch.float32),
            bounds, terrain, cfg), terrain, cfg["search"], options)[0].numpy()
    unit, scores, count = hp.gradient_search(model, terrain, bounds, cfg, options, 4)
    assert count == 12*11 and scores[0] < initial_scores.min()-1e-5
    chosen, _ = hp.shortlist(unit, scores, 8)
    assert len(chosen) == 8 and np.all((unit >= 0) & (unit <= 1))
    assert all(np.abs(a-b).max() > .05 for a, b in itertools.combinations(chosen, 2))
    seen = []

    class Verifier:
        config, worlds, target, output = cfg, 8, terrain["target"], tmp_path
        ledger = {"world_cycles": 0, "candidate_world_cycles": 0, "cycle_wall_seconds": 0.}
        fields = {"grid": make_grid(cfg), "initial_surface": terrain["images"][1],
                  "final_surface": terrain["terrain"]["final_surface"],
                  "footprint_weights": terrain["footprint_weights"]}

        def run(self, plans, horizon, source):
            seen.extend(plans)
            assert horizon == 1 and source == "verify_heightnet_mpc"
            self.ledger["world_cycles"] += 8
            self.ledger["candidate_world_cycles"] += 8
            self.ledger["cycle_wall_seconds"] += 2.
            # Best predicted fails; select by true cost among completed candidates.
            return [{"actions": p, "completed": i != 0, "estimated_pump_energy_j": 100.,
                     "cylinder_fill_fraction": .1/i if i else 0.} for i, p in enumerate(plans)]

    planner = Verifier()
    selected, detail = hp.decide(planner, model, 4)
    assert len(seen) == 8 and selected is detail["shortlist"][-1]
    assert planner.ledger["candidate_world_cycles"] == detail["verification_world_cycles"] == 8
    assert planner.ledger["model_plan_evaluations"] == 12*11+8
    assert planner.ledger["model_member_evaluations"] == 2*(12*11+8)
    assert planner.ledger["online_search_seconds"] > 0 and planner.ledger["newton_verification_seconds"] > 0
    assert all("predicted_score" in row and "verified_score" in row for row in detail["shortlist"])
    assert detail["ranking"]["eligible_candidates"] == list(range(1, 8))


def ranked(verified, predicted=None, completed=None):
    predicted = range(len(verified)) if predicted is None else predicted
    completed = [True]*len(verified) if completed is None else completed
    return hp.decision_ranking([{"predicted_score": p, "verified_score": v, "completed": c}
                                for p, v, c in zip(predicted, verified, completed)])


def test_gate_perfect_reversed_and_exhaustive_random_orderings():
    perfect, reversed_order = ranked([0, 1, 2, 3]), ranked([3, 2, 1, 0])
    assert perfect["best_predicted_verified_best"] and perfect["spearman"] == pytest.approx(1.)
    assert not reversed_order["best_predicted_verified_best"] and reversed_order["spearman"] == pytest.approx(-1.)
    assert hp.ranking_summary([{"ranking": perfect}])["ranks_better_than_chance"]
    assert not hp.ranking_summary([{"ranking": reversed_order}])["ranks_better_than_chance"]
    for size, expected in ((3, 2), (4, 6)):
        random = hp.ranking_summary([{"ranking": ranked(order)} for order in itertools.permutations(range(size))])
        assert random["best_predicted_verified_best"] == random["expected_by_chance"] == expected
        assert random["mean_spearman"] == pytest.approx(0.) and not random["ranks_better_than_chance"]


def test_gate_excludes_failed_and_singleton_shortlists_and_handles_ties():
    result = ranked([0, 1, 1, 3], completed=[False, True, True, True])
    assert result["eligible_candidates"] == [1, 2, 3]
    assert result["expected_by_chance"] == pytest.approx(2/3)
    constant = ranked([1, 1, 1])
    assert constant["spearman"] == 0. and constant["expected_by_chance"] == 1.
    assert not hp.ranking_summary([{"ranking": constant}])["ranks_better_than_chance"]
    singleton = ranked([1, 2], completed=[True, False])
    assert not singleton["compared"]
    assert not hp.ranking_summary([{"ranking": singleton}])["ranks_better_than_chance"]


def test_cli_routes_heightnet_compare_report_and_reexecute(tmp_path, monkeypatch):
    result = {"stop_reason": "cycle_budget", "executed_cycles": 1, "task_success": False,
              "estimated_energy_per_kg_removed_j": 1., "ledger": {}, "feasible": True, "valid_physics": True,
              "ranking_gate": {}, "pilot_gate_passed": False}
    calls = []
    monkeypatch.setattr(cylinder_planning, "run_episode", lambda *a, **kw: calls.append((a, kw)) or result)
    monkeypatch.setattr(cylinder_planning, "report", lambda path: calls.append(path) or result)
    arguments = ["cli", "compare", "--methods", "heightnet_mpc", "--config",
                 "configs/earth_hole_v2/heightnet_shallow.json", "--output", str(tmp_path)]
    for extra in (["--model-dir", str(tmp_path/"model")], ["--report-only"]):
        monkeypatch.setattr(sys, "argv", arguments+extra)
        with pytest.raises(SystemExit) as stopped:
            cli.main()
        assert stopped.value.code == 0
    assert calls[0][1]["heightnet_model"] == tmp_path/"model"
    assert calls[1] == tmp_path/"heightnet_mpc"
    run = tmp_path/"heightnet_mpc"
    (run/"decisions").mkdir(parents=True)
    (run/"episode.json").write_text("{}")
    monkeypatch.setattr(cylinder_planning, "reexecute", lambda *a: calls.append(a) or {"identical": True})
    monkeypatch.setattr(sys, "argv", ["cli", "reexecute", "--run", str(run), "--output", str(tmp_path/"recorded")])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 0 and calls[-1] == (run, tmp_path/"recorded")


@pytest.mark.parametrize("stop", ["hole_passes", "cycle_budget", "invalid_physics", "soil_not_settled", "no_verified_plan"])
def test_episode_stop_accounting_partial_report_and_reexecution(tmp_path, monkeypatch, stop):
    from newton_demo import earth_hole
    from newton_demo.earth_hole import simulate
    cfg = config()
    cfg["episode"]["maximum_cycles"] = 2
    model = tmp_path/"model"
    model.mkdir()
    (model/"ensemble.pt").write_bytes(b"test checkpoint")
    fake = SimpleNamespace(torch=SimpleNamespace(set_num_threads=lambda n: None),
                           load_ensemble=lambda *a, **kw: (SimpleNamespace(members=[None]*3), {}))
    monkeypatch.setitem(sys.modules, "newton_demo.earth_hole.heightnet", fake)
    monkeypatch.setattr(earth_hole, "heightnet", fake, raising=False)
    action = dict(zip(("yaw_rad", "end_radius_m", "run_m", "bottom_z_m"), [0., .8, .1, .2]))

    class Episode:
        def __init__(self, config, output):
            self.config, self.output, self.worlds = config, output, 8
            output.mkdir(parents=True, exist_ok=True)
            self.ledger = {"world_cycles": 0, "candidate_world_cycles": 0, "execution_world_cycles": 0}
            self.hole = {"passed": False, "cylinder_fill_fraction": 1., "removed_mass_kg": 0.}
            self.bed = np.zeros((2, 3))
            self.episode = SimpleNamespace(statics=[])

        def commit(self, action):
            self.ledger["world_cycles"] += 8
            self.ledger["execution_world_cycles"] += 8
            self.hole = dict(self.hole, passed=stop == "hole_passes", cylinder_fill_fraction=.01,
                             removed_mass_kg=self.hole["removed_mass_kg"]+1)
            self.last = {"record": {"particles": np.zeros((1, 2, 3)), "particle_mass": 1.},
                "removed": np.zeros((1, 2), bool), "references": [None],
                "movements": [{"dig": None, "rests": [None, None]}],
                "records": {"hold_references": [None], "dig": None, "rest_before": None, "rest_after": None}}
            (self.output/"planning_ledger.json").write_text(json.dumps(self.ledger))
            return {"hole": self.hole, "cylinder_fill_fraction": .01, "removed_mass_kg": 1.,
                    "estimated_pump_energy_j": 100., "cycles": [{"feasible": True,
                    "valid_physics": stop != "invalid_physics", "settled": stop != "soil_not_settled"}]}

        def finish(self):
            assert stop != "invalid_physics"
            self.final_rest = {"motion": {"estimated_pump_energy_j": 0.}, "feasible": True, "valid_physics": True}
            return self.hole, None, 0., {"positions": np.zeros((1, 2, 3)),
                                        "removed": np.zeros((1, 2), bool), "mass": 1.}

    def decide(planner, ensemble, seed):
        planner.ledger["world_cycles"] += 8
        planner.ledger["candidate_world_cycles"] += 8
        planner.ledger["model_plan_evaluations"] += 24
        ranking = ranked([1, 2, 3], completed=[stop != "no_verified_plan"]*3)
        return (None if stop == "no_verified_plan" else {"actions": [action]}), {"ranking": ranking}

    monkeypatch.setattr(planning, "Planner", Episode)
    monkeypatch.setattr(hp, "decide", decide)
    run = tmp_path/"episode"
    result = cylinder_planning.run_episode(cfg, run, heightnet_model=model)
    cycles = 2 if stop == "cycle_budget" else int(stop != "no_verified_plan")
    decisions = max(1, cycles)
    assert result["method"] == "heightnet_mpc" and result["stop_reason"] == stop
    assert result["executed_cycles"] == cycles and result["ledger"]["world_cycles"] == (cycles+decisions)*8
    assert result["ledger"]["model_plan_evaluations"] == decisions*24
    assert result["task_success"] == (stop == "hole_passes")
    assert result["ranking_gate"]["ranks_better_than_chance"] == result["pilot_gate_passed"] == (stop != "no_verified_plan")
    (run/"terminal.json").unlink()
    partial = cylinder_planning.report(run)
    assert not partial["complete"] and not partial["pilot_gate_passed"]
    recordings = []
    monkeypatch.setattr(planning, "pool_high", lambda p: None)
    monkeypatch.setattr(simulate, "save_cycle", lambda *a, **kw: recordings.append(a[1]))
    replay = cylinder_planning.reexecute(run, tmp_path/"recorded")
    assert replay["identical"] and replay["ledger"]["world_cycles"] == cycles*8
    assert len(recordings) == cycles*3


def test_parked_cpu_episode_torch_happy_path(trained, tmp_path, monkeypatch):
    from newton_demo.earth_hole import episode, removal
    # Same test-only CUDA assertion bypass used by the other v2 CPU MPM tests.
    source = textwrap.dedent(inspect.getsource(episode.Episode.make_soil_buffers))
    needle = 'assert self.device.is_cuda, "Coupled MPM uses CUDA"'
    assert needle in source
    namespace = dict(vars(episode))
    exec(compile(source.replace(needle, "pass"), episode.__file__, "exec"), namespace)
    monkeypatch.setattr(episode.Episode, "make_soil_buffers", namespace["make_soil_buffers"])
    cfg = load_config("configs/earth_hole_v2/heightnet_shallow.json", {
        "simulation": {"device": "cpu", "world_count": 2, "cuda_graph": False, "particle_spacing_m": .08,
                       "grid_spacing_m": .16, "cells_per_world": 4096, "settle_s": .02, "mpm_iterations": 10},
        "episode": {"maximum_cycles": 1, "final_settle_s": .05},
        "heightnet_search": {"starts": 2, "steps": 1, "shortlist": 2}})
    park = cfg["motion"]["park_pose"]
    reference = motion.build([{"name": "hold", "duration_s": .05, "points": [park, park]}], cfg)
    monkeypatch.setattr(cylinder_planning, "stroke", lambda action, *a: (reference, action))
    monkeypatch.setattr(cylinder_planning, "dig_step", lambda e, r, m: removal.dig_step(e, r, m, rest_s=.05))
    result = cylinder_planning.run_episode(cfg, tmp_path, heightnet_model=trained[1])
    assert result["complete"] and result["ledger"]["candidate_world_cycles"] == 2
    if result["stop_reason"] == "no_verified_plan":
        notes = [{k: row["cycles"][0][k] for k in ("feasible", "valid_physics", "settled")}
                 for row in result["decisions"][0]["shortlist"]]
        pytest.skip(f"Coarse parked CPU MPM did not yield a feasible, valid, settled candidate: {notes}")
    assert result["executed_cycles"] == 1 and result["ledger"]["execution_world_cycles"] == 2
    assert result["valid_physics"] and result["feasible"]
