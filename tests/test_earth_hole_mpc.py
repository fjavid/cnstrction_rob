"""Batch 11: the receding-horizon loop, checked with a planner stub that has a known answer.

The stub's hole is one number, the remaining volume. A stroke removes more the longer its run and
pushes soil outside the spoil zone the farther its yaw is from the hole direction. Plans whose lip
is in the lower quarter of its range fail. Every plan starts from the stub's current decision state.
"""

import types

import numpy as np
import pytest

from newton_demo.common import ROOT
from newton_demo.earth_hole import dig, mpc, planning
from newton_demo.earth_hole.config import load_config


def make_stub(config, fail_everything=False):
    from newton_demo.earth_hole.target import make_target
    target = make_target(config, config["site"]["floor_z_m"]+config["site"]["bed_height_m"])
    bounds = planning.unit_bounds(config, target)
    required = .007

    def outcome(missing, misplaced, actions):
        for action in actions:
            unit = (np.array([action[key] for key in dig.ACTION])-bounds[:, 0])/np.diff(bounds, axis=1)[:, 0]
            missing = max(0., missing-.003*unit[2])
            misplaced += 2*abs(unit[0]-.5)
            failed = fail_everything or bool(unit[3] < .25)
        return missing, misplaced, not failed

    class Stub:
        worlds = 8

        def __init__(self, config_, output):
            self.config, self.target = config, target
            self.missing, self.misplaced = required, 0.
            self.ledger = {"world_cycles": 0}
            self.transitions, self.carried, self.bed = [], None, np.zeros((4, 3))
            self.episode = types.SimpleNamespace(device="cpu", statics=[])
            self.starts = []                     # decision state each planning batch started from
            self.hole = self.measure(self.missing, self.misplaced)
            self.fields = None

        def measure(self, missing, misplaced):
            passes = bool(missing <= .1*required and misplaced <= .1*11.)
            return {"missing_volume_m3": missing, "over_excavation_volume_m3": 0., "required_volume_m3": required, "required_mass_kg": 11.,
                    "spoil_net_gain_kg": 0., "other_ground_net_gain_kg": 0., "required_origin_in_ring_kg": 0., "bottom_coverage_fraction": 1.,
                    "bottom_error_mean_m": 0., "compaction_volume_m3": 0., "geometry_disposal_success": passes,
                    "failure_reasons": [] if passes else ["remaining_required_material"],
                    "limits": {"material_outside_spoil_zone": {"value": misplaced}}}

        def run(self, plans, horizon=None, source="plan"):
            self.starts.append(self.missing)
            self.ledger["world_cycles"] += self.worlds*len(plans[0])
            rows = []
            for plan in plans:
                missing, misplaced, completed = outcome(self.missing, self.misplaced, plan)
                missing, misplaced = float(missing), float(misplaced)
                row = {**self.measure(missing, misplaced), "material_outside_spoil_zone_kg": misplaced,
                       "estimated_pump_energy_j": 4000.*len(plan), "completed": completed, "actions": plan}
                row["merit"] = planning.merit(row, config["search"])
                rows.append(row)
            return rows

        def commit(self, action):
            self.last = {"record": None, "references": [None]}
            row, = self.run([[action]])
            self.missing, self.misplaced = row["missing_volume_m3"], row["material_outside_spoil_zone_kg"]
            self.hole = self.measure(self.missing, self.misplaced)
            return row

        def finish(self):
            held = {"positions": np.zeros((1, 4, 3)), "velocities": np.zeros((1, 4, 3)), "mass": 1.}
            return self.hole, None, 0., held

    return Stub


def test_mpc_replans_from_each_executed_state_and_stops_when_the_hole_passes(tmp_path, monkeypatch):
    config = load_config(ROOT/"configs/earth_hole/search_pilot.json", {"search": {"generations": 4, "elite_count": 3}})
    monkeypatch.setattr(planning, "Planner", make_stub(config))
    monkeypatch.setattr("newton_demo.earth_hole.simulate.plot_terrain", lambda *a, **k: None)
    result = mpc.run_mpc(config, tmp_path, "cem_mpc", seed=0)
    assert result["stop_reason"] == "hole_passes" and result["task_success"]
    assert 3 <= result["executed_cycles"] < config["episode"]["maximum_cycles"]
    decisions = result["decisions"]
    for decision in decisions:
        assert decision["executed_action"] == {key: decision["plan"][0][key] for key in dig.ACTION}   # first cycle only
        assert decision["newton_world_cycles_planning"] > 0 and decision["latency_seconds"] >= 0
    missing = [d["executed"]["missing_volume_m3"] for d in decisions]
    assert all(b < a for a, b in zip(missing, missing[1:]))
    assert (tmp_path/"mpc.json").exists() and (tmp_path/"final_state.npz").exists()


def test_reexecute_repeats_the_executed_actions_exactly_and_under_an_override(tmp_path, monkeypatch):
    import json
    from newton_demo.common import write_json
    from newton_demo.earth_hole import study
    config = load_config(ROOT/"configs/earth_hole/search_pilot.json", {"search": {"generations": 2}})
    monkeypatch.setattr(planning, "Planner", make_stub(config))
    monkeypatch.setattr("newton_demo.earth_hole.simulate.plot_terrain", lambda *a, **k: None)
    saved = []
    monkeypatch.setattr("newton_demo.earth_hole.simulate.save_cycle", lambda output, name, *a, **k: saved.append(name))
    monkeypatch.setattr("newton_demo.earth_hole.episode.cycle_metrics", lambda *a, **k: {})
    for name in ("run", "again", "finer"):                                  # the real Planner makes its output folder
        (tmp_path/name).mkdir()
    original = mpc.run_mpc(config, tmp_path/"run", "cem_mpc", seed=0)
    write_json(tmp_path/"run/config.json", config)
    again = mpc.reexecute(tmp_path/"run", tmp_path/"again")
    assert again["identical"] and again["task_success"] == original["task_success"]
    assert saved == [f"cycle_{i+1:02d}" for i in range(original["executed_cycles"])]     # one folder per executed cycle
    finer = mpc.reexecute(tmp_path/"run", tmp_path/"finer", {"simulation": {"world_count": 1}})
    assert finer["identical"] is None and len(saved) == original["executed_cycles"]       # no cycle folders under an override
    row = study.refined_row(tmp_path/"finer/reexecution.json")
    assert row["refined_final_score"] == study.final_score(original["final_hole"], original["final_material_outside_spoil_zone_kg"])
    assert json.loads((tmp_path/"finer/reexecution.json").read_text())["override"] == {"simulation": {"world_count": 1}}


def test_mpc_stops_with_a_reason_when_no_plan_completes(tmp_path, monkeypatch):
    config = load_config(ROOT/"configs/earth_hole/search_pilot.json", {"search": {"generations": 2}})
    monkeypatch.setattr(planning, "Planner", make_stub(config, fail_everything=True))
    monkeypatch.setattr("newton_demo.earth_hole.simulate.plot_terrain", lambda *a, **k: None)
    result = mpc.run_mpc(config, tmp_path, "cem_mpc", seed=0)
    assert result["stop_reason"] == "no_verified_plan" and result["executed_cycles"] == 0 and not result["task_success"]


def episode_json(hole, **fields):
    """A minimal mpc.json for the study report: two executed cycles, the second off the first decision's plan."""
    first, second = {"yaw_rad": 0., "end_radius_m": .9, "run_m": .2, "bottom_z_m": -.05}, {"yaw_rad": .1, "end_radius_m": .9, "run_m": .2, "bottom_z_m": -.05}
    executed = {"missing_volume_m3": hole["missing_volume_m3"], "material_outside_spoil_zone_kg": 1.}
    # Decision 0 verified two gradient plans (the best predicted verified worse) and one same-model CEM plan that failed.
    detail = {"predicted_merit": [.8, .9], "verified_merit": [.95, .85],
              "surrogate_cem_same_model": {"predicted": [.9], "verified_merit": [planning.FAILED+.9]}}
    decisions = [{"decision": 0, "plan": [first, dict(second, yaw_rad=.0)], "executed_action": first, "executed": executed, "detail": detail},
                 {"decision": 1, "plan": [second], "executed_action": second, "executed": executed}]
    limits = {"material_outside_spoil_zone": {"limit": 1.1}, "remaining_required_material": {"limit": .1*hole["required_volume_m3"]}}
    return {"final_hole": hole, "decisions": decisions, "final_limits": limits, "stop_reason": "cycle_budget", "task_success": False,
            "feasible": True, "executed_cycles": 2, "final_material_outside_spoil_zone_kg": 3., "estimated_pump_energy_j": 4e4,
            "decision_latency_seconds": [1., 2.], "ledger": {"world_cycles": 8, "end_to_end_seconds": 9.},
            "source_sha256": {"study.py": "1"}, **fields}


def write_episode(path, result):
    """mpc.json and the config.json beside it, from which the study reads the action ranges."""
    import json
    from newton_demo.common import write_json
    path.write_text(json.dumps(result))
    write_json(path.parent/"config.json", load_config(ROOT/"configs/earth_hole/mpc_pilot.json"))


def test_study_manifest_pairs_scenes_across_methods_and_counts_missing_episodes_as_failures(tmp_path):
    import json
    from newton_demo.common import write_json
    from newton_demo.earth_hole import study
    plan = {"families": [{"name": "round", "config": "configs/earth_hole/mpc_pilot.json"}], "scene_seeds": [42, 1],
            "methods": ["heuristic_episode", "cem_mpc"], "optimizer_seed": 0, "order_seed": 3}
    cases = study.manifest(plan)
    assert len(cases) == 4 and {(c["scene_seed"], c["method"]) for c in cases} == {(s, m) for s in (42, 1) for m in plan["methods"]}
    assert all(c["override"]["simulation"]["seed"] == c["scene_seed"] for c in cases)
    write_json(tmp_path/"manifest.json", {"study": plan, "cases": cases})
    hole = {"missing_volume_m3": .001, "required_volume_m3": .01, "over_excavation_volume_m3": 0., "spoil_net_gain_kg": 9.,
            "required_mass_kg": 11., "bottom_coverage_fraction": .8, "failure_reasons": ["x"]}
    for case, missing in [(c, .001 if c["method"] == "heuristic_episode" else .0005) for c in cases if c["scene_seed"] == 42] + \
                         [(c, .002) for c in cases if c["scene_seed"] == 1 and c["method"] == "heuristic_episode"]:
        path = study.result_path(tmp_path, case)
        path.parent.mkdir(parents=True)
        odd = (case["scene_seed"], case["method"]) == (42, "cem_mpc")             # ran after an edit to study.py
        write_episode(path, episode_json(dict(hole, missing_volume_m3=missing), source_sha256={"study.py": "2" if odd else "1"}))
    result = study.report(tmp_path)
    assert not result["complete"] and result["summary"]["cem_mpc"]["planned"] == 2 and result["summary"]["cem_mpc"]["with_result"] == 1
    assert result["paired_against_reference"]["cem_mpc"]["missing_fraction"]["scenes"] == 1
    assert abs(result["paired_against_reference"]["cem_mpc"]["missing_fraction"]["mean_difference"]+.05) < 1e-12
    low, high = study.wilson(0, 2)
    assert low == 0 and 0 < high < 1
    # The second executed action differs from the first decision's planned second cycle by 0.1 rad of yaw.
    # The yaw search range is 0.4 rad wide, so 0.1 rad is a quarter of it.
    replanning = result["summary"]["heuristic_episode"]["replanning"]
    assert replanning["decisions_compared"] == 2 and replanning["changed_by_more_than_5_percent_of_range"] == 2
    assert abs(replanning["median_absolute_change"]["yaw_rad"]-.1) < 1e-12 and replanning["median_absolute_change"]["run_m"] == 0
    assert abs(replanning["median_fraction_of_range"]["yaw_rad"]-.25) < 1e-12
    prediction = result["summary"]["heuristic_episode"]["prediction"]
    assert prediction["gradient"]["plans"] == 4 and prediction["gradient"]["completed"] == 4
    assert abs(prediction["gradient"]["mean_verified_minus_predicted"]-.05) < 1e-12
    assert prediction["gradient"]["shortlists_compared"] == 2 and prediction["gradient"]["best_predicted_verified_best"] == 0
    assert prediction["gradient"]["expected_by_chance"] == 1.                # two plans per shortlist
    assert prediction["gradient"]["mean_verified_minus_predicted_by_rank"] == pytest.approx({0: .15, 1: -.05})
    # The same-model CEM's only plan failed: no shortlist to rank, no win counted.
    assert prediction["model CEM"]["completed"] == 0 and prediction["model CEM"]["mean_verified_minus_predicted"] is None
    assert prediction["model CEM"]["shortlists_compared"] == 0 and prediction["model CEM"]["best_predicted_verified_best"] == 0
    finished = [(c["scene_seed"], c["method"]) for c in cases if study.result_path(tmp_path, c).exists()]
    expected = {(42, "cem_mpc")} if finished[0] != (42, "cem_mpc") else set(finished[1:])
    changes = result["source_changes_against_first_episode"]
    assert {(c["scene_seed"], c["method"]) for c in changes} == expected and all(c["files"] == ["study.py"] for c in changes)
    assert all("sources" not in row for row in result["rows"]) and (tmp_path/"study_prediction.png").exists()
    assert all(row["progress"]["missing_fraction"] == [row["missing_fraction"]]*2 for row in result["rows"] if "progress" in row)
    assert (tmp_path/"study_progress.png").exists()


def test_mpc_shortens_the_horizon_at_the_cycle_budget_and_restores_it(tmp_path, monkeypatch):
    import json
    config = load_config(ROOT/"configs/earth_hole/search_pilot.json", {"search": {"generations": 2, "elite_count": 2},
                                                                        "episode": {"maximum_cycles": 3}})
    monkeypatch.setattr(planning, "Planner", make_stub(config))
    monkeypatch.setattr("newton_demo.earth_hole.simulate.plot_terrain", lambda *a, **k: None)
    result = mpc.run_mpc(config, tmp_path, "cem_mpc", seed=0)
    assert [d["horizon_cycles"] for d in result["decisions"]] == [2, 2, 1]
    assert [len(d["plan"]) for d in result["decisions"]] == [2, 2, 1]
    assert config["search"]["horizon_cycles"] == 2 and json.loads((tmp_path/"config.json").read_text())["search"]["horizon_cycles"] == 2


def test_study_costs_count_successes_only_and_pair_scenes_where_both_succeeded(tmp_path):
    import json
    from newton_demo.common import write_json
    from newton_demo.earth_hole import study
    plan = {"families": [{"name": "round", "config": "configs/earth_hole/mpc_pilot.json"}], "scene_seeds": [1, 2, 3],
            "methods": ["heuristic_episode", "cem_mpc"], "optimizer_seed": 0, "order_seed": 3}
    cases = study.manifest(plan)
    write_json(tmp_path/"manifest.json", {"study": plan, "cases": cases})
    # (success, energy): a method that fails early uses little energy and must not look cheap for it.
    outcome = {("heuristic_episode", 1): (True, 4e4), ("heuristic_episode", 2): (True, 5e4), ("heuristic_episode", 3): (False, 1e3),
               ("cem_mpc", 1): (True, 3e4), ("cem_mpc", 2): (False, 1e2), ("cem_mpc", 3): (True, 2e4)}
    hole = {"missing_volume_m3": .001, "required_volume_m3": .01, "over_excavation_volume_m3": 0., "spoil_net_gain_kg": 9.,
            "required_mass_kg": 11., "bottom_coverage_fraction": .8, "failure_reasons": []}
    for case in cases:
        success, energy = outcome[(case["method"], case["scene_seed"])]
        path = study.result_path(tmp_path, case)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_episode(path, episode_json(hole, task_success=success, estimated_pump_energy_j=energy,
                                         ledger={"world_cycles": 8, "end_to_end_seconds": energy/1e3}))
    # Scene 1, the only scene where both succeeded: the heuristic ran before machines were recorded, CEM-MPC on a cluster.
    with open(tmp_path/"ledger.jsonl", "w") as ledger:
        for case in cases:
            if case["scene_seed"] == 1:
                where = {"cluster": "narval", "host": "ng1"} if case["method"] == "cem_mpc" else {}
                ledger.write(json.dumps({**case, "exit_code": 0, "wall_seconds": 1., **where})+"\n")
    result = study.report(tmp_path)
    assert result["summary"]["cem_mpc"]["end_to_end_seconds_median_successes_by_machine"] == {"narval": 30., None: 20.}
    assert result["paired_against_reference"]["cem_mpc"]["end_to_end_seconds"]["scenes"] == 0     # never across machines
    assert result["summary"]["cem_mpc"]["estimated_pump_energy_j_median_successes"] == 2.5e4
    assert result["summary"]["heuristic_episode"]["estimated_pump_energy_j_median_successes"] == 4.5e4
    paired = result["paired_against_reference"]["cem_mpc"]
    assert paired["estimated_pump_energy_j"]["scenes"] == 1 and paired["estimated_pump_energy_j"]["mean_difference"] == -1e4
    assert paired["missing_fraction"]["scenes"] == 3


def test_study_reports_when_finer_numerics_reverse_the_order_of_methods(tmp_path):
    import json
    from newton_demo.common import write_json
    from newton_demo.earth_hole import study
    plan = {"families": [{"name": "round", "config": "configs/earth_hole/mpc_pilot.json"}], "scene_seeds": [1],
            "methods": ["heuristic_episode", "cem_mpc"], "optimizer_seed": 0, "order_seed": 3}
    cases = study.manifest(plan)
    write_json(tmp_path/"manifest.json", {"study": plan, "cases": cases})
    base = {"required_volume_m3": .01, "required_mass_kg": 10., "over_excavation_volume_m3": 0., "spoil_net_gain_kg": 9.,
            "bottom_coverage_fraction": .8, "failure_reasons": []}
    nominal, finer = {"heuristic_episode": .001, "cem_mpc": .002}, {"heuristic_episode": .003, "cem_mpc": .001}
    for case in cases:
        path = study.result_path(tmp_path, case)
        path.parent.mkdir(parents=True)
        write_episode(path, episode_json(dict(base, missing_volume_m3=nominal[case["method"]]), final_material_outside_spoil_zone_kg=1.))
        refined = study.refined_path(tmp_path, case)
        refined.parent.mkdir(parents=True)
        refined.write_text(json.dumps({"final_hole": dict(base, missing_volume_m3=finer[case["method"]]), "task_success": False,
                                       "feasible": True, "final_material_outside_spoil_zone_kg": 1.}))
    result = study.report(tmp_path)
    entry, = result["refined"]["ranking_by_scene"]
    assert entry["nominal_order"] == ["heuristic_episode", "cem_mpc"] and entry["refined_order"] == ["cem_mpc", "heuristic_episode"]
    assert result["refined"]["scenes_with_changed_order"] == 1 and result["refined"]["episodes"] == 2


def test_study_workers_share_episodes_by_claims_and_wait_for_each_others_episodes(tmp_path, monkeypatch):
    import json
    from newton_demo.common import write_json
    from newton_demo.earth_hole import study
    plan = {"families": [{"name": "round", "config": "configs/earth_hole/mpc_pilot.json"}], "scene_seeds": [42],
            "methods": ["heuristic_episode", "cem_mpc"], "optimizer_seed": 0, "order_seed": 3, "refined_override": {}}
    write_json(tmp_path/"study.json", plan)
    hole = {"missing_volume_m3": .001, "required_volume_m3": .01, "over_excavation_volume_m3": 0., "spoil_net_gain_kg": 9.,
            "required_mass_kg": 11., "bottom_coverage_fraction": .8, "failure_reasons": ["x"]}
    ran = []

    def call(command, **kwargs):                      # the episode and re-execution processes, without physics
        output = Path(command[command.index("--output")+1])
        if "compare" in command:
            (output/command[command.index("--methods")+1]).mkdir(parents=True)
            write_episode(output/command[command.index("--methods")+1]/"mpc.json", episode_json(hole))
        else:
            output.mkdir()
            (output/"reexecution.json").write_text(json.dumps({"final_hole": hole, "task_success": False, "feasible": True,
                                                               "final_material_outside_spoil_zone_kg": 1.}))
        ran.append((command[3], output.name))
        return 0

    from pathlib import Path
    monkeypatch.setattr(study.subprocess, "call", call)
    cases = study.manifest(plan)
    other = cases[0]                                  # another worker holds the first episode and is still running it
    (tmp_path/other["folder"]).mkdir(parents=True)
    assert study.claim(tmp_path/other["folder"]/f"{other['method']}.claim")
    assert study.run_study(tmp_path/"study.json", tmp_path, worker=True) is None
    assert ran == [("compare", "scene_42")] and not study.result_path(tmp_path, other).exists()
    entry, = study.read_ledger(tmp_path).values()
    assert entry["method"] == cases[1]["method"] and entry["host"] and "slurm_job_id" in entry
    assert study.run_study(tmp_path/"study.json", tmp_path, worker=True) is None and len(ran) == 1   # nothing left to take

    def other_worker_finishes(seconds):               # the other worker finishes its episode while this one waits
        call(["python", "-m", "cli", "compare", "--methods", other["method"], "--output", str(tmp_path/other["folder"])])
        with open(tmp_path/"ledger.jsonl", "a") as ledger:
            ledger.write(json.dumps({**other, "exit_code": 0, "wall_seconds": 1.})+"\n")

    monkeypatch.setattr(study.time, "sleep", other_worker_finishes)
    study.run_refined(tmp_path, {}, worker=True)
    refined = [name for command, name in ran if command == "reexecute"]
    assert refined == [f"{cases[1]['method']}_refined", f"{other['method']}_refined"]
    result = study.report(tmp_path)                   # the plain run after the workers: every episode, hosts kept apart
    here = study.where()["cluster"] or study.where()["host"]
    assert result["complete"] and {row["machine"] for row in result["rows"]} == {here, "not recorded"}
    latency = result["summary"]["cem_mpc"]["decision_latency_s_median_by_machine"]
    assert set(latency) <= {here, "not recorded"} and "decision_latency_s_median" not in result["summary"]["cem_mpc"]
