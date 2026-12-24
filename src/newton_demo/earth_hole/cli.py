"""Commands for the hole-excavation study. Earlier tasks keep their own commands."""

import argparse
import json
import sys
from pathlib import Path

from .config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "diagnose", "simulate", "replay", "sweep", "compare", "collect", "train", "benchmark", "reexecute", "study"])
    parser.add_argument("--check", choices=["target", "cylinder", "contact", "pilot", "numerics", "soils", "strokes", "continuation", "episodes", "surrogate", "artifacts", "removal", "lip", "collection", "heightnet"], default="target")
    parser.add_argument("--stage", choices=["reproduce", "variability", "repair", "sweep", "scenes", "leak", "geometry", "depth", "qualify", "watertight"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cycle", help="Comma-separated cycle names; validate --check continuation: removed runs the removal case")
    parser.add_argument("--method", choices=["cycles", "heuristic"], default="cycles", help="simulate: run the configured cycles, or dig the target with the stroke heuristic")
    parser.add_argument("--methods", default="heuristic,cem_open", help="compare: comma-separated methods")
    parser.add_argument("--seed", type=int, default=0, help="compare: search seed (the scene seed is simulation.seed); collect: action seed; train: split and initialization seed")
    parser.add_argument("--runs", type=int, default=4, help="collect: restored-bed runs, each one transition per world and cycle")
    parser.add_argument("--dataset", type=Path, action="append", help="train or validate --check collection/heightnet: transitions.npz files (repeatable)")
    parser.add_argument("--model", choices=["surrogate", "heightnet"], default="surrogate", help="train: first-study MLP or cylinder height model")
    parser.add_argument("--model-dir", type=Path, help="compare --methods heightnet_mpc: folder containing ensemble.pt")
    parser.add_argument("--device", default="cpu", help="heightnet: torch device")
    parser.add_argument("--epochs", type=int, default=80, help="heightnet: maximum epochs per member")
    parser.add_argument("--worlds", default="1,4,8,16,32", help="benchmark: world counts")
    parser.add_argument("--repeats", type=int, default=3, help="benchmark: fresh processes per world count")
    parser.add_argument("--report-only", action="store_true", help="study: rebuild the tables from finished episodes")
    parser.add_argument("--refined", action="store_true", help="study: re-execute every finished episode under the study's refined_override")
    parser.add_argument("--worker", action="store_true", help="study: one of several processes sharing --output (one per GPU); "
                        "take tasks by claim files, wait for others' episodes before their refined runs; build the report afterwards "
                        "with --report-only (a plain study run restarts unfinished episodes)")
    parser.add_argument("--override", type=json.loads, help="JSON object merged over the configuration, for pilots")
    parser.add_argument("--run", type=Path, help="Directory of a saved cycle, for replay")
    parser.add_argument("--document", type=Path, default=Path("earth_hole_report.md"), help="validate --check artifacts: the report to check")
    parser.add_argument("--viewer", choices=["gl"], default="gl")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.command == "validate" and args.check == "collection":
        from .cylinder_collection import check_collection
        assert args.dataset, "validate --check collection needs at least one --dataset"
        result = check_collection(args.dataset, args.seed)
        if args.output is not None:
            from newton_demo.common import write_json
            write_json(args.output/"collection_check.json", result)
        print(json.dumps(result, indent=2))
        return
    if args.command == "replay":
        from .recording import record_episode, replay
        assert args.run is not None, "replay requires --run"
        if (args.run/"trajectory.npz").exists():
            print(json.dumps(replay(args.run, args.output, args.record), indent=2))
        else:       # an episode folder: every saved cycle in order, joined into one video
            result = record_episode(args.run, args.output)
            print(json.dumps({key: result[key] for key in ("cycles", "frames", "decoded_frames", "video")}, indent=2))
        return
    assert args.output is not None, "--output is required"
    if (args.command == "train" and args.model == "heightnet") or (args.command == "validate" and args.check == "heightnet"):
        from . import heightnet
        assert args.dataset, "heightnet needs at least one --dataset"
        if args.command == "train":
            result = heightnet.train(args.dataset, args.output, seed=args.seed, epochs=args.epochs, device=args.device)
            print(json.dumps({k: result[k] for k in ("training_seconds", "parameters_per_member", "metrics", "gradient_check")}, indent=2))
        else:
            result = heightnet.check(args.dataset, args.output, seed=args.seed, epochs=args.epochs, device=args.device)
            print(json.dumps({k: result[k] for k in ("accepted", "conclusion", "test", "gradient_check")}, indent=2))
        return
    if args.command == "sweep":
        # Batch 6 runs; `validate` with the same --check reads them.
        if args.check in ("numerics", "continuation"):
            from importlib import import_module
            import_module(f"newton_demo.earth_hole.{args.check}").run_cases(args.output, args.cycle.split(",") if args.cycle else None)
        else:
            assert args.check == "soils", "sweep runs --check numerics, continuation or soils"
            from .soils import benchmarks
            benchmarks(load_config(args.config, args.override), args.output)
        return
    if args.command == "diagnose":
        from . import contact
        assert args.stage, "diagnose needs --stage"
        getattr(contact, args.stage)(args.output)
        return
    if args.command == "study":
        from .study import report, run_refined, run_study
        if args.refined:
            run_refined(args.output, json.loads((args.output/"manifest.json").read_text())["study"]["refined_override"], args.worker)
            if args.worker:
                return
        result = report(args.output) if args.report_only or args.refined else run_study(args.config, args.output, args.worker)
        if result is None:
            return
        print(json.dumps({key: result[key] for key in ("complete", "planned_episodes", "episodes_with_result", "summary")}, indent=2))
        return
    if args.command == "reexecute":
        if args.run is not None and (args.run/"episode.json").exists() and (args.run/"decisions").exists():
            from .cylinder_planning import reexecute
            assert args.override is None, "Cylinder recording re-execution uses the original settings"
            result = reexecute(args.run, args.output)
            print(json.dumps(result, indent=2))
            sys.exit(0 if result["identical"] else 1)
        from .mpc import reexecute
        assert args.run is not None, "reexecute requires --run (an episode folder with mpc.json)"
        result = reexecute(args.run, args.output, args.override)
        print(json.dumps({key: result[key] for key in ("identical", "final_hole_absolute_difference", "task_success",
                                                         "original_task_success")}, indent=2))
        return
    if args.command == "benchmark":
        from .benchmark import benchmark
        counts = tuple(int(n) for n in args.worlds.split(","))
        result = benchmark(args.output, counts, args.repeats, config_path=args.config, overrides=args.override)
        print(json.dumps(result["table"], indent=2))
        return
    if args.command == "train":
        from .surrogate import train
        assert args.dataset, "train needs at least one --dataset"
        report = train(args.dataset, args.output, seed=args.seed)
        print(json.dumps({"test": report["metrics"].get("test"), "gradient_check": report["gradient_check"]}, indent=2, default=str))
        return
    config = load_config(args.config, args.override)
    if args.command == "collect":
        from .planning import collect
        result = collect(config, args.output, args.runs, args.seed)
        print(json.dumps({key: result[key] for key in ("transitions", "worlds")}, indent=2))
        return
    if args.command == "compare":
        if "cylinder_fill_fraction" in config["tolerances"]:
            from .cylinder_planning import report, run_episode
            assert args.methods in ("cem_mpc", "heightnet_mpc"), "Cylinder comparison supports cem_mpc or heightnet_mpc"
            if args.report_only:
                result = report(args.output/args.methods)
            elif args.methods == "heightnet_mpc":
                assert args.model_dir is not None, "heightnet_mpc requires --model-dir DIR"
                result = run_episode(config, args.output/args.methods, args.seed, heightnet_model=args.model_dir)
            else:
                result = run_episode(config, args.output/"cem_mpc", args.seed)
            print(json.dumps({key: result[key] for key in ("stop_reason", "executed_cycles", "task_success",
                             "estimated_energy_per_kg_removed_j", "ledger")}, indent=2))
            if args.methods == "heightnet_mpc":
                print(json.dumps({key: result[key] for key in ("ranking_gate", "pilot_gate_passed")}, indent=2))
            sys.exit(0 if result["feasible"] and result["valid_physics"] else 1)
        from .planning import compare
        methods = args.methods.split(",")
        episodes = {"heuristic_episode": "heuristic", "cem_mpc": "cem_mpc", "surrogate_mpc": "surrogate_mpc"}
        open_loop = [m for m in methods if m not in episodes]
        if open_loop:
            result = compare(config, args.output, open_loop, args.seed)
            print(json.dumps({name: {key: (entry.get(key) if isinstance(entry, dict) else None) for key in ("merit", "completed")}
                              for name, entry in result["methods"].items()}, indent=2))
        for method in [m for m in methods if m in episodes]:
            from newton_demo.common import ROOT
            from .mpc import run_mpc
            options = config.get("surrogate_search")
            result = run_mpc(config, args.output/method, episodes[method], args.seed, options,
                             ROOT/options["ensemble"] if options else None)
            print(json.dumps({key: result[key] for key in ("method", "stop_reason", "executed_cycles", "final_hole")}, indent=2, default=str))
        return
    if args.command == "simulate":
        from .simulate import simulate_air, simulate_soil
        names = args.cycle.split(",") if args.cycle else None
        if args.method == "heuristic":
            if "cylinder_fill_fraction" in config["tolerances"]:
                from .cylinder_episode import run_episode
                summary = run_episode(config, args.output)
                print(json.dumps({key: summary[key] for key in ("stop_reason", "cycles_run", "task_success",
                    "estimated_pump_energy_j", "estimated_energy_per_kg_removed_j")}, indent=2))
                sys.exit(0 if summary["feasible"] and summary["valid_physics"] else 1)
            from .simulate import simulate_heuristic
            summary = simulate_heuristic(config, args.output)
            print(json.dumps({"stop_reason": summary["stop_reason"], "cycles_run": summary["cycles_run"], "feasible": summary["feasible"],
                "task_success": summary["task_success"], "hole_failures": summary["final_hole"]["failure_reasons"],
                "estimated_pump_energy_j": summary["estimated_pump_energy_j"], "cycle_wall_seconds": summary["cycle_wall_seconds"]}, indent=2))
            return
        if "soil" in config:
            summary = simulate_soil(config, args.output, names)
            print(json.dumps({"cycles": [{"cycle": row["cycle"], "valid_physics": row["valid_physics"],
                "feasible": row["feasible"], "task_success": row["task_success"],
                "invalid_reasons": row["soil_checks"]["invalid_reasons"], "motion_failures": row["motion"]["failure_reasons"],
                "hole_failures": row["hole"]["failure_reasons"], "wall_seconds": row["wall_seconds"]}
                for row in summary["cycles"]]}, indent=2))
            return
        summary = simulate_air(config, args.output, names)
        print(json.dumps({"cycles": [{key: row[key] for key in ["cycle", "feasible", "failure_reasons",
            "maximum_tracking_error_m", "estimated_pump_energy_j", "wall_seconds"]} for row in summary["cycles"]]}, indent=2))
        return
    if args.check == "cylinder":
        from .cylinder_check import validate_cylinder
        result = validate_cylinder(config, args.output)
    elif args.check == "contact":
        from .contact_report import validate_contact
        result = validate_contact(args.output)
    elif args.check == "numerics":
        from .numerics import validate_numerics
        result = validate_numerics(args.output)
    elif args.check == "soils":
        from .soils import validate_soils
        result = validate_soils(args.output)
    elif args.check == "continuation":
        from .continuation import validate_continuation, validate_removed
        result = validate_removed(config, args.output) if args.cycle == "removed" else validate_continuation(args.output)
    elif args.check == "episodes":
        from .pilot_report import episodes
        result = episodes(args.output)
    elif args.check == "strokes":
        from .pilot_report import stroke_pilots
        result = stroke_pilots(args.output)
    elif args.check == "surrogate":
        from .surrogate import check
        result = check(args.output)     # the training folder: reads ensemble.pt, writes checks.json there
    elif args.check == "artifacts":
        from .artifacts import check_artifacts
        result = check_artifacts(args.document, args.output)
    elif args.check == "pilot":
        from .pilot_report import validate_pilot
        result = validate_pilot(args.output)
    elif args.check == "removal":
        from .removal import check_removal
        result = check_removal(config, args.output)     # runs on the GPU: two worlds, two strokes each
    elif args.check == "lip":
        from .lip_pilot import lip_pilot
        result = lip_pilot(config, args.output)
    else:
        from .validation import validate_target
        result = validate_target(config, args.output)
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, indent=2))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
