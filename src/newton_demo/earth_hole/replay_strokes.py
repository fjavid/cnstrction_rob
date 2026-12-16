"""Paired, approximate restarts of saved deep strokes, without choosing new actions."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import dig, motion
from .episode import Episode
from .removal import dig_step, rest, settled_surfaces

CYCLES = (6, 12, 51, 60)
MODES = ("pd_fixed_time", "flow_elastic_time")
RESTART_NOTE = ("Approximate restart: saved particle positions and removed mask only. "
                "Particle velocities, MPM history, warm starts and rigid state were not saved. "
                "The arm starts at park with the previous cycle's yaw, and the bed rests for "
                "1 s before the stroke. Compare the PD cut error with the recorded error "
                "before interpreting the controller comparison.")


def phase_durations(reference, metrics, dt):
    if "phase_durations" in metrics:
        return metrics["phase_durations"]
    rows, start = [], 0
    for p, (name, deadline) in enumerate(zip(reference["phase_names"], reference["deadline_steps"])):
        end = int(np.flatnonzero(reference["phase"] == p)[-1])
        duration = float((deadline-start)*dt)
        rows.append({"phase": name, "nominal_duration_s": duration, "actual_duration_s": duration,
                     "dwell_s": float((end-deadline)*dt), "deadline_reached": True})
        start = end
    return rows


def replay(source, output, cycles=CYCLES, modes=MODES):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assert not (output/"replay.json").exists(), "Use a fresh replay output folder"
    saved = json.loads((source/"episode.json").read_text())
    with np.load(source/"initial_state.npz") as initial_state:
        initial = initial_state["particles"].copy()
    rows = []
    summary = {"source": str(source), "restart_note": RESTART_NOTE,
               "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sorted(Path(__file__).parent.glob("*.py"))}, "runs": rows}
    write_json(output/"replay.json", summary)
    for cycle in cycles:
        chosen = json.loads((source/"cycles"/f"{cycle:03d}.json").read_text())
        previous = json.loads((source/"cycles"/f"{cycle-1:03d}.json").read_text())
        state_path = source/f"state_{cycle-1:03d}.npz"
        with np.load(state_path) as state:
            positions, removed_before = state["particles"].copy(), state["removed"].copy()
        yaw = previous["action"]["yaw_rad"]
        for mode in modes:
            config = copy.deepcopy(saved["config"])
            config["simulation"].update(execution=mode, world_count=1)
            config["visualization"]["record_particles"] = False
            park = [*config["motion"]["park_pose"][:3], yaw]
            episode = Episode(config, park, config["motion"]["maximum_cycle_s"])
            # Freeze the original settled-bed removal threshold using the same
            # estimator as a persistent episode, before loading excavated soil.
            episode.soil_state.particle_q.assign(initial.reshape(-1, 3))
            settled_surfaces(episode)
            particle_mass = episode.particles()["mass"]
            # Clear all three ACTIVE flags, then restore positions. Saved removed
            # particles already include the parking shift; never shift them twice.
            episode.remove_particles(removed_before)
            episode.soil_state.particle_q.assign(positions.reshape(-1, 3))
            episode.soil_state.particle_qd.zero_()
            episode.mpm.reset(episode.soil_state)
            assert np.array_equal(episode.active_particles(), ~removed_before)
            restart_rest, _ = rest(episode, config, [yaw], seconds=1.)
            from .simulate import save_cycle, soil_checks
            restart_checks = soil_checks(restart_rest, config, removed_mass_kg=float(particle_mass*removed_before.sum()))
            reference = motion.build(dig.cycle_without_dump(config, chosen["action"], chosen["top_z_m"], yaw,
                                        entry_rad=np.radians(chosen["entry_angle_deg"])), config)
            removed = removed_before.copy()
            records, metrics, checks, kg = dig_step(episode, [reference], removed)
            episode.mpm.check_sparse_grid_rebuild_status()
            movement = metrics[0]["dig"]
            cut = next(row for row in movement["arrival"] if row["phase"] == "cut")
            recorded_cut = next(row for row in chosen["motion"]["dig"]["arrival"] if row["phase"] == "cut")
            row = {"cycle": cycle, "mode": mode, "control_stroke": cycle == 60,
                "state": str(state_path), "restart_note": RESTART_NOTE, "action": chosen["action"],
                "entry_angle_deg": chosen["entry_angle_deg"], "previous_yaw_rad": yaw,
                "recorded_cut_arrival_error_m": recorded_cut["position_error_m"],
                "cut_arrival_error_m": cut["position_error_m"],
                "cut_deadline_reached": cut.get("deadline_reached", True),
                "maximum_tracking_error_m": movement["maximum_tracking_error_m"],
                "peak_stick_torque_nm": movement["peak_delivered_torque_nm"][2],
                "phase_durations": phase_durations(reference, movement, config["simulation"]["control_dt_s"]),
                "removed_mass_kg": float(kg[0]), "estimated_pump_energy_j": metrics[0]["estimated_pump_energy_j"],
                "energy_kind": metrics[0]["energy_kind"], "feasible": metrics[0]["feasible"],
                "valid_physics": checks[0]["valid_physics"], "restart_rest_checks": restart_checks,
                "motion": metrics[0], "soil_checks": checks[0], "captured_graph_used": episode.graph is not None,
                "stepping_seconds": records["stepping_seconds"]}
            run_output = output/f"cycle_{cycle:03d}_{mode}"
            run_output.mkdir()
            write_json(run_output/"config.json", config)
            write_json(run_output/"metrics.json", finite_json(row))
            record = records["dig"]
            np.savez_compressed(run_output/"history.npz", **{k: v for k, v in record.items()
                                if isinstance(v, np.ndarray) and k not in ("particles", "particle_velocities")})
            rows.append(row)
            write_json(output/"replay.json", finite_json(summary))
            for key, ref, movement_metrics in (
                    ("dig", reference, movement),
                    ("rest_before", records["hold_references"][0], metrics[0]["rests"][0]),
                    ("rest_after", records["hold_references"][0], metrics[0]["rests"][1])):
                save_cycle(run_output, key, config, ref, records[key], movement_metrics,
                           f"Approximate replay, cycle {cycle}, {mode}, {key}")
            print(json.dumps({k: row[k] for k in ("cycle", "mode", "cut_arrival_error_m", "peak_stick_torque_nm",
                                                 "feasible", "valid_physics")}), flush=True)
            del episode
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/earth_hole_v2/heuristic_deep_12430170"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(RESTART_NOTE, flush=True)
    replay(args.source, args.output)


if __name__ == "__main__":
    main()
