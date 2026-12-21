"""Continue an episode from a saved or branched decision state (Batch 7, `validate --check continuation`).

Direct-Newton planning evaluates candidate cycles from the current soil history and then executes
one of them from that same history. `branching.save`/`load` keep an exact copy of the decision state
(every world); `branching.branch` copies world 0 into the other worlds. Copying, not replay, is the
method: a replay of the accepted prefix in another world would not reproduce world 0 either, because
two worlds given identical inputs drift apart at the particle level (Batch 4, `two_worlds_same`).

`run_continuation` runs, in one multi-world episode with the frozen numerics stroke as cycle A and
heuristic strokes chosen from world 0's terrain as cycles B and C:

1. A in every world; save S1. B in every world; save S2.
2. Restore S1, B again: must be bit-identical to step 1 (restore is complete).
3. Restore S1, B in world 0 and another candidate in the others: world 0 must be bit-identical to
   step 1 (the execution world is untouched by candidate evaluations).
4. Restore S1, branch world 0, B everywhere: each branched world against world 0 of step 1.
5. Restore S2, C everywhere; restore S2, branch world 0, C everywhere: the same comparison after a
   two-cycle history.

The variability reference is world k against world 0 when both ran the same cycles from the same
settled bed without branching. Steps 1 to 3 run again with CUDA graphs off, and steps 1 and 4 with
four worlds. Agreement is judged against the specification's targets declared before the runs:
10 % for estimated energy and peak loads, 5 % of the required mass and volume, and the bottom
height tolerance for the mean final-surface difference in the bottom footprint.
"""

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from newton_demo.common import ROOT, write_json
from newton_demo.earth_articulated.metrics import finite_json

from . import branching, dig, heuristic, motion
from .episode import Episode, cycle_metrics
from .pilot_report import INTER_SETTING_TARGET, VOLUME_TARGET

CONFIG = ROOT/"configs/earth_hole/numerics.json"
LOADS = ["estimated_pump_energy_j", "peak_boom_torque_nm", "peak_stick_torque_nm", "peak_bucket_torque_nm"]
MASSES = ["spoil_net_gain_kg", "excavation_net_loss_kg", "other_ground_net_gain_kg", "required_origin_in_ring_kg"]
VOLUMES = ["missing_volume_m3", "over_excavation_volume_m3", "compaction_volume_m3"]


def strokes(fields, hole, config):
    """The heuristic's buildable candidates, best first, as (action, reference)."""
    out = []
    for action, top, _ in heuristic.next_actions(fields, hole["target"], config):
        try:
            out.append((action, motion.build(dig.cycle(config, action, top), config)))
        except AssertionError:
            continue
    return out


def world_labels(record, reference, initial, masses, config, world):
    from .metrics import evaluate_hole
    from .simulate import bucket_mask, soil_checks
    final = record["particles"][world]
    carried = bucket_mask(final, record["body_poses"][-1, world, 3], config)
    hole, fields = evaluate_hole(initial, final, masses, config, in_bucket=carried)
    motion_metrics, checks = cycle_metrics(record, reference, config, world), soil_checks(record, config, world)
    torque = np.abs(motion_metrics["peak_delivered_torque_nm"])
    labels = {"valid_physics": checks["valid_physics"], "feasible": motion_metrics["feasible"],
              "estimated_pump_energy_j": motion_metrics["estimated_pump_energy_j"], "peak_boom_torque_nm": float(torque[1]),
              "peak_stick_torque_nm": float(torque[2]), "peak_bucket_torque_nm": float(torque[3]),
              "maximum_tracking_error_m": motion_metrics["maximum_tracking_error_m"],
              **{key: hole[key] for key in MASSES+VOLUMES}, "failure_reasons": hole["failure_reasons"],
              "required_mass_kg": hole["required_mass_kg"], "required_volume_m3": hole["required_volume_m3"]}
    return labels, hole, fields


def difference(a, b, fields_a, fields_b, tolerance):
    """b against a: relative for loads, fraction of the required amount for masses and volumes, surface in metres."""
    change = (fields_b["final_surface"]-fields_a["final_surface"])
    bottom = fields_a["weights"]["bottom_footprint"] >= .5
    out = {"relative": {key: b[key]/a[key]-1 for key in LOADS},
           "mass_fraction_of_required": {key: (b[key]-a[key])/a["required_mass_kg"] for key in MASSES},
           "volume_fraction_of_required": {key: (b[key]-a[key])/a["required_volume_m3"] for key in VOLUMES},
           "bottom_surface_mean_absolute_m": float(np.abs(change[bottom]).mean()),
           "same_validity": a["valid_physics"] == b["valid_physics"] and a["feasible"] == b["feasible"],
           "same_failures": sorted(a["failure_reasons"]) == sorted(b["failure_reasons"])}
    out["within_targets"] = bool(max(abs(v) for v in out["relative"].values()) <= INTER_SETTING_TARGET
                                 and max(abs(v) for v in out["mass_fraction_of_required"].values()) <= VOLUME_TARGET
                                 and max(abs(v) for v in out["volume_fraction_of_required"].values()) <= VOLUME_TARGET
                                 and out["bottom_surface_mean_absolute_m"] <= tolerance and out["same_validity"])
    return out


def identical(one, two, worlds=None):
    """True when particles, particle velocities, joints and body poses match bit for bit (in the given worlds)."""
    pick = slice(None) if worlds is None else worlds
    return all(np.array_equal(np.asarray(one[key])[pick], np.asarray(two[key])[pick])
               for key in ("particles", "particle_velocities", "final_q", "final_qd")) and \
        np.array_equal(one["body_poses"][:, pick], two["body_poses"][:, pick])


def run_continuation(output, worlds=2, graph=True, steps=("restore", "isolation", "branch", "history")):
    """Run the steps of the module docstring in one episode; returns the JSON-ready result."""
    from .config import load_config
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG, {"simulation": {"world_count": worlds, "cuda_graph": graph},
                                  "visualization": {"record_particles": False}})
    tolerance = config["tolerances"]["bottom_height_m"]
    started = time.perf_counter()
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    initial = episode.settle(config["simulation"]["settle_s"])
    bed = initial["positions"][0]
    masses = np.full(len(bed), initial["mass"])
    first = motion.build(config["cycles"]["scoop"], config)
    costs, result = {"cycle_wall_seconds": []}, {"worlds": worlds, "cuda_graph": graph, "method": "copy (save/load and branch)"}

    def cycle(references):
        record = episode.run_cycle(references)
        costs["cycle_wall_seconds"].append(record["wall_seconds"])
        return record

    a = cycle([first]*worlds)
    snap1, costs["save_seconds"] = branching.save(episode)
    costs["snapshot_bytes"] = snap1["bytes"]
    labels_a, hole_a, fields_a = world_labels(a, first, bed, masses, config, 0)
    options = strokes(fields_a, hole_a, config)
    assert len(options) >= 2, "Need two candidate strokes after the first cycle"
    (action_b, ref_b), (action_y, ref_y) = options[0], options[1]
    result["actions"] = {"B": action_b, "Y": action_y}
    b1 = cycle([ref_b]*worlds)
    snap2, _ = branching.save(episode)
    base = [world_labels(b1, ref_b, bed, masses, config, w) for w in range(worlds)]
    result["variability_after_two_cycles"] = [difference(base[0][0], base[w][0], base[0][2], base[w][2], tolerance)
                                              for w in range(1, worlds)]
    if "restore" in steps:
        costs["load_seconds"] = branching.load(episode, snap1)
        b2 = cycle([ref_b]*worlds)
        result["restore_bit_identical"] = identical(b1, b2)
    if "isolation" in steps:
        branching.load(episode, snap1)
        mixed = cycle([ref_b]+[ref_y]*(worlds-1))
        result["execution_world_isolated"] = identical(b1, mixed, 0)
    if "branch" in steps:
        branching.load(episode, snap1)
        info = branching.check_branch(episode, 0)
        costs["branch_seconds"] = info["seconds"]
        result["branch_arrays"] = {"copied": info["copied"], "shared": info["shared"], "changed_outside": info["changed_outside"]}
        result["branch_changes_only_execution_state"] = not info["unexpected"]
        result["branch_unexpected_changes"] = info["unexpected"]
        now = episode.particles()["positions"]
        result["branch_copies_particles_exactly"] = all(np.array_equal(now[w], now[0]) for w in range(worlds))
        br = cycle([ref_b]*worlds)
        branched = [world_labels(br, ref_b, bed, masses, config, w) for w in range(1, worlds)]
        result["branched_after_one_cycle"] = [difference(base[0][0], labels, base[0][2], fields, tolerance)
                                              for labels, _, fields in branched]
        result["branch_world_0_bit_identical"] = identical(b1, br, 0)
    if "history" in steps:
        branching.load(episode, snap2)
        _, hole_b, fields_b = base[0]
        options = strokes(fields_b, hole_b, config)
        assert options, "No third stroke"
        action_c, ref_c = options[0]
        result["actions"]["C"] = action_c
        c1 = cycle([ref_c]*worlds)
        three = [world_labels(c1, ref_c, bed, masses, config, w) for w in range(worlds)]
        result["variability_after_three_cycles"] = [difference(three[0][0], three[w][0], three[0][2], three[w][2], tolerance)
                                                    for w in range(1, worlds)]
        branching.load(episode, snap2)
        branching.branch(episode, 0)
        c2 = cycle([ref_c]*worlds)
        branched = [world_labels(c2, ref_c, bed, masses, config, w) for w in range(worlds)]
        result["branched_after_two_cycles"] = [difference(three[0][0], branched[w][0], three[0][2], branched[w][2], tolerance)
                                               for w in range(1, worlds)]
        result["labels_after_three_cycles_world_0"] = three[0][0]
    result["labels_after_two_cycles_world_0"] = base[0][0]
    result["costs"] = {**costs, "setup_seconds": episode.setup_seconds, "total_wall_seconds": time.perf_counter()-started,
                       "cost_note": "save, load and branch times are wall time with the device synchronized; every cycle run "
                                    "for a comparison, including repeats, is in cycle_wall_seconds"}
    import warp as wp
    result["gpu_mempool_high_bytes"] = int(wp.get_mempool_used_mem_high(episode.device))
    result = finite_json(result)
    write_json(output/f"continuation_{worlds}w_{'graph' if graph else 'nograph'}.json", result)
    return result


CASES = {"2w_graph": (2, True, ("restore", "isolation", "branch", "history")),
         "2w_nograph": (2, False, ("restore",)),
         "4w_graph": (4, True, ("branch",))}


def run_cases(output, names=None):
    import subprocess
    import sys
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in names or CASES:
        worlds, graph, steps = CASES[name]
        if (output/f"continuation_{name}.json").exists():
            continue
        code = (f"from newton_demo.earth_hole.continuation import run_continuation; "
                f"run_continuation({str(output)!r}, {worlds}, {graph}, {steps!r})")
        with open(output/f"{name}.log", "w") as log:
            log.write(f"{sys.executable} -c \"{code}\"\n")
            log.flush()
            status = subprocess.call([sys.executable, "-c", code], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"{name}: exit {status}", flush=True)


def validate_continuation(output):
    output = Path(output)
    runs = {name: json.loads((output/f"continuation_{name}.json").read_text()) for name in CASES}
    main, plain, wide = runs["2w_graph"], runs["2w_nograph"], runs["4w_graph"]
    branched = main["branched_after_one_cycle"]+main["branched_after_two_cycles"]+wide["branched_after_one_cycle"]
    checks = {
        "restore_bit_identical_with_graph": main["restore_bit_identical"],
        "restore_bit_identical_without_graph": plain["restore_bit_identical"],
        "execution_world_isolated": main["execution_world_isolated"],
        "branch_copies_particles_exactly": main["branch_copies_particles_exactly"] and wide["branch_copies_particles_exactly"],
        "branch_leaves_world_0_bit_identical": main["branch_world_0_bit_identical"] and wide["branch_world_0_bit_identical"],
        "branch_changes_only_execution_state": main["branch_changes_only_execution_state"] and wide["branch_changes_only_execution_state"],
        "branched_worlds_within_targets": all(entry["within_targets"] for entry in branched),
    }
    plot_continuation(runs, output/"continuation.png")
    sources = [ROOT/"src/newton_demo/earth_hole"/name for name in ("branching.py", "continuation.py", "episode.py", "scene.py")]
    result = finite_json({"passed": all(checks.values()), "checks": checks, "method": main["method"],
                          "declared_targets": {"loads_relative": INTER_SETTING_TARGET, "mass_and_volume_fraction_of_required": VOLUME_TARGET,
                                               "bottom_surface_mean_absolute_m": "task bottom height tolerance"},
                          "runs": runs, "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}})
    write_json(output/"continuation_validation.json", result)
    return result


def validate_removed(config, output):
    """Remove different soil in each world, then test restore and branch continuation.

    Destination worlds are approximate physics copies after the solver reset.
    Their copied particles/flags must be exact immediately; the continuing source
    world must match the unbranched trajectory bit for bit, as in the legacy case.
    """
    from .removal import rest
    assert config["simulation"]["world_count"] >= 2
    started = time.perf_counter()
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    episode.settle(config["simulation"]["settle_s"])
    points = episode.particles()["positions"].copy()
    # Different masks expose a missing branch copy, rather than all-active flags
    # accidentally agreeing. Remove actual bed soil; parked positions travel too.
    mask = np.zeros(points.shape[:2], dtype=bool)
    for world in range(episode.worlds):
        mask[world, world::episode.worlds+1] = True
    episode.remove_particles(mask)
    saved, _ = branching.save(episode)
    flags = lambda: {key: value.numpy().reshape(episode.worlds, -1).copy()
                     for key, value in branching.particle_flags(episode).items()}
    initial_flags = flags()
    pointers = {key: value.ptr for key, value in branching.particle_flags(episode).items()}
    parked = episode.particles()["positions"].copy()

    def continuation():
        record, _ = rest(episode, config, [0.]*episode.worlds, seconds=.05)
        result = {key: record[key].copy() for key in
                  ("particles", "particle_velocities", "final_q", "final_qd", "body_poses")}
        result["flags"] = flags()
        return result

    def exact(a, b, source_only=False):
        pick = 0 if source_only else slice(None)
        same = all(a[key][pick].tobytes() == b[key][pick].tobytes()
                   for key in ("particles", "particle_velocities", "final_q", "final_qd"))
        return (same and a["body_poses"][:, pick].tobytes() == b["body_poses"][:, pick].tobytes()
                and all(a["flags"][key][pick].tobytes() == b["flags"][key][pick].tobytes() for key in a["flags"]))

    baseline = continuation()
    # A later candidate removes additional particles. Load must resurrect those,
    # while leaving all particles removed at the decision state switched off.
    episode.remove_particles(~mask)
    branching.load(episode, saved)
    restored_flags = flags()
    restored = continuation()
    branching.load(episode, saved)
    info = branching.check_branch(episode)
    copied_flags = flags()
    copied_points = episode.particles()["positions"].copy()
    branched = continuation()
    checks = {
        "removed_nonempty_soil_in_every_world": bool(mask.any(axis=1).all()),
        "restored_all_three_flag_arrays": all(np.array_equal(initial_flags[k], restored_flags[k]) for k in initial_flags),
        "restored_continuation_bit_identical_including_flags": exact(baseline, restored),
        "branched_all_three_flag_arrays": all(np.array_equal(value, np.broadcast_to(initial_flags[k][0], value.shape))
                                              for k, value in copied_flags.items()),
        "branched_particles_bit_identical": all(copied_points[w].tobytes() == parked[0].tobytes() for w in range(episode.worlds)),
        "branch_leaves_source_bit_identical_including_flags": exact(baseline, branched, True),
        "removed_particles_stay_parked": np.array_equal(baseline["particles"][mask], parked[mask]),
        "branch_changes_only_execution_state": not info["unexpected"],
        "flag_array_addresses_unchanged": all(value.ptr == pointers[k] for k, value in branching.particle_flags(episode).items()),
        "requested_graph_used": not (episode.device.is_cuda and config["simulation"]["cuda_graph"]) or episode.graph is not None,
    }
    result = finite_json({"passed": all(checks.values()), "checks": checks, "config": config,
              "worlds": episode.worlds, "device": str(episode.device), "captured_graph_used": episode.graph is not None,
              "removed_particles_per_world": mask.sum(axis=1).tolist(), "flag_arrays": list(initial_flags),
              "branch_unexpected_changes": info["unexpected"], "wall_seconds": time.perf_counter()-started,
              "comparison": "Exact restore in every world; exact branch copies; exact continuation of source world 0. "
                            "Destination-world trajectories can drift after the solver resets their warm starts."})
    Path(output).mkdir(parents=True, exist_ok=True)
    write_json(Path(output)/"continuation_removed.json", result)
    return result


def plot_continuation(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, grey, ink, muted = "#257de0", "#b8b8b8", "#191919", "#666666"
    main, wide = runs["2w_graph"], runs["4w_graph"]
    groups = [("Branched after one cycle (2 worlds)", main["branched_after_one_cycle"], main["variability_after_two_cycles"]),
              ("Branched after two cycles (2 worlds)", main["branched_after_two_cycles"], main["variability_after_three_cycles"]),
              ("Branched after one cycle (4 worlds)", wide["branched_after_one_cycle"], wide["variability_after_two_cycles"])]
    keys = [("relative", "estimated_pump_energy_j", "Energy (est.)"), ("relative", "peak_stick_torque_nm", "Stick torque"),
            ("mass_fraction_of_required", "spoil_net_gain_kg", "Delivered mass"),
            ("mass_fraction_of_required", "required_origin_in_ring_kg", "Hole soil in ring"),
            ("volume_fraction_of_required", "missing_volume_m3", "Missing volume")]
    figure, axes = plt.subplots(1, len(groups), figsize=(4.3*len(groups), 3.4), sharey=True)
    for axis, (title, branched, reference) in zip(axes, groups):
        for index, (group, key, label) in enumerate(keys):
            for offset, entries, color in ((-.18, reference, grey), (.18, branched, blue)):
                values = [100*abs(entry[group][key]) for entry in entries]
                axis.scatter([index+offset]*len(values), values, s=30, color=color, edgecolor="white", linewidth=.5, zorder=3)
        axis.axhline(100*INTER_SETTING_TARGET, color=muted, linewidth=.8, linestyle="--")
        axis.axhline(100*VOLUME_TARGET, color=muted, linewidth=.8, linestyle=":")
        axis.set_xticks(range(len(keys)))
        axis.set_xticklabels([label for _, _, label in keys], rotation=30, ha="right", fontsize=7.5)
        axis.set_title(title, fontsize=9, loc="left", color=ink)
        axis.tick_params(labelsize=7.5, colors=muted, length=0)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("|difference from world 0| (%)", fontsize=8.5, color=muted)
    figure.suptitle("Grey: another world that ran the same cycles without branching. Blue: a world branched from world 0. "
                    "Dashed 10 % (loads), dotted 5 % of required (mass, volume)", fontsize=8.5, color=ink, x=.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)
