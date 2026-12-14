"""Matched single strokes on the first study's bed. Limits are fixed before GPU runs.

Only the MPM bucket lip changes. Snapshot diagnostics cover world 0 and do not
qualify continuous passage through either thin bevel solid.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import dig, motion
from .contact_report import LIMITS as CONTACT_LIMITS
from .episode import Episode, cycle_metrics
from .machine import bucket_world_corners, rotate_z
from .metrics import cylinder_fill
from .removal import CARRIED_ABOVE_M, END_RADIUS_M, REST_S, RUN_M, rest
from .simulate import SNAPSHOT_STEP_M, save_cycle, soil_checks

# (swing angle in rad, lip depth below the settled surface in m), one per world.
STROKES = ((0., .075), (.3, .075), (0., .03), (.3, .03),
           (0., .045), (.3, .045), (0., .06), (.3, .06))
LIPS = {"blunt": None, "chamfer": {"length_m": 0., "edge_height_m": .005},
        "wedge": {"length_m": .05, "edge_height_m": .005}}
MINIMUM_RIM_REDUCTION = .30
MAXIMUM_LOAD_LOSS = .10
MAXIMUM_CROSSING_FRACTION = CONTACT_LIMITS["closed_wall_passage_fraction_of_peak_cavity_mass"]
MINIMUM_CROSSING_MARGIN_M = .00625  # First study's quarter-wall penetration reference.
CHAMFER_LENGTH_M = .0125  # Half the first study's 25 mm wall, with zero lip extension.
LIMITS = {"minimum_mean_rim_reduction_fraction": MINIMUM_RIM_REDUCTION,
          "maximum_mean_bucket_load_loss_fraction_exclusive": MAXIMUM_LOAD_LOSS,
          "maximum_chamfer_excess_crossing_fraction_of_peak_cavity_mass": MAXIMUM_CROSSING_FRACTION,
          "maximum_wedge_absolute_crossing_fraction_of_peak_cavity_mass": MAXIMUM_CROSSING_FRACTION,
          "solid_crossing_world": 0,
          "minimum_crossing_tip_and_side_distance_m": MINIMUM_CROSSING_MARGIN_M,
          "minimum_crossing_interior_depth_m_exclusive": MINIMUM_CROSSING_MARGIN_M,
          "chamfer_gate_covered_length_m": CHAMFER_LENGTH_M-MINIMUM_CROSSING_MARGIN_M,
          "chamfer_length_m": CHAMFER_LENGTH_M,
          "chamfer_gate_coverage_note": "The chamfer gate covers only the rear 6.25 mm of the 12.5 mm chamfer. "
                                        "A front-half leak reads zero gated mass and counts as a tip pass. "
                                        "Synthetic chamfer leaks read 0 to 49 % of their true mass on the gate, "
                                        "and 1.3 to 40 % with a realistic exit under the plate. The low readings occur at "
                                        "a 20 mm/s drift along the plate; the measured median drift is 14 to 18 mm/s. "
                                        "A passing gate therefore gives no upper bound on a chamfer leak. "
                                        "Read it with the tip-pass comparison, which has no limit and is not a complete count: "
                                        "10 to 31 % of synthetic chamfer leaks are neither gated nor tip passes. "
                                        "The user accepted adoption on the rear-half check on 2026-12-14, before this range "
                                        "was corrected. adopt_bevel needs the user's confirmation.",
          "required_strokes_per_lip": len(STROKES), "every_stroke_feasible_and_valid": True}


def stroke_config(config, yaw):
    """Rotate the cylinder centre about the machine's swing axis with the stroke."""
    result = deepcopy(config)
    axis = np.asarray(config["excavator"]["swing_axis_xy_m"])
    centre = np.asarray(config["target"]["footprint"]["center_xy_m"])
    result["target"]["footprint"]["center_xy_m"] = (axis+rotate_z(np.r_[centre-axis, 0.], yaw)[:2]).tolist()
    return result


def reference_cut_geometry(reference, config, surface):
    """Outline reach along the reference, and its arm-plane radius at the cut deadline."""
    corners = bucket_world_corners(reference["pose"], config)
    end = reference["deadline_steps"][reference["phase_names"].index("cut")]
    lowest = corners[end, np.argmin(corners[end, :, 2])]
    yaw = reference["pose"][end, 3]
    radial = np.array([np.cos(yaw), np.sin(yaw)])
    radius = (lowest[:2]-config["excavator"]["swing_axis_xy_m"])@radial
    return {"deepest_outline_reach_below_surface_m": float(surface-corners[..., 2].min()),
            "lowest_outline_radius_at_level_end_m": float(radius)}


def rim_share(row):
    displaced = row["rim_soil_mass_kg"]+row["bucket_load_kg"]
    return row["rim_soil_mass_kg"]/displaced if displaced > 0 else None


def adoption_decision(blunt, chamfer, wedge):
    """Gate chamfer crossing on excess over its blunt control; gate wedge absolutely."""
    runs = {"blunt": blunt, "chamfer": chamfer, "wedge": wedge}
    tables = {name: run["rows"] for name, run in runs.items()}
    means = {name: {"mean_rim_soil_mass_kg": float(np.mean([row["rim_soil_mass_kg"] for row in rows])),
                    "mean_bucket_load_kg": float(np.mean([row["bucket_load_kg"] for row in rows])),
                    "mean_rim_share_of_displaced_soil": (float(np.mean([rim_share(row) for row in rows]))
                        if all(rim_share(row) is not None for row in rows) else None)}
             for name, rows in tables.items()}
    rim0, load0 = means["blunt"]["mean_rim_soil_mass_kg"], means["blunt"]["mean_bucket_load_kg"]
    comparisons = {}
    for name in ("chamfer", "wedge"):
        rows = tables[name]
        solid = runs[name].get("solid") or {}
        mass, peak = solid.get("gated_crossing_mass_kg"), solid.get("peak_cavity_mass_kg")
        tip_mass = solid.get("tip_pass_mass_kg")
        limit = MAXIMUM_CROSSING_FRACTION*peak if peak is not None else None
        crossing = {"basis": "excess_over_blunt_control" if name == "chamfer" else "absolute",
                    "absolute_mass_kg": mass, "peak_cavity_mass_kg": peak,
                    "absolute_fraction_of_peak_cavity_mass": mass/peak if mass is not None and peak else None,
                    "tip_pass_mass_kg": tip_mass,
                    "tip_pass_fraction_of_peak_cavity_mass": tip_mass/peak if tip_mass is not None and peak else None,
                    "tip_pass_note": "Tip passes carry no limit and do not affect adoption.",
                    "limit_fraction_of_peak_cavity_mass": MAXIMUM_CROSSING_FRACTION, "limit_mass_kg": limit}
        tested_mass = mass
        if name == "chamfer":
            control = blunt.get("bevel_region_controls", {}).get("chamfer", {})
            control_mass, control_peak = control.get("gated_crossing_mass_kg"), control.get("peak_cavity_mass_kg")
            control_tip_mass = control.get("tip_pass_mass_kg")
            tip_excess = tip_mass-control_tip_mass if tip_mass is not None and control_tip_mass is not None else None
            tested_mass = mass-control_mass if mass is not None and control_mass is not None else None
            crossing.update(blunt_control_mass_kg=control_mass, blunt_control_peak_cavity_mass_kg=control_peak,
                            blunt_control_fraction_of_peak_cavity_mass=(control_mass/control_peak
                                if control_mass is not None and control_peak else None),
                            excess_mass_kg=tested_mass,
                            excess_fraction_of_peak_cavity_mass=tested_mass/peak if tested_mass is not None and peak else None,
                            blunt_control_tip_pass_mass_kg=control_tip_mass,
                            blunt_control_tip_pass_fraction_of_peak_cavity_mass=(control_tip_mass/peak
                                if control_tip_mass is not None and peak else None),
                            tip_pass_excess_mass_kg=tip_excess,
                            tip_pass_excess_fraction_of_peak_cavity_mass=tip_excess/peak if tip_excess is not None and peak else None)
        rim1, load1 = means[name]["mean_rim_soil_mass_kg"], means[name]["mean_bucket_load_kg"]
        checks = {"full_paired_table": len(tables["blunt"]) == len(rows) == len(STROKES),
                  "every_stroke_feasible_and_valid": all(row["feasible"] and row["valid_physics"] for row in [*tables["blunt"], *rows]),
                  "rim_reduction": rim0 > 0 and rim1 <= (1-MINIMUM_RIM_REDUCTION)*rim0,
                  "load_retention": load0 > 0 and load1 > (1-MAXIMUM_LOAD_LOSS)*load0,
                  "solid_crossing_world_0": tested_mass is not None and limit is not None and tested_mass <= limit}
        comparisons[name] = {"checks": checks, "solid_crossing": crossing,
                            "mean_rim_reduction_fraction": 1-rim1/rim0 if rim0 > 0 else None,
                            "mean_bucket_load_loss_fraction": 1-load1/load0 if load0 > 0 else None}
    adopted = all(comparisons["chamfer"]["checks"].values())
    wedge_checks = comparisons["wedge"]["checks"]
    return {"adopt_bevel": adopted, "adopted_lip": "chamfer" if adopted else "blunt",
            "chamfer_crossing_coverage_note": LIMITS["chamfer_gate_coverage_note"],
            "chamfer_adoption_needs_user_confirmation": True,
            "adoption_checks": comparisons["chamfer"]["checks"], "means": means, "comparisons": comparisons,
            "wedge_meets_ratios": wedge_checks["rim_reduction"] and wedge_checks["load_retention"],
            "wedge_solid_crossing_passed": wedge_checks["solid_crossing_world_0"],
            "wedge_needs_user_decision": True,
            "wedge_note": "The wedge makes a deeper and longer cut. wedge_meets_ratios reports the two mass ratios only; "
                          "its crossing gate and table validity are separate checks. The crossing gate is absolute: "
                          "the wedge region is open space on the blunt bucket, so that control is not a baseline. "
                          "The pilot cannot adopt it."}


def wedge_samples(record, config, track=None, removed=None):
    """Depth and crossing of the bevel solid, using the saved world-0 samples.

    Reconstruct the same 0.1 mm quantization as save_cycle, frame by frame. The
    region runs from the tip to x=0 in lip coordinates, for either bevel.
    `track` retains the last side, its tip and side-face margin, intervening depth
    and unique particle masks across dig/rest records. A side change gates when
    both endpoints are at least 6.25 mm behind the tip and inside both side faces,
    or an intervening sample is more than 6.25 mm inside the solid.
    A sampled exit around the tip or sides breaks the crossing sequence.
    """
    arm = config["excavator"]
    length, width, height = arm["bucket_size_m"]
    thick, bevel = arm["wall_thickness_m"], arm["lip_bevel"]
    tip = -thick/2-bevel["length_m"]
    snapshots, times = record["particle_snapshots"], record["particle_snapshot_times"]
    if track is None:
        track = {}
    if not track:
        count = len(snapshots[0])
        track.update(side=np.zeros(count, dtype=np.int8), crossed=np.zeros(count, dtype=bool),
                     tip_passed=np.zeros(count, dtype=bool), side_margin=np.zeros(count),
                     interior_depth=np.zeros(count))
    active = np.ones(len(snapshots[0]), dtype=bool) if removed is None else ~removed
    track["side"][~active] = 0  # Removal teleports particles; it is not a physical crossing.
    previous_count = int(track["crossed"].sum())
    masses, depths = [], []
    slope = (thick-bevel["edge_height_m"])/(-tip)
    for time, snapshot in zip(times, snapshots):
        steps = np.clip(np.round((snapshot-snapshots[0])/SNAPSHOT_STEP_M), -32767, 32767).astype(np.int16)
        points = snapshots[0]+steps.astype(np.float32)*SNAPSHOT_STEP_M
        step = round(time/config["simulation"]["coupling_dt_s"])
        pose = record["body_poses"][step, 0, 3]
        local = Rotation.from_quat(pose[3:]).inv().apply(points-pose[:3])+[length, 0., height]
        top = -thick+bevel["edge_height_m"]+slope*(local[:, 0]-tip)
        footprint = active & (local[:, 0] >= tip) & (local[:, 0] <= 0.) & (np.abs(local[:, 1]) <= width/2+thick)
        above, below = footprint & (local[:, 2] > top), footprint & (local[:, 2] < -thick)
        inside = footprint & ~above & ~below
        side = np.where(above, 1, np.where(below, -1, np.where(inside, track["side"], 0)))
        # Perpendicular distance to the nearest free face. x=0 clips the
        # diagnostic region but is not a free face of the bucket's solid.
        depth = np.minimum.reduce([(top-local[:, 2])/np.sqrt(1+slope**2), local[:, 2]+thick,
                                   local[:, 0]-tip, width/2+thick-np.abs(local[:, 1])])
        changed = side*track["side"] == -1
        margin = np.minimum(local[:, 0]-tip, width/2+thick-np.abs(local[:, 1]))
        endpoints_inside = ((track["side_margin"] >= MINIMUM_CROSSING_MARGIN_M)
                            & (margin >= MINIMUM_CROSSING_MARGIN_M))
        gated = changed & (endpoints_inside | (track["interior_depth"] > MINIMUM_CROSSING_MARGIN_M))
        track["crossed"] |= gated
        track["tip_passed"] |= changed & ~gated
        # A new exterior sample starts the next possible crossing. An exit
        # from the column breaks it, even if an earlier sample was deep inside.
        track["interior_depth"] = np.where(inside, np.maximum(track["interior_depth"], depth), 0.)
        track["side_margin"] = np.where(above | below, margin, np.where(inside, track["side_margin"], 0.))
        track["side"] = side
        masses.append(float(inside.sum()*record["particle_mass"]))
        depths.append(float(depth[inside].max()*1000) if inside.any() else 0.)
    peak = int(np.argmax(masses))
    return {"world": 0, "maximum_mass_inside_solid_kg": masses[peak], "peak_time_in_step_s": float(times[peak]),
            "deepest_particle_centre_inside_solid_mm": max(depths),
            "new_gated_crossing_mass_kg": float((track["crossed"].sum()-previous_count)*record["particle_mass"]),
            "gated_crossing_mass_kg": float(track["crossed"].sum()*record["particle_mass"]),
            "tip_pass_mass_kg": float(track["tip_passed"].sum()*record["particle_mass"]),
            "sample_count": len(times), "sample_interval_s": float(times[1]-times[0]),
            "last_sample_time_s": float(times[-1]), "mass_inside_solid_kg": masses,
            "deepest_particle_centre_inside_solid_mm_by_sample": depths}


def solid_summary(steps, peak_cavity_mass):
    """Absolute readings only; the final pilot applies the lip-specific gate."""
    crossing_mass = steps[-1]["gated_crossing_mass_kg"]
    return {"world": 0, "lip_depth_m": STROKES[0][1],
            "maximum_mass_inside_solid_kg": max(step["maximum_mass_inside_solid_kg"] for step in steps),
            "deepest_particle_centre_inside_solid_mm": max(step["deepest_particle_centre_inside_solid_mm"] for step in steps),
            "gated_crossing_mass_kg": crossing_mass, "tip_pass_mass_kg": steps[-1]["tip_pass_mass_kg"],
            "peak_cavity_mass_kg": peak_cavity_mass,
            "gated_crossing_fraction_of_peak_cavity_mass": crossing_mass/peak_cavity_mass if peak_cavity_mass > 0 else None,
            "sample_count": sum(step["sample_count"] for step in steps),
            "sample_interval_s": steps[0]["sample_interval_s"], "snapshot_quantization_m": SNAPSHOT_STEP_M,
            "region": "Bevel solid from tip x=-t/2-length_m to x=0 in lip coordinates, across width+2t, "
                      "between underside z=-t and the sloped top. For the chamfer this is the plate's remaining front region. "
                      "Depth is distance to the nearest top, underside, tip or side face; x=0 is only a sampling boundary.",
            "note": "World 0 only. A top-to-underside or underside-to-top side change has only in-solid samples between. "
                    "It is gated if both side samples are at least 6.25 mm behind the tip face and inside both side faces, "
                    "or an intervening sample is more than 6.25 mm inside the solid. Other side changes are tip passes. "
                    "Mass counts unique particles per category; a particle can have separate events in both categories. "
                    "State continues across dig and rests; removed particles are excluded. "
                    "These are absolute readings, without a pass flag or limit. The final pilot gates chamfer excess over "
                    "the blunt chamfer-region control and wedge absolute mass at 1% of each bevel's peak cavity mass. "
                    "The chamfer gate covers only the rear 6.25 mm of its 12.5 mm length; a front-half leak reads zero gated mass as a tip pass. "
                    "The chamfer gate reads 0 to 49 % of a synthetic leak (1.3 to 40 % with a realistic exit under the plate), "
                    "so a pass gives no upper bound on a chamfer leak; the wedge gate reads 79 to 84 % of a synthetic leak. "
                    "A 65 ms sample can miss a fast crossing. This does not qualify continuous passage or other worlds."}


def run_lip(config, output, name, reference_surfaces=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sim, worlds = config["simulation"], config["simulation"]["world_count"]
    assert 1 <= worlds <= len(STROKES)
    assert config["visualization"]["record_particles"], "Bevel diagnostics need particle snapshots"
    strokes = STROKES[:worlds]       # a prefix is allowed only for a code-path dry run
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    initial = episode.settle(sim["settle_s"])
    # Warp .numpy() is a live view on CPU. Keep the settled bed across all steps.
    initial_points = initial["positions"].copy()
    mass, per_world = initial["mass"], initial_points.shape[1]
    masses = np.full(per_world, mass)
    targets = [stroke_config(config, yaw) for yaw, _ in strokes]
    surfaces = [cylinder_fill(initial_points[w], initial_points[w], masses, target)[0]["target"]["surface_z_m"]
                for w, target in enumerate(targets)]
    np.savez_compressed(output/"settled_bed.npz", initial_particles=initial_points,
                        particle_mass_kg=mass, settled_surface_z_m=surfaces)
    if reference_surfaces is None:
        reference_surfaces = surfaces
    yaws = [yaw for yaw, _ in strokes]
    parks = [[*config["motion"]["park_pose"][:3], yaw] for yaw in yaws]
    assert np.all(bucket_world_corners(parks, config)[..., 2].min(axis=1) > np.asarray(surfaces)+CARRIED_ABOVE_M)
    extra = {"statics": np.array(episode.statics, dtype=float), "initial_particles": initial_points[0]}
    solid_steps, track, saved, step_physics = [], {}, 0, []
    control_configs, control_steps, control_tracks = {}, {}, {}
    if name == "blunt":
        for region in ("chamfer", "wedge"):
            control_configs[region] = deepcopy(config)
            control_configs[region]["excavator"]["lip_bevel"] = dict(LIPS[region])
            control_steps[region], control_tracks[region] = [], {}
    removed = np.zeros(per_world, dtype=bool)

    def save(kind, references, record, removed_mass=0.):
        nonlocal saved
        saved += 1
        folder = f"cycle_{saved:02d}_{kind}"
        metrics = [cycle_metrics(record, references[w], config, w) for w in range(worlds)]
        physics = [soil_checks(record, config, w, removed_mass_kg=removed_mass) for w in range(worlds)]
        # Reduce all diagnostics before another run_cycle reuses CPU buffers.
        if config["excavator"].get("lip_bevel") is not None:
            solid_steps.append({"step": folder, **wedge_samples(record, config, track, removed)})
        for region, region_config in control_configs.items():
            control_steps[region].append({"step": folder, **wedge_samples(record, region_config, control_tracks[region], removed)})
        step_physics.append({"step": folder, "worlds": physics})
        save_cycle(output, folder, config, references[0], record, metrics[0], f"Lip pilot, {name}, {kind}", extra=extra)
        print(f"{name}: saved {folder}", flush=True)
        return metrics, physics

    references = []
    for (yaw, depth), surface in zip(strokes, reference_surfaces):
        action = {"yaw_rad": yaw, "end_radius_m": END_RADIUS_M, "run_m": RUN_M, "bottom_z_m": surface-depth}
        references.append(motion.build(dig.cycle_without_dump(config, action, surface), config))
    geometry = [reference_cut_geometry(ref, config, surfaces[w]) for w, ref in enumerate(references)]
    assert all(row["deepest_outline_reach_below_surface_m"] < config["target"]["depth_m"] for row in geometry), \
        "The rim measurement must include soil below every reference outline"
    cut = episode.run_cycle(references)
    motions, physics = save("dig", references, cut)
    # Match removal.py and R9: two half-second holds let spilled soil land.
    for _ in range(2):
        before, holds = rest(episode, config, yaws)
        save("rest", holds, before)
    carried = before["particles"][..., 2] > np.asarray(surfaces)[:, None]+CARRIED_ABOVE_M
    removed_kg = episode.remove_particles(carried)
    removed = carried[0].copy()
    after, holds = rest(episode, config, yaws)
    save("rest_after_removal", holds, after, float(removed_kg.sum()))

    # Reuse the per-coupling peak over the dig and rests, reduced before CPU buffers are reused.
    peak_cavity_mass = max(step["worlds"][0]["peak_cavity_mass_kg"] for step in step_physics)
    solid = solid_summary(solid_steps, peak_cavity_mass) if solid_steps else None
    controls = {region: {**solid_summary(steps, peak_cavity_mass), "steps": steps,
                        "control_note": "Same sampler and bevel region on the unchanged blunt run. "
                                        "This measures flow through a hypothetical bevel region, not penetration of a bevel collider. "
                                        + ("The chamfer gate subtracts this mass from the chamfer's reading."
                                           if region == "chamfer" else "The wedge region is open space on blunt and is not a crossing baseline.")}
                for region, steps in control_steps.items()}
    rows = []
    for world, ((yaw, depth), target) in enumerate(zip(strokes, targets)):
        hole, _ = cylinder_fill(initial_points[world], after["particles"][world], masses, target, carried[world])
        rests = [step["worlds"][world] for step in step_physics[1:]]
        # As in removal.py, the rest's near-zero moving-body impulse cannot
        # normalize momentum reliably. Report it, but do not gate the rest on it.
        rest_valid = all(not set(check["invalid_reasons"])-{"unaccounted_soil_momentum"} for check in rests)
        rows.append({"world": world, "yaw_rad": yaw, "lip_depth_m": depth, "end_radius_m": END_RADIUS_M, "run_m": RUN_M,
                     "target": hole["target"], **geometry[world], "bucket_load_kg": float(removed_kg[world]),
                     "removed_particles": int(carried[world].sum()), "rim_soil_mass_kg": hole["rim_soil_mass_kg"],
                     "rim_window_fill_fraction": hole["cylinder_fill_fraction"],
                     "rim_window_depth_m": config["target"]["depth_m"],
                     "estimated_pump_energy_j": motions[world]["estimated_pump_energy_j"],
                     "peak_arm_torques_nm": motions[world]["peak_delivered_torque_nm"][1:],
                     "arm_torque_order": ["boom", "stick", "bucket"],
                     "feasible": motions[world]["feasible"], "motion_failures": motions[world]["failure_reasons"],
                     "valid_physics": physics[world]["valid_physics"] and rest_valid,
                     "soil_checks": physics[world], "rest_soil_checks": rests, "rest_valid_physics": rest_valid})
        rows[-1]["rim_share_of_displaced_soil"] = rim_share(rows[-1])
        if name == "chamfer":
            rows[-1]["wall_slab_depth_note"] = "maximum_wall_slab_depth_m uses the first study's blunt wall boxes. " \
                "The cut-away chamfer triangle still counts as wall, so this value is not chamfer penetration."
    print(f"{name}: world | load kg | rim kg | rim share % | {config['target']['depth_m']:.2f} m rim-window fill % | estimated energy J", flush=True)
    for row in rows:
        share = row["rim_share_of_displaced_soil"]
        print(f"{row['world']} | {row['bucket_load_kg']:.5f} | {row['rim_soil_mass_kg']:.5f} | "
              f"{100*share if share is not None else float('nan'):.3f} | {100*row['rim_window_fill_fraction']:.3f} | "
              f"{row['estimated_pump_energy_j']:.2f}", flush=True)
    return {"rows": rows, "solid": solid, "solid_steps": solid_steps, "bevel_region_controls": controls,
            "setup_seconds": episode.setup_seconds,
            "device": str(episode.device), "captured_graph_used": episode.graph is not None,
            "settled_surface_z_m": surfaces, "reference_surface_z_m": reference_surfaces,
            "settled_bed_file": "settled_bed.npz", "particles_per_world": int(per_world), "particle_mass_kg": mass, "config": config}


def lip_pilot(config, output):
    output = Path(output)
    runs = {}
    for name, bevel in LIPS.items():
        variant = deepcopy(config)
        variant["excavator"].pop("lip_bevel", None)
        if bevel is not None:
            variant["excavator"]["lip_bevel"] = dict(bevel)
        surfaces = runs["blunt"]["reference_surface_z_m"] if name != "blunt" else None
        runs[name] = run_lip(variant, output/name, name, surfaces)
        write_json(output/f"lip_pilot_{name}.json", finite_json(runs[name]))
    decision = adoption_decision(*(runs[name] for name in LIPS))
    code_path_test = not all(run["device"].startswith("cuda") for run in runs.values()) or config["simulation"]["world_count"] != len(STROKES)
    if code_path_test:
        decision["adopt_bevel"] = False
        decision["adopted_lip"] = "blunt"
    checks = {"three_complete_tables": all(len(run["rows"]) == len(STROKES) for run in runs.values()),
              "every_stroke_feasible_and_valid": all(row["feasible"] and row["valid_physics"]
                                                     for run in runs.values() for row in run["rows"])}
    checks["gpu_run"] = not code_path_test
    result = finite_json({"passed": all(checks.values()), "checks": checks, **decision, "limits": LIMITS,
        "lips": LIPS, "runs": runs, "code_path_test_only": code_path_test,
        "bucket_checks": {
            "repeated": ["Per-coupling cavity-to-closed-wall passage (1% of peak cavity mass) in every world, including rests.",
                         "Per-coupling site-floor exits (half an MPM cell below the floor) in every world.",
                         "Finite state and whole-run soil momentum balance from simulate.soil_checks.",
                         "Legacy box-slab penetration depth is reported; the 6.25 mm depth is not a soil_checks rejection gate.",
                         "World-0 sampled crossing gate: chamfer excess over its blunt control, wedge absolute mass; "
                         "at most 1% of each bevel's peak cavity mass. These gates do not determine the pilot exit status."],
            "not_repeated": ["contact.watertight/contact.qualify matrices over paths, seeds and refined numerics, static load and long hold tests.",
                             "The first-study 6.25 mm penetration rejection gate.",
                             "Continuous bevel crossing: monitor_passage treats x ahead of the original mouth as open and uses blunt wall boxes."],
            "legacy_wall_penetration_reference_m": .25*config["excavator"]["wall_thickness_m"]},
        "note": f"One untouched bed per stroke, same seed and reference for all three lips. Two {REST_S} s rests before removal, "
                f"then one {REST_S} s rest. Rest momentum diagnostics are reported but excluded from rest validity, as in removal.py. "
                "Energy is a quasi-static estimate of the dig cycle, not measured consumption. "
                "rim_window_fill_fraction measures the 0.20 m rim window, not the study's 0.10 m pass cylinder. "
                "For chamfer rows maximum_wall_slab_depth_m includes the cut-away triangle in the legacy blunt wall boxes; it is not chamfer penetration. "
                "Reach uses all reference samples; trench-end radius is projected into the stroke's arm plane at the cut deadline. "
                "Rim share is rim/(rim+bucket load), with the mean of stroke shares reported per lip; zero displacement gives null. "
                "adopt_bevel refers only to the chamfer, whose outline equals the blunt one. The chamfer is smaller than the 40 mm grid and may show no effect. "
                "A CPU or partial-table run tests the code path only and cannot adopt the chamfer. "
                "A passing pilot does not constitute full contact qualification of the bevelled bucket."})
    write_json(output/"lip_pilot.json", result)
    return result
