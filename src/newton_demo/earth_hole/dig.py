"""Dig strokes for the box bucket, and the cycle one stroke expands to.

The bucket is a box: a flat bottom plate whose front edge is the lip, a back wall at
the heel and two side walls. Two things went wrong with free-form lip paths in the
soil pilots, and a stroke is built to avoid both.

- A pitch that does not follow the path pushes the underside of the plate into uncut
  soil. The arm then works against a bearing failure, not a cut. `heel_pitch` keeps
  the heel on the track the lip has already cut, and `plate_intrusion` measures how
  far a reference breaks that rule.
- While the heel is still on the entry ramp the plate slopes up from the lip, and soil is
  pushed ahead of the lip instead of sliding onto the plate. In the single-stroke pilots
  (`results/earth_hole/pilot/strokes.json`) a level run longer than the plate (0.24 to
  0.28 m, lip 6 cm deep) had 7.7 to 7.9 kg in the bucket against 4.9 kg for a 0.16 m run.
  After the run the lip rises on a circle of one plate length centred behind it, which is
  a turn about the heel once the plate is level, so it moves away from the soil in front
  instead of into it. The bucket leaves the ground curled and curls fully on the way to the
  carry pose. Rising toward the machine on a 40 or 55 degree exit ramp instead carried
  8.7 to 9.2 kg but left 2.3 to 4.2 kg on ground outside the allowed area, against 0.5 kg for
  the 0.24 m level run and 1.9 kg for the 0.28 m one.

An action is four numbers in the arm plane of one swing angle: yaw, the radius where
the level run ends, the length of the level run and the height of the lip on it.
"""

import time

import numpy as np
from scipy.interpolate import BSpline

ACTION = ("yaw_rad", "end_radius_m", "run_m", "bottom_z_m")
# Shape of every stroke. These are design constants of the template, not tuned per task.
ENTRY_RAD, FILLET_M, PIVOT_RAD, CLEARANCE_RAD = np.radians(35.), .12, np.radians(50.), .04
START_ABOVE_M, LIFT_M = .06, .12
PLATE_INTRUSION_LIMIT_M = .005      # a planned stroke whose plate goes deeper than this below its own cut is not run


def rotate(points, pitch):
    """Lip-frame (x, z) points to arm-plane (r, z) offsets."""
    c, s = np.cos(pitch), np.sin(pitch)
    return np.stack([c*points[..., 0]+s*points[..., 1], -s*points[..., 0]+c*points[..., 1]], -1)


def plate_intrusion(pose, config, ground, grid=.002):
    """How far the bucket's underside and back go below the ground its leading edge has cut.

    `pose` is (N, 3+) lip poses [r, z, pitch] in one arm plane, in time order. `ground` is the
    terrain before the stroke: one height for flat ground, or an (M, 2) array of (radius,
    height). Returns the depth per sample in metres (0 for a clean cut).
    """
    length, _, height = config["excavator"]["bucket_size_m"]
    thick = config["excavator"]["wall_thickness_m"]
    lead = np.array([-thick/2, -thick])
    body = np.concatenate([np.stack([np.linspace(.02, length+thick, 14), np.full(14, -thick)], 1),
                           np.stack([np.full(10, length+thick), np.linspace(-thick, height, 10)], 1)])
    r0 = pose[:, 0].min()-.6
    centres = r0+grid*np.arange(int((np.ptp(pose[:, 0])+1.2)/grid)+1)
    ground = np.asarray(ground, dtype=float)
    ground = np.full(len(centres), float(ground)) if ground.ndim == 0 else np.interp(centres, ground[:, 0], ground[:, 1])
    depth, last = np.zeros(len(pose)), None
    for k, (r, z, pitch) in enumerate(pose[:, :3]):
        points = rotate(body, pitch)+[r, z]
        depth[k] = max(0., (np.interp(points[:, 0], centres, ground)-points[:, 1]).max())
        edge = rotate(lead, pitch)+[r, z]
        for point in ([edge] if last is None else np.linspace(last, edge, max(2, int(abs(edge[0]-last[0])/grid)+2))):
            index = int(round((point[0]-r0)/grid))
            ground[index] = min(ground[index], point[1])
        last = edge
    return depth


def lip_track(end_radius, run, bottom_z, top_z, reach, *, entry_rad=ENTRY_RAD):
    """Dense lip track (r, z): straight entry, fillet, level run to `end_radius`, then the rising arc.

    Returns the points and the index of the corner where the level run ends.
    """
    drop = max(top_z+START_ABOVE_M-bottom_z, .02)                   # a run above the ground behind it still starts a little higher
    angle = min(entry_rad, np.arccos(max(-1., 1-drop/FILLET_M)))     # a shallow stroke needs less than the full entry angle
    a = np.linspace(-angle, 0., 30)
    fillet = np.stack([end_radius+run-FILLET_M*np.sin(a), bottom_z+FILLET_M*(1-np.cos(a))], 1)
    rest = drop-FILLET_M*(1-np.cos(angle))
    line = fillet[0]+np.linspace(1., 0., 40)[:-1, None]*np.array([rest/np.tan(angle), rest]) if rest > 1e-6 else np.zeros((0, 2))
    level = np.stack([np.linspace(end_radius+run, end_radius, 40)[1:], np.full(39, bottom_z)], 1)
    b = np.linspace(0., PIVOT_RAD, 40)[1:]
    arc = np.stack([end_radius+reach*(1-np.cos(b)), bottom_z+reach*np.sin(b)], 1)
    points = np.concatenate([line, fillet, level, arc])
    return points, len(line)+len(fillet)+len(level)-1


def heel_pitch(points, reach, *, start=0):
    """Pitch that puts the heel on the lip track, optionally for just its suffix."""
    step = points[0]-points[1]
    back = points[0]+step/np.linalg.norm(step)*np.linspace(1.5*reach, 0, 60)[:-1, None]
    full = np.concatenate([back, points])
    pitch = []
    for k in range(len(back)+start, len(full)):
        distance = np.linalg.norm(full[:k]-full[k], axis=1)
        j = np.flatnonzero(distance >= reach)[-1]
        weight = (reach-distance[j+1])/(distance[j]-distance[j+1]) if j+1 < k and distance[j] > distance[j+1] else 0.
        heel = full[j+1]+weight*(full[j]-full[j+1]) if j+1 < k else full[j]
        pitch.append(-np.arctan2(heel[1]-full[k, 1], heel[0]-full[k, 0]))
    return np.array(pitch)-CLEARANCE_RAD


def fit_points(samples, count, weights=(1., 1., .15)):
    """Control points of one clamped cubic B-spline phase through dense (r, z, pitch) samples."""
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(samples*weights, axis=0), axis=1))]
    knots = np.r_[np.zeros(4), np.linspace(0, 1, count-2)[1:-1], np.ones(4)]
    basis = BSpline.design_matrix(length/length[-1], knots, 3).toarray()
    inner = np.linalg.lstsq(basis[:, 1:-1], samples-basis[:, :1]*samples[:1]-basis[:, -1:]*samples[-1:], rcond=None)[0]
    return np.concatenate([samples[:1], inner, samples[-1:]])


def cycle(config, action, top_z, durations=(2.5, 3., 3., 3., 2.5, 3.5), *, include_dump=True, entry_rad=ENTRY_RAD):
    """Phases of one approach, cut, curl, swing, dump and return for a dig action.

    `top_z` is the highest ground along the stroke; the lip starts `START_ABOVE_M` above it.
    The cycle starts and ends at the park pose. The dump is a bucket rotation about a wrist
    held over the centre of the spoil zone.
    """
    yaw, end_radius, run, bottom_z = [float(action[key]) for key in ACTION]
    arm, site = config["excavator"], config["site"]
    length, _, height = arm["bucket_size_m"]
    reach = length+arm["wall_thickness_m"]
    park = np.array(config["motion"]["park_pose"], dtype=float)
    points, corner = lip_track(end_radius, run, bottom_z, top_z, reach, entry_rad=entry_rad)
    dense = np.column_stack([points, heel_pitch(points, reach)])
    up = dense[-1]+np.linspace(0, 1, 15)[1:, None]*[0., LIFT_M, 0.]
    blend = np.linspace(0, 1, 30)[1:, None]
    out = up[-1]+(3*blend**2-2*blend**3)*(park[:3]-up[-1])
    cut = fit_points(dense[:corner+1], 7)
    curl = fit_points(np.concatenate([dense[corner:], up, out]), 7)
    carry = [*park[:3].tolist(), yaw]
    rows = lambda samples, angle: [[*map(float, row), float(angle)] for row in samples]
    approach, cut_time, curl_time, swing, dump_time, back = durations
    phases = [{"name": "approach", "duration_s": approach, "points": [park.tolist(), [.9, .62, float(.5*cut[0, 2]), .5*yaw], [*map(float, cut[0]), yaw]]},
            {"name": "cut", "duration_s": cut_time, "points": rows(cut, yaw)},
            {"name": "curl", "duration_s": curl_time, "points": rows(curl, yaw)}]
    if not include_dump:
        return phases
    spoil = np.asarray(config["target"]["spoil"]["center_xy_m"])-arm["swing_axis_xy_m"]
    dump_yaw, wrist = float(np.arctan2(spoil[1], spoil[0])), np.array([np.hypot(*spoil)-.02, site["floor_z_m"]+site["bed_height_m"]+.4])
    dump = [[*map(float, wrist-rotate(np.array([length, height]), pitch)), float(pitch), dump_yaw] for pitch in (park[2], .4, -.4, -1.2)]
    return phases+[{"name": "swing", "duration_s": swing, "points": [carry, [.75, .8, float(park[2]), yaw+.4*(dump_yaw-yaw)], dump[0]]},
            {"name": "dump", "duration_s": dump_time, "dwell_s": 1., "points": dump},
            {"name": "return", "duration_s": back, "dwell_s": .5, "points": [dump[-1], [.9, .7, 0., .5*dump_yaw], park.tolist()]}]


def cycle_without_dump(config, action, top_z, start_yaw=0., *, entry_rad=ENTRY_RAD):
    """Approach, cut and curl of `cycle`, with no swing, dump or return.

    The cycle starts at the park pose turned to `start_yaw`, where the previous cycle ended, and
    ends at the park pose turned to the action's yaw with the load in the bucket. The caller then
    takes the load out of the simulation (`Episode.remove_particles`).
    """
    approach, cut, curl = cycle(config, action, top_z, include_dump=False, entry_rad=entry_rad)
    yaw = float(action["yaw_rad"])
    approach["points"][0][3], approach["points"][1][3] = float(start_yaw), .5*(start_yaw+yaw)
    return [approach, cut, curl]


EARLY_CURL_EXIT_SPACING_M = .010
EARLY_CURL_ARC_INWARD_LIMIT_M = .010


def early_curl_arc(cut, local, carry, reach):
    """Original escape arc, using the cut prefix as the heel's preceding track."""
    pose = cut[local]
    angle = np.linspace(0., PIVOT_RAD, 40)[1:]
    arc = pose[:2]+reach*np.stack([1-np.cos(angle), np.sin(angle)], axis=1)
    back = cut[0, :2]+reach*np.array([np.cos(cut[0, 2]+CLEARANCE_RAD), -np.sin(cut[0, 2]+CLEARANCE_RAD)])
    track = np.vstack([back, cut[:local+1, :2], arc])
    pitches = heel_pitch(track, reach, start=len(track)-len(arc))
    dense = np.vstack([pose[:3], np.column_stack([arc, pitches])])
    up = dense[-1]+np.linspace(0, 1, 15)[1:, None]*[0., LIFT_M, 0.]
    blend = np.linspace(0, 1, 30)[1:, None]
    out = up[-1]+(3*blend**2-2*blend**3)*(carry[:3]-up[-1])
    return np.column_stack([fit_points(np.concatenate([dense, up, out]), 7), np.full(7, pose[3])])


def escape_lip_clear(poses, top, inner_end, inward_limit):
    below = poses[poses[:, 1] < top]
    return (np.all(below[:, 0] >= inner_end-1e-12) and
            np.all(below[:, 0] >= poses[0, 0]-inward_limit-1e-12))


def early_curl_branches(reference, config):
    """Prefer the original arc at each exit, with a checked vertical lift fallback.

    The arc may move inward up to 10 mm below the stroke top, but never past
    the cut's inner end. Lifts search 5% closing steps at three heights, as
    before. Both shapes check the body against the cut-so-far and pass unchanged
    motion.build gates. Retry the whole stroke at 4/3 duration only if a rate
    rejection costs an exit or reduces the fallback lift's closing fraction.
    """
    from . import motion
    from .machine import world_point
    start = time.perf_counter()
    if reference["phase_names"] != ["approach", "cut", "curl"]:
        return {"branches": [], "rejected": [], "curl_duration_s": None, "build_seconds": 0.}
    first, last, finish = reference["deadline_steps"]
    cut = reference["pose"][first:last+1]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(world_point(cut, config), axis=0), axis=1))]
    spacing = EARLY_CURL_EXIT_SPACING_M-np.diff(distance).max()
    assert spacing > 0., "Cut samples are more than 10 mm apart"
    exits = np.unique(np.r_[0, np.searchsorted(distance, np.arange(spacing, distance[-1], spacing), side="right")-1])
    carry = np.asarray(config["motion"]["park_pose"]).copy()
    carry[3] = cut[0, 3]
    top, inner_end = cut[0, 1]-START_ABOVE_M, cut[-1, 0]
    length, _, height = config["excavator"]["bucket_size_m"]
    thick, grid = config["excavator"]["wall_thickness_m"], .002
    body = np.concatenate([np.stack([np.linspace(.02, length+thick, 14), np.full(14, -thick)], 1),
                           np.stack([np.full(10, length+thick), np.linspace(-thick, height, 10)], 1)])
    # Rasterize the leading edge exactly as plate_intrusion does, including
    # samples between control frames. The grid origin depends on each escape.
    edge = rotate(np.array([-thick/2, -thick]), cut[:, 2])+cut[:, :2]
    counts = np.maximum(2, (np.abs(np.diff(edge[:, 0]))/grid).astype(int)+2)
    ends = np.r_[1, 1+np.cumsum(counts)]
    segments = np.repeat(np.arange(len(counts)), counts)
    weights = (np.arange(counts.sum())-np.repeat(ends[:-1]-1, counts))/(counts[segments]-1)
    trace = np.concatenate([edge[:1], edge[segments]+weights[:, None]*np.diff(edge, axis=0)[segments]])
    candidates = []
    for local in exits:
        pose = cut[local]
        lift = pose.copy()
        r0 = min(pose[0], carry[0])-.6
        centres = r0+grid*np.arange(int((max(cut[0, 0], carry[0])-r0+.6)/grid)+1)
        ground = np.full(len(centres), cut[0, 1]-START_ABOVE_M)
        prefix = trace[:ends[local]]
        np.minimum.at(ground, np.rint((prefix[:, 0]-r0)/grid).astype(int), prefix[:, 1])
        # The lower lifts preserve exits near full reach. All three heights
        # stay at least at the entry clearance before retraction can start.
        lifts = []
        for extra_lift in (0., LIFT_M, 2*LIFT_M):
            lift[1] = max(cut[0, 1], pose[1])+extra_lift
            points = np.array([pose, lift, lift, lift, lift+(carry-lift)/3,
                               lift+2*(carry-lift)/3, carry])
            lifts.append(points)
        arc = early_curl_arc(cut, local, carry, length+thick)
        candidates.append((int(first+local), float(distance[local]/distance[-1]), arc, lifts, centres, ground))
    # One common duration per world is required by the device clock. Retry rate
    # failures at 4/3 duration; geometry failures instead try less closing.
    nominal_steps = finish-np.flatnonzero(reference["phase"] == 1)[-1]
    rate_errors = ("speed violation", "acceleration violation", "pitch rate violation")
    for steps in (nominal_steps, int(np.ceil(4*nominal_steps/3))):
        duration = steps*config["simulation"]["control_dt_s"]
        t = np.linspace(0., 1., steps+1)
        basis = BSpline.design_matrix(t**3*(10-15*t+6*t*t),
                                      np.r_[np.zeros(4), [.25, .5, .75], np.ones(4)], 3)
        pitch_weights = np.array([0., 1., 1., 1., 2/3, 1/3, 0.])
        blend = basis@pitch_weights
        branches, rejected, rate_limited = [], [], False
        for step, fraction, arc, lifts, centres, ground in candidates:
            poses = basis@arc
            body_points = rotate(body[None], poses[:, 2, None])+poses[:, None, :2]
            intrusion = np.max(np.interp(body_points[..., 0], centres, ground)-body_points[..., 1])
            arc_rate_limited = False
            if (intrusion <= PLATE_INTRUSION_LIMIT_M-1e-5 and
                    escape_lip_clear(poses, top, inner_end, EARLY_CURL_ARC_INWARD_LIMIT_M)):
                try:
                    branch = motion.build([{"name": "curl", "duration_s": duration, "points": arc}], config,
                                          seed=reference["q"][step])
                except AssertionError as error:
                    arc_rate_limited = any(kind in str(error) for kind in rate_errors)
                else:
                    branches.append({"exit_step": step, "cut_fraction": fraction, "shape": "arc", "reference": branch})
                    continue

            best, rate_closing = None, -1.
            reason = "Escape body intrusion"
            for points in lifts:
                poses = basis@points
                if not escape_lip_clear(poses, top, inner_end, 0.):
                    reason = "Escape lip overrun"
                    continue
                exit_body = rotate(body, points[0, 2])+points[0, :2]
                lifted_body = rotate(body[None], poses[:, 2, None])+poses[:, None, :2]
                closing = carry[2]-points[0, 2]
                for closing_fraction in np.linspace(1., 0., 21):
                    # Ties retain the lower lift. Failures below an already
                    # passing fraction cannot cost closing or require a retry.
                    if best is not None and closing_fraction <= best["closing_fraction"]:
                        break
                    poses[:, 2] = basis@points[:, 2]+closing_fraction*closing*blend
                    body_points = rotate(body[None], poses[:, 2, None])+poses[:, None, :2]
                    # Protect banks behind the bucket up to the steepest
                    # template entry, bounded by the fixed-pitch retraction.
                    safe_height = np.minimum(lifted_body[..., 1], exit_body[:, 1]+
                        np.tan(np.radians(50.))*np.maximum(body_points[..., 0]-exit_body[:, 0], 0.))
                    if np.min(body_points[..., 1]-safe_height) < -1e-12:
                        continue
                    intrusion = np.max(np.interp(body_points[..., 0], centres, ground)-body_points[..., 1])
                    if intrusion > PLATE_INTRUSION_LIMIT_M-1e-5:
                        continue
                    controls = points.copy()
                    controls[:, 2] += closing_fraction*closing*pitch_weights
                    try:
                        branch = motion.build([{"name": "curl", "duration_s": duration, "points": controls}], config,
                                              seed=reference["q"][step])
                    except AssertionError as error:
                        reason = str(error)
                        if any(kind in reason for kind in rate_errors):
                            rate_closing = max(rate_closing, closing_fraction)
                        continue
                    best = {"exit_step": step, "cut_fraction": fraction, "shape": "lift", "reference": branch,
                            "closing_fraction": float(closing_fraction), "lift_pitch_rad": float(controls[1, 2]),
                            "lift_height_m": float(controls[1, 1])}
                    break
            if best is None:
                rate_limited |= rate_closing >= 0. or arc_rate_limited
                rejected.append({"exit_step": step, "reason": reason})
            else:
                branches.append(best)
                rate_limited |= rate_closing > best["closing_fraction"]
        if not rate_limited:
            break
    return {"branches": branches, "rejected": rejected, "curl_duration_s": duration,
            "build_seconds": time.perf_counter()-start}


def branched_reference(reference, branch):
    """One selected prefix and curl, with ordinary contiguous motion indices."""
    exit_step, curl = branch["exit_step"], branch["reference"]
    result = dict(reference)
    for key in ("pose", "velocity", "acceleration", "q", "qd", "cylinder_lengths", "cylinder_speeds"):
        result[key] = np.concatenate([reference[key][:exit_step+1], curl[key][1:]])
    result["times"] = np.arange(len(result["pose"]))*reference["times"][1]
    result["phase"] = np.r_[reference["phase"][:exit_step+1], np.full(len(curl["times"])-1, 2)]
    result["deadline_steps"] = np.array([reference["deadline_steps"][0], exit_step, len(result["times"])-1])
    result["phase_end_steps"] = result["deadline_steps"]
    return result
