"""Deterministic baseline: remove the soil in the hole, far end first.

The rule digs only inside the bottom footprint, and it reads the soil there as the metric does
(spec section 4): solid ground above the hole bottom and loose soil lying on it both count. Side
slopes inside the allowed top footprint may form as the soil lets them, so soil there is not dug.
Every stroke pushes some soil ahead of the lip toward the machine and to the sides; the stroke
ends far enough inside the allowed top footprint that the soil pushed ahead of it stays inside.
In the third pilot episode, strokes that skimmed heaps in the ring around the hole carried almost
nothing and pushed 0.8 kg per stroke onto protected ground, so the rule does not try. The rule
reads the measured terrain only. It has no model of the soil and gets no resets: each stroke is
chosen from the terrain the previous cycles left.
"""

import numpy as np

from .dig import ACTION

# Measured in the single-stroke pilots: a run longer than the 0.265 m plate ends with the plate level,
# so the curl turns the bucket about its heel; with the lip 6 cm deep it had 7.7 to 7.9 kg in the bucket
# against 4.9 kg for a 0.16 m run (`results/earth_hole/pilot/strokes.json`).
RUN_MAX_M, RUN_MIN_M = .26, .06
LIP_DEPTH_MAX_M = .075
# Measured in the single-cycle pilots: under a level run the settled ground reads 36 to 49 mm
# below the lip path at the nominal setting (43 to 51 mm at 8 particles per cell). 25 mm of that
# is the bottom plate; the rest is the plate's clearance angle and loosened soil reading low.
GROUND_BELOW_LIP_M = .04
# Measured in the single-stroke pilots from flat ground: soil the bucket pushes without carrying it
# ends up to 0.14 m nearer the machine than the end of the level run (5th percentile of its radius).
PUSH_MARGIN_M = .15
MINIMUM_VOLUME_M3 = 2e-4
SHIFTS_M = (0., .03, -.03, .06, -.06)      # a stroke the reference builder rejects is tried again shifted along the radius
BIN_M = .01
# The run takes the farthest window holding at least this share of what the best window holds.
WINDOW_SHARE = .9


def excess_height(fields, target, config):
    """Soil to dig next per metric column [m]: zero outside the bottom footprint.

    Inside it, the larger of the solid ground's height above the hole bottom and the thickness
    the soil in the required region C would have at bulk density, loose soil included, when that
    is more than the bottom height tolerance.
    """
    weights, dx = fields["weights"], fields["grid"]["spacing"]
    in_hole = weights["bottom_footprint"] >= .5
    occupied = (weights["required"]*np.clip(fields["final_ratio"], 0, 1)).sum(axis=2)*dx
    thickness = np.maximum(fields["final_surface"]-target["bottom_z_m"], occupied)
    return np.where(in_hole & (thickness > config["tolerances"]["bottom_height_m"]), thickness, 0.)


def next_actions(fields, target, config):
    """Candidate dig actions for the next cycle, best first; empty when too little is left.

    The work is `excess_height`. The swing angle is the one whose bucket-wide strip holds the
    most of that excess. Along the strip, a window as long as the longest level run slides over
    the excess. The stroke takes the farthest window that holds at least `WINDOW_SHARE` of what
    the best window holds, so a long run takes in most of the work and the far part goes first.
    The run covers the excess inside that window. The run ends
    at least `PUSH_MARGIN_M` inside the near edge of the allowed top footprint along the strip.
    The lip rides `GROUND_BELOW_LIP_M` above the hole bottom, and no
    deeper than `LIP_DEPTH_MAX_M` under the ground it runs through. Each candidate is (action, top_z,
    profile): `top_z` is the highest ground behind the start of the level run, which the entry
    has to clear, and `profile` is the (radius, height) of the highest ground across the strip,
    for `dig.plate_intrusion`.
    """
    if "cylinder_fill_fraction" in config["tolerances"]:
        return cylinder_actions(fields, target, config)
    arm, weights, surface = config["excavator"], fields["weights"], fields["final_surface"]
    dx = fields["grid"]["spacing"]
    work = excess_height(fields, target, config)
    if work.sum()*dx**2 < MINIMUM_VOLUME_M3:
        return []
    x, y = np.meshgrid(weights["x"], weights["y"], indexing="ij")
    angle = np.arctan2(y-arm["swing_axis_xy_m"][1], x-arm["swing_axis_xy_m"][0])
    best = None
    for yaw in np.linspace(angle[work > 0].min(), angle[work > 0].max(), 9):
        band, along = strip(fields, float(yaw), config)
        volume = float((work*band).sum()*dx**2)
        if best is None or volume > best[0]+1e-9:
            best = (volume, float(yaw), band, along)
    volume, yaw, band, along = best
    if volume < MINIMUM_VOLUME_M3:
        return []
    which, centres, profile = strip_profile(surface, band, along)
    count = len(centres)
    per_bin = np.bincount(which[band], weights=(work*dx**2)[band], minlength=count)
    length = round(RUN_MAX_M/BIN_M)
    windows = np.convolve(per_bin, np.ones(length), mode="full")[length-1:]        # windows[j] holds bins j to j+length-1
    j = np.flatnonzero(windows >= WINDOW_SHARE*windows.max())[-1]
    held = np.flatnonzero(per_bin[j:j+length] > 0)+j
    far = float(centres[held[-1]]+BIN_M/2)
    run = float(np.clip(far-(centres[held[0]]-BIN_M/2), RUN_MIN_M, RUN_MAX_M))
    nearest_end = float(along[band & (weights["top_footprint"] >= .5)].min())+PUSH_MARGIN_M
    candidates = []
    for shift in SHIFTS_M:
        start, end = far+shift, far+shift-run
        if end < nearest_end-1e-9:
            end = nearest_end
            start = max(start, end+RUN_MIN_M)
        over_run = band & (along >= end) & (along <= start)
        if not (over_run & (work > 0)).any():
            continue                                    # clamping moved the run off the soil it was for
        lip_z = max(target["bottom_z_m"]+GROUND_BELOW_LIP_M, float(surface[over_run].mean())-LIP_DEPTH_MAX_M)
        top = entry_top(profile, start, lip_z)
        action = dict(zip(ACTION, [yaw, end, start-end, lip_z]))
        if all(action != other for other, _, _ in candidates):
            candidates.append((action, top, profile))
    return candidates


# The taper bounds bites on flat floor sweeps. Its fit to 71 GPU strokes and
# five probes is weak (5.10 mm RMS error), not a cut-deadline error bound.
# cylinder_episode's adaptive load gate applies at every depth. Job 12373525 executed
# six strokes ending at 0.61 to 0.62 m (lips 75 to 140 mm under grade, cut
# errors 13.5 to 25.5 mm). Other near-range ends and deeper near-range lips
# were not executed on the GPU.
DEEP_BITE_REFERENCE_DEPTH_M = .12
DEEP_BITE_MAX_M = .017


# GPU diagnosis: heap run-in was 31 to 128 mm; dense lateral toes must stay
# within 15 to 35 mm of the cylinder edge. Sweep plus dilation gives 130 mm
# near clearance and 50 mm lateral/far clearance at the cylinder bottom.
CYLINDER_FLOOR_SWEEP_M = .08
CYLINDER_FLOOR_DILATION_M = .05


def cylinder_floor_weights(grid, target, config):
    """Fractional grid coverage of the swept and dilated circular floor."""
    from .target import coverage

    dx = grid["spacing"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*dx for a in (0, 1)]
    plan = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    centre = np.asarray(target["footprint"]["center_xy_m"])
    toward = np.asarray(config["excavator"]["swing_axis_xy_m"])-centre
    toward = toward/np.linalg.norm(toward)
    offset = plan-centre
    along = np.clip(offset @ toward, 0, CYLINDER_FLOOR_SWEEP_M)
    distance = np.linalg.norm(offset-along[..., None]*toward, axis=-1)
    radius = target["footprint"]["size_m"][0]/2+CYLINDER_FLOOR_DILATION_M
    return coverage(distance-radius, dx)


def cylinder_bite_ground(surface, interior, wide, grade):
    """Clipped interior median and outer-band 90th percentile for one run."""
    return (float(np.median(np.minimum(surface[interior], grade))),
            float(np.percentile(np.minimum(surface[wide], grade), 90)))


def cylinder_actions(fields, target, config):
    """Cylinder runs, each followed by shallower/lower-entry retries.

    Heights come from cylinder_fill. Clip the bite reference at original grade
    so spoil heaps do not raise it. Entry and plate checks still see the heaps.
    The episode owns the 2% stop. There is no legacy minimum-volume cutoff here.
    Work on the enlarged floor. Measure the bite from the interior median,
    bounded to 75 mm below the wide band's 90th percentile.
    The search ceiling never forces a deeper bite. The episode scores the first
    buildable retry of every run; deeper lips and higher entries are tried first.
    """
    from .dig import lip_track

    grid, surface = fields["grid"], fields["final_surface"]
    dx = grid["spacing"]
    x, y = [grid["lo"][a]+(np.arange(grid["shape"][a])+.5)*dx for a in (0, 1)]
    strips = {"weights": {"x": x, "y": y}}
    # cylinder_fill's two height arrays cover the whole grid, before its
    # footprint weights are applied. Reuse their exact vertical definitions.
    work = cylinder_floor_weights(grid, target, config)*np.maximum(
        fields["cylinder_surface_height"], fields["cylinder_occupied_height"])
    if not (work > 0).any():
        return []
    centre = np.asarray(target["footprint"]["center_xy_m"])-config["excavator"]["swing_axis_xy_m"]
    bearing = float(np.arctan2(centre[1], centre[0]))
    half_angle = float(np.arcsin(target["footprint"]["size_m"][0]/(2*np.linalg.norm(centre))))
    yaws = np.linspace(bearing-half_angle, bearing+half_angle, 9)
    if abs(bearing) <= half_angle:
        yaws = np.unique(np.r_[yaws, 0.])
    ranked = []
    for yaw in yaws:
        band, along = strip(strips, float(yaw), config)
        ranked.append((float((work*band).sum()*dx**2), float(yaw), band, along))
    candidates, seen = [], set()
    for volume, yaw, band, along in sorted(ranked, key=lambda row: -row[0]):
        if volume <= 0:
            continue
        which, centres, profile = strip_profile(surface, band, along)
        # Entry and plate checks include the outside of both side walls.
        arm = config["excavator"]
        wide = dict(config, excavator=dict(arm, bucket_size_m=[arm["bucket_size_m"][0],
                    arm["bucket_size_m"][1]+2*arm["wall_thickness_m"], arm["bucket_size_m"][2]]))
        wide_band, _ = strip(strips, yaw, wide)
        _, _, profile = strip_profile(surface, wide_band, along)
        per_bin = np.bincount(which[band], weights=(work*dx**2)[band], minlength=len(centres))
        length = round(RUN_MAX_M/BIN_M)
        windows = np.convolve(per_bin, np.ones(length), mode="full")[length-1:]
        j = np.flatnonzero(windows >= WINDOW_SHARE*windows.max())[-1]
        held = np.flatnonzero(per_bin[j:j+length] > 0)+j
        far = float(centres[held[-1]]+BIN_M/2)
        run = float(np.clip(far-(centres[held[0]]-BIN_M/2), RUN_MIN_M, RUN_MAX_M))
        lower = target["bottom_z_m"]+max(-.04, config["search"]["lip_above_bottom_m"][0])
        # A narrow apron heap still needs a plate-length stroke to curl near
        # the machine. Extend behind it without moving the intended near end.
        runs = [(far, run)]
        if run < RUN_MAX_M-1e-12:
            runs.append((far+RUN_MAX_M-run, RUN_MAX_M))
        for run_start, run in runs:
            for shift in (*SHIFTS_M, -.09, -.12, -.15, -.18):
                start, end = run_start+shift, run_start+shift-run
                over_run = wide_band & (along >= end) & (along <= start)
                if not (over_run & band & (work > 0)).any():
                    continue
                ground, shoulder = cylinder_bite_ground(surface, over_run & band, over_run, target["surface_z_m"])
                depth = target["surface_z_m"]-ground
                largest_bite = float(np.interp(depth, [0., DEEP_BITE_REFERENCE_DEPTH_M],
                                              [LIP_DEPTH_MAX_M, DEEP_BITE_MAX_M]))
                bites = [largest_bite, *(bite for bite in (.05, .03, .01) if bite < largest_bite)]
                # Lighter runs can meet the load gate at any depth, including
                # when the floor or 75 mm guard raises the lip above the median.
                bites.extend((-.02, -.05))
                for bite in bites:
                    lip = max(ground-bite, shoulder-LIP_DEPTH_MAX_M, lower)
                    action = dict(zip(ACTION, [yaw, end, run, lip]))
                    top0 = entry_top(profile, start, lip)
                    entries = np.arange(top0, lip-.05, -.02)
                    if bite < 0 and not len(entries):
                        entries = [top0]  # still try a lip above all the entry ground
                    for top in entries:
                        key = (*action.values(), float(top))
                        if key in seen:
                            continue
                        seen.add(key)
                        candidates.append((action, float(top), profile))
                        first = lip_track(end, run, lip, top, arm["bucket_size_m"][0]+arm["wall_thickness_m"])[0][0]
                        if first[1] < np.interp(first[0], profile[:, 0], profile[:, 1])+.01:
                            break   # the episode records this rejection; do not lower entry further
    return candidates


def strip(fields, yaw, config):
    """Columns under the bucket-wide strip at swing angle `yaw`, and each column's radius along it."""
    arm, weights = config["excavator"], fields["weights"]
    x, y = np.meshgrid(weights["x"], weights["y"], indexing="ij")
    rx, ry = x-arm["swing_axis_xy_m"][0], y-arm["swing_axis_xy_m"][1]
    radius, angle = np.hypot(rx, ry), np.arctan2(ry, rx)
    return (np.abs(radius*np.sin(angle-yaw)) <= arm["bucket_size_m"][1]/2) & (np.cos(angle-yaw) > 0), radius*np.cos(angle-yaw)


def strip_profile(surface, inside, along):
    """Bins of `BIN_M` along the strip: (bin of each column, bin centres, (radius, highest ground) of filled bins)."""
    first = np.floor(along[inside].min()/BIN_M)
    which = (np.floor(along/BIN_M)-first).astype(int)
    count = which[inside].max()+1
    centres = (first+np.arange(count)+.5)*BIN_M
    top_of = np.full(count, -np.inf)
    np.maximum.at(top_of, which[inside], surface[inside])
    filled = np.isfinite(top_of)
    return which, centres, np.stack([centres[filled], top_of[filled]], 1)


def entry_top(profile, start, fallback):
    """Highest ground within 0.45 m behind the start of the level run: what the entry has to clear."""
    behind = (profile[:, 0] >= start) & (profile[:, 0] <= start+.45)
    return float(profile[behind, 1].max()) if behind.any() else fallback


def stroke_for(action, fields, config):
    """(top_z, profile) for an arbitrary dig action on the measured terrain, as `next_actions` gives them."""
    inside, along = strip(fields, action["yaw_rad"], config)
    _, _, profile = strip_profile(fields["final_surface"], inside, along)
    return entry_top(profile, action["end_radius_m"]+action["run_m"], action["bottom_z_m"]), profile
