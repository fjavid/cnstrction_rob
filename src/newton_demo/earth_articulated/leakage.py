"""Detect closed bucket-wall passage by particles present at the lifted hold.

The guard observes particle centers at the caller's sampling cadence. It does
not prove continuous containment, detect passages before the hold, or monitor
particles which enter the cavity after the hold begins.
"""

import numpy as np
import warp as wp


SCOPE = ("Particles inside the actual cavity at the first lifted-hold sample; "
         "full closed outer-plane passage before an observed mouth/top exit. "
         "Sampled detection, not proof of continuous or pre-hold containment. "
         "Open-exit and crossing counts can overlap if an open exit is seen later.")


@wp.kernel
def monitor_hold(index: wp.array[int], hold_step: int, points: wp.array[wp.vec3],
    body_q: wp.array[wp.transform], particles_per_world: int, size: wp.vec3,
    thickness: float, flags: wp.array2d[int]):
    """Flags are (initially inside, observed open exit, closed-wall passage).

    index may be one shared counter or one counter per world. Per-world
    controller clocks preserve the hold phase after selective resets.
    """
    particle = wp.tid()
    world = particle // particles_per_world
    step = index[0]
    if index.shape[0] > 1:
        step = index[world]
    if step >= hold_step:
        local = wp.transform_point(wp.transform_inverse(body_q[3*world+2]), points[particle])
        if step == hold_step:
            inside = (local[0] >= -size[0] and local[0] <= 0.0 and
                      wp.abs(local[1]) <= 0.5*size[1] and
                      local[2] >= -size[2] and local[2] <= 0.0)
            flags[particle, 0] = int(inside)
            flags[particle, 1] = 0
            flags[particle, 2] = 0
        elif flags[particle, 0] != 0:
            # Open exits take precedence when an edge/corner crosses two
            # planes between samples: do not call that an observed wall leak.
            if local[0] < -size[0] or local[2] > 0.0:
                flags[particle, 1] = 1
            if flags[particle, 1] == 0:
                if (local[0] > thickness or local[2] < -size[2]-thickness or
                        wp.abs(local[1]) > 0.5*size[1]+thickness):
                    flags[particle, 2] = 1


@wp.kernel
def reset_flags(mask: wp.array[wp.bool], particles_per_world: int, flags: wp.array2d[int]):
    particle = wp.tid()
    if mask[particle // particles_per_world]:
        flags[particle, 0] = 0
        flags[particle, 1] = 0
        flags[particle, 2] = 0


def summarize_flags(flags, masses, particles_per_world):
    flags = np.asarray(flags).reshape(-1, particles_per_world, 3).astype(bool)
    masses = np.asarray(masses).reshape(-1, particles_per_world)
    assert len(flags) == len(masses)
    rows = []
    for world, (state, mass) in enumerate(zip(flags, masses)):
        row = {"world": world}
        for column, label in enumerate(["initial", "open_exit", "closed_wall_crossing"]):
            row[f"hold_{label}_particle_count"] = int(state[:, column].sum())
            row[f"hold_{label}_mass_kg"] = float(mass[state[:, column]].sum(dtype=float))
        initial_mass = row["hold_initial_mass_kg"]
        row["hold_closed_wall_crossing_mass_fraction"] = (
            row["hold_closed_wall_crossing_mass_kg"]/initial_mass if initial_mass else 0.0)
        row["hold_leakage_check_has_initial_payload"] = initial_mass > 0
        row["hold_leakage_scope"] = SCOPE
        rows.append(row)
    return rows


def _local_points(points, pose):
    delta = np.asarray(points)-pose[:3]
    vector, scalar = pose[3:6], pose[6]
    cross = np.cross(vector, delta)
    return delta-2*scalar*cross+2*np.cross(vector, cross)


def _closed_faces(local, size, thickness):
    length, width, height = size
    return np.column_stack([local[:, 0] > thickness,
        local[:, 2] < -height-thickness,
        local[:, 1] < -width/2-thickness,
        local[:, 1] > width/2+thickness])


def analyze_record(record, config):
    """Offline world-zero evidence from saved particle snapshots, at their cadence."""
    times = np.asarray(record["snapshot_times"])
    points = np.asarray(record["particle_snapshots"])
    masses = np.asarray(record["particle_masses"])[0]
    size = np.asarray(config["excavator"]["bucket_size_m"])
    thickness = config["excavator"]["wall_thickness_m"]
    hold_start = config["simulation"]["settle_s"]+config["trajectory"]["duration_s"]
    first = int(np.searchsorted(times, hold_start-1e-9))
    assert first < len(times), "Recording has no lifted-hold sample"
    body_indices = np.rint(times/config["simulation"]["mpm_dt_s"]).astype(int)
    assert np.allclose(np.asarray(record["body_times"])[body_indices], times, atol=1e-8, rtol=0), "Particle and body snapshot times differ"
    poses = np.asarray(record["body_poses"])[body_indices, 0, 2]
    flags = np.zeros((points.shape[1], 3), dtype=np.int32)
    local = _local_points(points[first], poses[first])
    length, width, height = size
    flags[:, 0] = ((local[:, 0] >= -length) & (local[:, 0] <= 0) &
                  (np.abs(local[:, 1]) <= width/2) &
                  (local[:, 2] >= -height) & (local[:, 2] <= 0))
    events = []
    labels = np.array(["back", "bottom", "negative_y_side", "positive_y_side"])
    for frame in range(first+1, len(times)):
        local = _local_points(points[frame], poses[frame])
        initial = flags[:, 0].astype(bool)
        flags[:, 1] |= initial & ((local[:, 0] < -length) | (local[:, 2] > 0))
        faces = _closed_faces(local, size, thickness)
        crossing = initial & (flags[:, 1] == 0) & faces.any(axis=1)
        for particle in np.flatnonzero(crossing & (flags[:, 2] == 0)):
            events.append({"particle_id": int(particle), "mass_kg": float(masses[particle]),
                "first_observed_time_s": float(times[frame]),
                "outer_faces": "+".join(labels[faces[particle]]),
                "local_x_m": float(local[particle, 0]), "local_y_m": float(local[particle, 1]),
                "local_z_m": float(local[particle, 2])})
        flags[:, 2] |= crossing
    result = summarize_flags(flags, masses, len(masses))[0]
    result.update(configured_hold_start_s=float(hold_start), sampled_hold_start_s=float(times[first]),
        last_sample_s=float(times[-1]), hold_sample_count=len(times)-first,
        maximum_snapshot_interval_s=float(np.max(np.diff(times))) if len(times) > 1 else 0.0,
        events=events)
    return result


if __name__ == "__main__":
    import argparse
    import csv
    import json
    from pathlib import Path
    from newton_demo.common import write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run/"config.json").read_text())
    with np.load(args.run/"trajectory.npz") as archive:
        record = {key: archive[key] for key in ["snapshot_times", "particle_snapshots",
                  "particle_masses", "body_times", "body_poses"]}
    result = analyze_record(record, config)
    output = args.output or args.run/"leakage"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"summary.json", result)
    # An empty result still replaces an earlier crossing CSV with its header.
    with (output/"crossings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["particle_id", "mass_kg", "first_observed_time_s",
            "outer_faces", "local_x_m", "local_y_m", "local_z_m"])
        writer.writeheader()
        writer.writerows(result["events"])
    print(json.dumps({key: value for key, value in result.items() if key != "events"}, indent=2))
