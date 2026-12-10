"""A smooth bucket-tip trajectory with analytically matching world velocities."""

import numpy as np


def trajectory(times, parameters, config):
    """Return tip positions, y-axis angles, linear and angular velocities.

    Local +x points through the open mouth; +z through the open top. Positive
    rotation about y tips the cutting edge down. Quintic segments have zero
    velocity and acceleration at every phase boundary.
    """
    times = np.asarray(times)
    depth, angle, drag = np.asarray(parameters)
    z_cut = config["bed_size"][2] - depth
    waypoints = np.array([
        [-0.10, 0.0, 0.38, angle],
        [-0.10, 0.0, z_cut, angle],
        [-0.10 + drag, 0.0, z_cut, angle],
        [-0.10 + drag, 0.0, 0.34, -np.pi / 3],
        [-0.10 + drag, 0.0, 0.60, -np.pi / 3],
        [-0.10 + drag, 0.0, 0.60, -np.pi / 3],
    ])
    durations = np.array(config["phase_seconds"])
    ends = config["settle_seconds"] + np.cumsum(durations)
    starts = np.r_[config["settle_seconds"], ends[:-1]]
    index = np.minimum(np.searchsorted(ends, times, side="right"), 4)
    u = np.clip((times - starts[index]) / durations[index], 0, 1)
    blend = u**3 * (10 - 15*u + 6*u*u)
    rate = 30*u*u*(1-u)**2 / durations[index]
    delta = waypoints[index+1] - waypoints[index]
    pose = waypoints[index] + blend[..., None]*delta
    velocity = rate[..., None]*delta
    return pose[..., :3], pose[..., 3], velocity[..., :3], velocity[..., 3]


def motion_arrays(parameters, config):
    duration = config["settle_seconds"] + sum(config["phase_seconds"])
    steps = round(duration/config["dt"])
    assert np.isclose(steps*config["dt"], duration)
    times = np.arange(steps+1)*config["dt"]
    poses, velocities = [], []
    for theta in parameters:
        p, a, v, w = trajectory(times, theta, config)
        q = np.zeros((len(times), 4))
        q[:, 1], q[:, 3] = np.sin(a/2), np.cos(a/2)
        omega = np.zeros_like(v)
        omega[:, 1] = w
        poses.append(np.concatenate([p, q], axis=1))
        velocities.append(np.concatenate([v, omega], axis=1))
    return times, np.stack(poses, axis=1).astype(np.float32), np.stack(velocities, axis=1).astype(np.float32)


def local_points(points, pose):
    """Inverse transform for our y-axis-only bucket rotation (xyzw quaternion)."""
    angle = 2*np.arctan2(pose[4], pose[6])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return (points - pose[:3]) @ rotation


def cavity_mask(points, pose, config):
    local = local_points(points, pose)
    length, width, height = config["bucket_size"]
    return ((local[:, 0] >= -length) & (local[:, 0] <= 0)
            & (np.abs(local[:, 1]) <= width/2)
            & (local[:, 2] >= 0) & (local[:, 2] <= height))
