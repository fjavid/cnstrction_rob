"""Planar +Y joints, world Z up, bucket lip and geometric cylinder transmission."""

import numpy as np


def rotate_y(points, angle):
    p = np.asarray(points)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c*p[..., 0]+s*p[..., 2], np.broadcast_to(p[..., 1], np.shape(c*p[..., 0])),
                     -s*p[..., 0]+c*p[..., 2]], axis=-1)


def joint_origins(q, config):
    q = np.asarray(q)
    lengths = config["excavator"]["link_lengths_m"]
    base = np.broadcast_to(config["excavator"]["base_pose_xyz_m"], q.shape)
    elbow = base+rotate_y([lengths[0], 0, 0], q[..., 0])
    wrist = elbow+rotate_y([lengths[1], 0, 0], q[..., 0]+q[..., 1])
    return np.stack([base, elbow, wrist], axis=-2)


def forward(q, config):
    """Tool pose [world x, world z, unwrapped pitch]; tool is cutting lip."""
    q = np.asarray(q)
    length, _, height = config["excavator"]["bucket_size_m"]
    pitch = q.sum(axis=-1)
    tip = joint_origins(q, config)[..., 2, :]+rotate_y([-length, 0, -height], pitch)
    return np.stack([tip[..., 0], tip[..., 2], pitch], axis=-1)


def tool_jacobian(q, config):
    origins = joint_origins(q, config)
    pose = forward(q, config)
    tip = np.stack([pose[..., 0], np.zeros_like(pose[..., 0]), pose[..., 1]], axis=-1)
    lever = tip[..., None, :]-origins
    return np.stack([lever[..., 2], -lever[..., 0], np.ones_like(lever[..., 0])], axis=-2)


def inverse(poses, config, seed=None):
    """Choose a feasible continuous elbow branch; reject singular/unreachable paths."""
    poses = np.atleast_2d(poses)
    arm = config["excavator"]
    a, b = arm["link_lengths_m"]
    length, _, height = arm["bucket_size_m"]
    xyz = np.column_stack([poses[:, 0], np.zeros(len(poses)), poses[:, 1]])
    wrist = xyz+rotate_y([length, 0, height], poses[:, 2])
    delta = wrist-np.array(arm["base_pose_xyz_m"])
    cosine = (delta[:, 0]**2+delta[:, 2]**2-a*a-b*b)/(2*a*b)
    assert np.all(np.abs(cosine) < 1-1e-5), "Unreachable or near-singular tool path"
    limits = np.array(arm["joint_limits_rad"])
    candidates = []
    for branch in [1, -1]:
        q1 = branch*np.arccos(cosine)
        q0 = np.arctan2(-delta[:, 2], delta[:, 0])-np.arctan2(b*np.sin(q1), a+b*np.cos(q1))
        q = np.unwrap(np.column_stack([q0, q1, poses[:, 2]-q0-q1]), axis=0)
        if np.all((q >= limits[:, 0]) & (q <= limits[:, 1])):
            candidates.append(q)
    assert candidates, "No continuous IK branch satisfies joint limits"
    seed = np.asarray(seed if seed is not None else arm["ik_seed_rad"])
    return min(candidates, key=lambda q: np.linalg.norm(q[0]-seed))


def cylinder_geometry(q, config):
    """Independent pin-to-pin lengths and diagonal d(length)/dq, in m/rad."""
    q = np.asarray(q)
    hyd = config["hydraulics"]
    parent, child = np.array(hyd["parent_pins_m"]), np.array(hyd["child_pins_m"])
    rotated = rotate_y(child, q)
    delta = rotated-parent
    length = np.linalg.norm(delta, axis=-1)
    derivative = np.stack([rotated[..., 2], np.zeros_like(q), -rotated[..., 0]], axis=-1)
    jacobian = np.sum(delta*derivative, axis=-1)/length
    assert np.all(np.abs(jacobian) >= hyd["minimum_moment_arm_m"]), "Cylinder near toggle/singular transmission"
    return length, jacobian
