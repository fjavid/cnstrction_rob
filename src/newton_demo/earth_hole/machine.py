"""Four-joint machine: a swing joint about world +Z carrying the preserved planar arm.

Joint order is (swing, boom, stick, bucket). The arm joints turn about the +Y
axis of the upper structure, so with swing angle yaw the arm plane is spanned by
(cos yaw, sin yaw, 0) and +Z. Task coordinates are (r, z, pitch, yaw): r is the
horizontal distance of the cutting lip from the swing axis, pitch is the bucket
angle inside the arm plane, and the bucket orientation is Rz(yaw) Ry(pitch).
The planar formulas are the preserved 3R ones, applied in the arm plane.
"""

import numpy as np

from newton_demo.earth_articulated import kinematics as planar
from newton_demo.earth_articulated.scene import bucket_boxes
from newton_demo.earth_articulated.scene import mass_properties as arm_mass_properties

JOINTS = ("swing", "boom", "stick", "bucket")


def arm_config(config):
    """The preserved planar-arm view of the machine, with x measured from the swing axis."""
    arm = config["excavator"]
    offset, height = arm["boom_pivot_m"]
    return {"excavator": {**arm, "base_pose_xyz_m": [offset, 0., height],
                          "joint_limits_rad": np.deg2rad(arm["joint_limits_deg"])[1:].tolist(),
                          "ik_seed_rad": arm["ik_seed_rad"][1:]},
            "hydraulics": config["hydraulics"]}


def rotate_z(points, angle):
    p = np.asarray(points, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c*p[..., 0]-s*p[..., 1], s*p[..., 0]+c*p[..., 1], np.broadcast_to(p[..., 2], np.shape(c*p[..., 0]))], axis=-1)


def forward(q, config):
    """Task pose [r, z, pitch, yaw] of the cutting lip."""
    q = np.asarray(q, dtype=float)
    pose = planar.forward(q[..., 1:], arm_config(config))
    return np.concatenate([pose, q[..., :1]], axis=-1)


def world_point(pose, config):
    """World position of the cutting lip for task poses [r, z, pitch, yaw]."""
    pose = np.asarray(pose, dtype=float)
    axis = config["excavator"]["swing_axis_xy_m"]
    return np.stack([axis[0]+pose[..., 0]*np.cos(pose[..., 3]), axis[1]+pose[..., 0]*np.sin(pose[..., 3]),
                     pose[..., 1]], axis=-1)


def task_pose(points, pitch, config):
    """Task pose whose lip is at the given world points; yaw is unwrapped along the path."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    delta = points[:, :2]-config["excavator"]["swing_axis_xy_m"]
    return np.column_stack([np.linalg.norm(delta, axis=1), points[:, 2],
                            np.broadcast_to(pitch, len(points)), np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))])


def inverse(poses, config, seed=None):
    """Joint angles on one continuous elbow branch; asserts on unreachable or singular poses."""
    poses = np.atleast_2d(np.asarray(poses, dtype=float))
    arm = config["excavator"]
    if poses[:, 0].min() < arm["minimum_radius_m"]:
        raise AssertionError("Tool path passes too close to the swing axis")
    limit = np.deg2rad(arm["joint_limits_deg"][0])
    if not np.all((poses[:, 3] >= limit[0]) & (poses[:, 3] <= limit[1])):
        raise AssertionError("Swing limit violation")
    # Keep the preserved planar IK's reach gate active in CPU runs under -O.
    length, _, height = arm["bucket_size_m"]
    wrist = np.column_stack([poses[:, 0], np.zeros(len(poses)), poses[:, 1]])+planar.rotate_y([length, 0, height], poses[:, 2])
    offset, z = arm["boom_pivot_m"]
    delta = wrist-[offset, 0., z]
    a, b = arm["link_lengths_m"]
    cosine = (delta[:, 0]**2+delta[:, 2]**2-a*a-b*b)/(2*a*b)
    if not np.all(np.abs(cosine) < 1-1e-5):
        raise AssertionError("Unreachable or near-singular tool path")
    seed = None if seed is None else np.asarray(seed)[1:]
    try:
        joints = planar.inverse(poses[:, :3], arm_config(config), seed)
    except ValueError as error:  # no admissible IK branch under -O
        raise AssertionError("No continuous IK branch satisfies joint limits") from error
    return np.column_stack([poses[:, 3], joints])


def task_jacobian(q, config):
    """d[r, z, pitch, yaw]/d[swing, boom, stick, bucket], shape (..., 4, 4)."""
    q = np.asarray(q, dtype=float)
    jacobian = np.zeros(q.shape[:-1]+(4, 4))
    jacobian[..., :3, 1:] = planar.tool_jacobian(q[..., 1:], arm_config(config))
    jacobian[..., 3, 0] = 1.
    return jacobian


def point_jacobian(q, config):
    """d(world lip position)/dq, shape (..., 3, 4)."""
    q = np.asarray(q, dtype=float)
    pose, task = forward(q, config), task_jacobian(q, config)
    c, s = np.cos(pose[..., 3]), np.sin(pose[..., 3])
    zero = np.zeros_like(c)
    # Columns are the derivatives with respect to r, z, pitch and yaw.
    by_task = np.stack([np.stack([c, zero, zero, -pose[..., 0]*s], axis=-1),
                        np.stack([s, zero, zero, pose[..., 0]*c], axis=-1),
                        np.stack([zero, zero+1., zero, zero], axis=-1)], axis=-2)
    return by_task@task


def joint_origins(q, config):
    """World positions of the boom, stick and bucket pivots, shape (..., 3, 3)."""
    q = np.asarray(q, dtype=float)
    local = planar.joint_origins(q[..., 1:], arm_config(config))
    axis = config["excavator"]["swing_axis_xy_m"]
    return rotate_z(local, q[..., None, 0])+[axis[0], axis[1], 0.]


def mass_properties(config):
    """Mass, centre of mass (body frame) and inertia about it for the four bodies.

    The upper structure is a uniform box, an assumption with no measured source.
    Its body frame sits on the swing axis at ground height. The arm bodies are
    the preserved ones.
    """
    arm = config["excavator"]
    upper = arm["upper_structure"]
    dims = np.asarray(upper["size_m"], dtype=float)
    mass, com, inertia = arm_mass_properties(config)
    inertia = [np.diag(upper["mass_kg"]/12*(np.sum(dims*dims)-dims*dims)), *inertia]
    assert np.all(np.linalg.eigvalsh(inertia) > 0)
    return (np.r_[upper["mass_kg"], mass], np.vstack([upper["center_m"], com]), np.asarray(inertia))


def swing_inertia(q, config, payload_kg=0.):
    """Moment of inertia of everything that swings, about the swing axis [kg m2].

    A payload is counted as a point mass at the centre of the bucket cavity.
    """
    q = np.asarray(q, dtype=float)
    mass, com, inertia = mass_properties(config)
    upper = config["excavator"]["upper_structure"]
    total = inertia[0][2, 2]+mass[0]*float(np.sum(np.square(upper["center_m"][:2])))
    origins = planar.joint_origins(q[1:], arm_config(config))
    angles = np.cumsum(q[1:])
    for body in range(3):
        c, s = np.cos(angles[body]), np.sin(angles[body])
        # Ry(angle) takes the body frame to the arm plane; z stays the swing axis direction after it.
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        center = origins[body]+rotation@com[body+1]
        total += (rotation@inertia[body+1]@rotation.T)[2, 2]+mass[body+1]*center[0]**2
    if payload_kg:
        length, _, height = config["excavator"]["bucket_size_m"]
        c, s = np.cos(angles[2]), np.sin(angles[2])
        center = origins[2]+np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])@[-length/2, 0, -height/2]
        total += payload_kg*center[0]**2
    return float(total)


def bevel_lip_vertices(vertices, config):
    """Move only the bottom plate's front face, in lip coordinates; keep topology."""
    bevel = config["excavator"].get("lip_bevel")
    if bevel is None:
        return vertices
    thick = config["excavator"]["wall_thickness_m"]
    length, edge = bevel["length_m"], bevel["edge_height_m"]
    assert length >= 0 and 0 < edge <= thick
    vertices = np.asarray(vertices, dtype=float).copy()
    front = np.isclose(vertices[:, 0], -thick/2, rtol=0, atol=1e-9)
    top = front & np.isclose(vertices[:, 2], 0., rtol=0, atol=1e-9)
    bottom = front & np.isclose(vertices[:, 2], -thick, rtol=0, atol=1e-9)
    vertices[top | bottom, 0] -= length
    vertices[top, 2] = -thick+edge
    return vertices


def bucket_corners(config):
    """Outer corners of the bucket in the frame of its lip (the preserved lip coordinates)."""
    corners = np.array([np.asarray(center)+np.asarray(half)*signs for center, half in bucket_boxes(config)
                     for signs in np.stack(np.meshgrid(*[[-1, 1]]*3), -1).reshape(-1, 3)])
    # An internal chamfer keeps the blunt clearance envelope exactly. Only an
    # extension changes the outline used by the reference/floor checks.
    bevel = config["excavator"].get("lip_bevel")
    if bevel is not None and bevel["length_m"] == 0:
        return corners
    return bevel_lip_vertices(corners, config)


def bucket_world_corners(pose, config):
    """World positions of the bucket's outer corners for task poses, shape (N, corners, 3)."""
    pose = np.atleast_2d(np.asarray(pose, dtype=float))
    local = planar.rotate_y(bucket_corners(config)[None], pose[:, None, 2])
    local = local+np.stack([pose[:, 0], np.zeros(len(pose)), pose[:, 1]], axis=-1)[:, None]
    axis = config["excavator"]["swing_axis_xy_m"]
    return rotate_z(local, pose[:, None, 3])+[axis[0], axis[1], 0.]


def transform_points(pose, local):
    """Apply saved body transforms (..., 7) = [position, quaternion xyzw] to a body-frame point."""
    pose, local = np.asarray(pose, dtype=float), np.asarray(local, dtype=float)
    axis, w = pose[..., 3:6], pose[..., 6:7]
    cross = np.cross(axis, local)
    return pose[..., :3]+local+2*w*cross+2*np.cross(axis, cross)
