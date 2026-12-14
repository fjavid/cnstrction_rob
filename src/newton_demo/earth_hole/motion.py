"""Cycle references in task coordinates (r, z, pitch, yaw).

A cycle is a list of phases. Each phase is a clamped B-spline of its control
points (cubic from four points up, a quadratic with three, a line with two), run stop-to-stop with a quintic time map, followed by an
optional dwell at its last pose. With K control points and fixed endpoints a
phase has 4*(K-2) free numbers. Pitch is a coordinate of its own and does not
follow the path tangent. Joint rates come from the task Jacobian.
"""

import numpy as np
from scipy.interpolate import BSpline

from newton_demo.earth_articulated.kinematics import cylinder_geometry
from .machine import arm_config, bucket_world_corners, inverse, task_jacobian


def phase_samples(points, duration, local):
    """Pose, velocity and acceleration of one phase at local times in seconds."""
    points = np.asarray(points, dtype=float)
    count, degree = len(points), min(3, len(points)-1)
    knots = np.r_[np.zeros(degree+1), np.linspace(0, 1, count-degree+1)[1:-1], np.ones(degree+1)]
    curve = BSpline(knots, points, degree)
    s = np.clip(np.asarray(local, dtype=float)/duration, 0, 1)
    u = s**3*(10-15*s+6*s*s)
    du = 30*s*s*(1-s)**2/duration
    ddu = 60*s*(1-s)*(1-2*s)/duration**2
    return curve(u), curve(u, 1)*du[:, None], curve(u, 2)*du[:, None]**2+curve(u, 1)*ddu[:, None]


def free_variable_count(phases):
    return sum(4*(len(phase["points"])-2) for phase in phases)


def build(phases, config, seed=None):
    """Reference of a whole cycle at the controller cadence.

    Sample 0 is the first control point of the first phase. Phase k owns the
    samples after its start up to and including its deadline and dwell. Raises AssertionError
    on any analytic violation, as the preserved `prepare` does, so a caller can
    count the rejection. These gates also run under python -O.
    """
    sim, arm, hyd, limits = config["simulation"], config["excavator"], config["hydraulics"], config["motion"]
    dt = sim["control_dt_s"]
    pose, velocity, acceleration = [np.asarray(phases[0]["points"][:1], dtype=float)], [np.zeros((1, 4))], [np.zeros((1, 4))]
    owner, deadlines, last = [0], [], pose[0][0]
    for index, phase in enumerate(phases):
        points = np.asarray(phase["points"], dtype=float)
        if not (points.shape[1] == 4 and len(points) >= 2):
            raise AssertionError("Invalid reference phase")
        if not (np.allclose(points[0], last, atol=1e-9)):
            raise AssertionError(f"Phase {phase['name']} does not start where the last one ended")
        steps, dwell = phase["duration_s"]/dt, phase.get("dwell_s", 0.)/dt
        if not (steps >= 1 and np.isclose(steps, round(steps)) and np.isclose(dwell, round(dwell))):
            raise AssertionError("Phase times must be whole controller steps")
        steps, dwell = round(steps), round(dwell)
        p, v, a = phase_samples(points, phase["duration_s"], np.arange(1, steps+1)*dt)
        pose += [p, np.repeat(p[-1:], dwell, axis=0)]
        velocity += [v, np.zeros((dwell, 4))]
        acceleration += [a, np.zeros((dwell, 4))]
        owner += [index]*(steps+dwell)
        deadlines.append(len(owner)-dwell-1)
        last = points[-1]
    pose, velocity, acceleration = np.concatenate(pose), np.concatenate(velocity), np.concatenate(acceleration)
    times = np.arange(len(pose))*dt
    q = inverse(pose, config, seed)
    qd = np.linalg.solve(task_jacobian(q, config), velocity[..., None])[..., 0]
    qdd = np.gradient(qd, dt, axis=0)
    lengths, transmission = cylinder_geometry(q[:, 1:], arm_config(config))
    if not np.all(np.abs(transmission) >= hyd["minimum_moment_arm_m"]):
        raise AssertionError("Cylinder near toggle/singular transmission")
    bounds = np.array(hyd["stroke_bounds_m"])
    if not (np.all((lengths >= bounds[:, 0]) & (lengths <= bounds[:, 1]))):
        raise AssertionError("Reference cylinder stroke violation")
    if not (np.all(np.abs(qd) <= arm["joint_velocity_limits_rad_s"])):
        raise AssertionError("Reference joint speed violation")
    if not (np.all(np.abs(qdd) <= arm["joint_acceleration_limits_rad_s2"])):
        raise AssertionError("Reference joint acceleration violation")
    if not (np.all(np.abs(transmission*qd[:, 1:]) <= hyd["cylinder_speed_limits_m_s"])):
        raise AssertionError("Reference cylinder speed violation")
    # Lip speed in space: radial, vertical and the swing arc r*yaw_rate.
    speed = np.sqrt(velocity[:, 0]**2+velocity[:, 1]**2+(pose[:, 0]*velocity[:, 3])**2)
    if not (speed.max() <= limits["tool_speed_limit_m_s"]):
        raise AssertionError("Reference tool speed violation")
    # Lip acceleration in space: radial with the centripetal term, along the swing arc with the Coriolis term, vertical.
    lip_acceleration = np.sqrt((acceleration[:, 0]-pose[:, 0]*velocity[:, 3]**2)**2+acceleration[:, 1]**2
                               + (pose[:, 0]*acceleration[:, 3]+2*velocity[:, 0]*velocity[:, 3])**2)
    if not (lip_acceleration.max() <= limits["tool_acceleration_limit_m_s2"]):
        raise AssertionError("Reference tool acceleration violation")
    if not (np.abs(velocity[:, 2]).max() <= limits["pitch_rate_limit_rad_s"]):
        raise AssertionError("Reference pitch rate violation")
    corners = bucket_world_corners(pose, config)
    if not (corners[..., 2].min() >= config["site"]["floor_z_m"]+limits["minimum_floor_clearance_m"]):
        raise AssertionError("Reference bucket crosses the floor")
    scales = np.array([limits["tool_acceleration_limit_m_s2"]]*2+[limits["pitch_rate_limit_rad_s"]/times[-1]]*2)
    smoothness = float(np.trapezoid(np.sum((acceleration/scales)**2, axis=-1), times)/times[-1])
    return {"times": times, "pose": pose, "velocity": velocity, "acceleration": acceleration, "q": q, "qd": qd,
            "phase": np.asarray(owner), "deadline_steps": np.asarray(deadlines),
            "phase_names": [phase["name"] for phase in phases], "cylinder_lengths": lengths,
            "cylinder_speeds": transmission*qd[:, 1:], "smoothness": smoothness,
            "free_variables": free_variable_count(phases)}
