"""Clamped cubic pose splines and a five-parameter digging baseline."""

import numpy as np
from scipy.interpolate import BSpline

from .kinematics import inverse, tool_jacobian, cylinder_geometry, rotate_y


def nominal_controls(config):
    traj = config["trajectory"]
    points = np.array(traj["control_points"], dtype=float)
    count = traj["num_control_points"]
    if len(points) != count:
        points = np.column_stack([np.interp(np.linspace(0, 1, count),
                    np.linspace(0, 1, len(points)), points[:, j]) for j in range(3)])
    return points


def parameter_bounds(config):
    points = nominal_controls(config)[1:-1].ravel()
    radius = np.tile(config["trajectory"]["perturbation_bounds"], len(points)//3)
    return np.column_stack([points-radius, points+radius])


def controls(parameters, config):
    points = nominal_controls(config)
    if parameters is not None:
        points[1:-1] = np.asarray(parameters).reshape(-1, 3)
    return points


def evaluate(times, config, parameters=None):
    """Return pose, velocity and acceleration in physical seconds.

    The clamped B-spline is composed with a quintic monotone time map. This
    enforces zero endpoint velocity/acceleration without removing interior
    controls: D=3*(K-2). It is cubic in spline parameter, not in physical time.
    """
    t = np.asarray(times, dtype=float)
    traj = config["trajectory"]
    local = t-config["simulation"]["settle_s"]
    duration = traj["duration_s"]
    if traj["type"] == "five_parameter":
        depth, pitch, drag, duration, curl = np.asarray(
            traj["five_parameters"] if parameters is None else parameters)
        assert np.isclose(duration, traj["duration_s"]), "Set duration_s to the phase baseline's fourth parameter"
        start, end = nominal_controls(config)[[0, -1]].copy()
        end[2] = curl
        zcut = config["soil"]["bed_size_m"][2]-depth
        waypoints = np.array([start, [start[0], zcut, pitch],
            [start[0]-drag, zcut, pitch], [start[0]-drag, .40, curl], end])
        fractions = np.array([0, .23, .55, .78, 1.0])
        idx = np.clip(np.searchsorted(fractions*duration, local, side="right")-1, 0, 3)
        widths = np.diff(fractions)[idx]*duration
        s = np.clip((local-fractions[idx]*duration)/widths, 0, 1)
        b = s**3*(10-15*s+6*s*s)
        d = 30*s*s*(1-s)**2/widths
        dd = 60*s*(1-s)*(1-2*s)/widths**2
        delta = waypoints[idx+1]-waypoints[idx]
        return waypoints[idx]+b[..., None]*delta, d[..., None]*delta, dd[..., None]*delta
    points = controls(parameters, config)
    degree, count = traj["degree"], len(points)
    knots = np.r_[np.zeros(degree+1), np.linspace(0, 1, count-degree+1)[1:-1], np.ones(degree+1)]
    curve = BSpline(knots, points, degree)
    s = np.clip(local/duration, 0, 1)
    u = s**3*(10-15*s+6*s*s)
    du = 30*s*s*(1-s)**2/duration
    ddu = 60*s*(1-s)*(1-2*s)/duration**2
    pose = curve(u)
    velocity = curve(u, 1)*du[..., None]
    acceleration = curve(u, 2)*du[..., None]**2+curve(u, 1)*ddu[..., None]
    return pose, velocity, acceleration


def prepare(config, parameters=None, times=None):
    sim, traj, arm, hyd = [config[k] for k in ["simulation", "trajectory", "excavator", "hydraulics"]]
    if times is None:
        total = sim["settle_s"]+traj["duration_s"]+sim["hold_s"]
        times = np.arange(round(total/sim["rigid_dt_s"])+1)*sim["rigid_dt_s"]
    pose, velocity, acceleration = evaluate(times, config, parameters)
    q = inverse(pose, config)
    qd = np.linalg.solve(tool_jacobian(q, config), velocity[..., None])[..., 0]
    qdd = np.gradient(qd, times, axis=0)
    lengths, transmission = cylinder_geometry(q, config)
    bounds = np.array(hyd["stroke_bounds_m"])
    assert np.all((lengths >= bounds[:, 0]) & (lengths <= bounds[:, 1])), "Reference cylinder stroke violation"
    assert np.all(np.abs(qd) <= arm["joint_velocity_limits_rad_s"]), "Reference joint speed violation"
    assert np.all(np.abs(qdd) <= arm["joint_acceleration_limits_rad_s2"]), "Reference joint acceleration violation"
    assert np.max(np.linalg.norm(velocity[:, :2], axis=1)) <= traj["tool_speed_limit_m_s"]
    assert np.max(np.linalg.norm(acceleration[:, :2], axis=1)) <= traj["tool_acceleration_limit_m_s2"]
    assert np.max(np.abs(velocity[:, 2])) <= traj["pitch_rate_limit_rad_s"]
    length, width, height = arm["bucket_size_m"]
    thick = arm["wall_thickness_m"]
    corners = np.array([[x, y, z] for x in [-thick, length+thick]
                         for y in [-width/2-thick, width/2+thick] for z in [-thick, height]])
    world = rotate_y(corners[None, :, :], pose[:, None, 2])
    world += np.stack([pose[:, 0], np.zeros(len(pose)), pose[:, 1]], axis=-1)[:, None, :]
    assert world[..., 2].min() >= traj["minimum_floor_clearance_m"], "Reference bucket crosses floor"
    bed = np.array(config["soil"]["bed_size_m"])
    margin = config["soil"]["wall_margin_m"]
    low = world[..., 2].min(axis=1) < config["soil"]["wall_height_m"]
    assert np.all(np.abs(world[low, :, 0]) < bed[0]/2+margin), "Reference crosses end wall"
    assert np.all(np.abs(world[low, :, 1]) < bed[1]/2+margin), "Reference crosses side wall"
    assert world[-1, :, 2].min() > bed[2]+traj["minimum_final_clearance_m"], "Final bucket is not lifted"
    scales = np.array([traj["tool_acceleration_limit_m_s2"],
                       traj["tool_acceleration_limit_m_s2"], traj["pitch_rate_limit_rad_s"]/traj["duration_s"]])
    smoothness = float(np.trapezoid(np.sum((acceleration/scales)**2, axis=-1), times)/traj["duration_s"])
    return {"times": times, "pose": pose, "velocity": velocity, "acceleration": acceleration,
            "q": q, "qd": qd, "cylinder_lengths": lengths, "cylinder_speeds": transmission*qd,
            "smoothness": smoothness}
