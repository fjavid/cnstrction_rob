"""Actual-motion feasibility, strict cavity mass and estimated pump input."""

import numpy as np

from .kernels import FIELDS, SCALARS
from .kinematics import forward, rotate_y


def finite_json(value):
    """Failed physics keeps NaNs in NPZ; JSON records unavailable values as null."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def joint_field(history, name):
    start = FIELDS[name]
    return history[..., start:start+3]


def cavity_mask(points, bucket_pose, config):
    length, width, height = config["excavator"]["bucket_size_m"]
    angle = 2*np.arctan2(bucket_pose[4], bucket_pose[6])
    local = rotate_y(points-bucket_pose[:3], -angle)
    return ((local[:, 0] >= -length) & (local[:, 0] <= 0) &
            (np.abs(local[:, 1]) <= width/2) & (local[:, 2] >= -height) & (local[:, 2] <= 0))


def bucket_clearance(poses, config):
    length, width, height = config["excavator"]["bucket_size_m"]
    t = config["excavator"]["wall_thickness_m"]
    corners = np.array([[x, y, z] for x in [-length-t, t]
                        for y in [-width/2-t, width/2+t] for z in [-height-t, 0]])
    angle = 2*np.arctan2(poses[..., 4], poses[..., 6])
    points = rotate_y(corners[None], angle[..., None])+poses[..., None, :3]
    return points[..., 2].min(axis=-1)


def loss(row, config):
    obj = config["objective"]
    return (-obj["mass_weight"]*row["retained_mass_kg"]/obj["mass_ref_kg"]
            +obj["energy_weight"]*row["pump_energy_j"]/obj["energy_ref_j"]
            +obj["peak_force_weight"]*row["peak_soil_force_n"]/obj["force_ref_n"]
            +obj["smoothness_weight"]*row["smoothness"])


def summarize(data, config, air=False):
    sim, arm, hyd, obj = [config[k] for k in ["simulation", "excavator", "hydraulics", "objective"]]
    dt, dc = sim["rigid_dt_s"], sim["mpm_dt_s"]
    if not air:
        from .leakage import summarize_flags
        leakage = summarize_flags(data["hold_leakage_flags"], data["particle_masses"], data["particle_masses"].shape[1])
    rows = []
    for world in range(sim["world_count"]):
        h = data["history"][:, world].astype(float)
        q, qd = joint_field(h, "q"), joint_field(h, "qd")
        tool = forward(q, config)
        target = data["reference_poses"][:-1, world]
        error = tool-target
        tracking = np.linalg.norm(error[:, :2], axis=1)
        final_tool = forward(data["final_q"][world], config)
        poses = data["body_poses"][:, world, 2]
        clearance = bucket_clearance(poses, config)
        wrench = data["body_wrenches"][:-1, world].astype(float)
        force = np.linalg.norm(wrench[..., :3].sum(axis=1), axis=-1)
        pc, pr = joint_field(h, "cap_pressure"), joint_field(h, "rod_pressure")
        pressure = np.maximum(pc, pr)
        flow = joint_field(h, "inlet_flow")
        length = joint_field(h, "length")
        speed = joint_field(h, "cylinder_speed")
        torque = joint_field(h, "delivered_torque")
        stroke = np.asarray(hyd["stroke_bounds_m"])
        joint_limits = np.asarray(arm["joint_limits_rad"])
        all_q = np.vstack([q, data["final_q"][world]])
        all_qd = np.vstack([qd, data["final_qd"][world]])
        center, radius = joint_limits.mean(axis=1), np.diff(joint_limits, axis=1)[:, 0]/2
        stroke_center, stroke_radius = stroke.mean(axis=1), np.diff(stroke, axis=1)[:, 0]/2
        row = {"world": world, "parameters": data["parameters"][world].tolist(),
               "retained_mass_kg": 0., "pump_energy_j": float(h[:, SCALARS["pump_power"]].sum()*dt),
               "hydraulic_energy_j": float(h[:, SCALARS["hydraulic_power"]].sum()*dt),
               "positive_joint_work_j": float(h[:, SCALARS["positive_joint_power"]].sum()*dt),
               "signed_cylinder_work_j": float(h[:, SCALARS["signed_cylinder_power"]].sum()*dt),
               "soil_positive_work_j": float(h[:, SCALARS["soil_positive_power"]].sum()*dt),
               "peak_soil_force_n": float(force.max()),
               "peak_body_soil_torque_nm": float(np.linalg.norm(wrench[..., 3:], axis=-1).max()),
               "peak_torque_nm": np.abs(torque).max(axis=0).tolist(),
               "peak_cylinder_pressure_pa": pressure.max(axis=0).tolist(),
               "peak_supply_pressure_pa": float(h[:, SCALARS["supply_pressure"]].max()),
               "peak_cylinder_inlet_flow_m3_s": flow.max(axis=0).tolist(),
               "peak_total_flow_m3_s": float(h[:, SCALARS["total_flow"]].max()),
               "peak_joint_speed_rad_s": np.abs(all_qd).max(axis=0).tolist(),
               "peak_joint_acceleration_rad_s2": (np.abs(np.diff(all_qd, axis=0))/dt).max(axis=0).tolist(),
               "acceleration_limit_scope": "reference only; actual acceleration is reported, not constrained",
               "peak_cylinder_speed_m_s": np.abs(speed).max(axis=0).tolist(),
               "joint_position_ratio": float(np.max(np.abs((all_q-center)/radius))),
               "cylinder_stroke_ratio": float(np.max(np.abs((length-stroke_center)/stroke_radius))),
               "transmission_ratio": float(hyd["minimum_moment_arm_m"]/np.min(np.abs(joint_field(h, "transmission")))),
               "maximum_tracking_error_m": float(tracking.max()),
               "tracking_rmse_m": float(np.sqrt(np.mean(tracking**2))),
               "maximum_pitch_error_rad": float(np.abs(error[:, 2]).max()),
               "terminal_error_m": float(np.linalg.norm(final_tool[:2]-data["reference_poses"][-1, world, :2])),
               "terminal_pitch_error_rad": float(abs(final_tool[2]-data["reference_poses"][-1, world, 2])),
               "minimum_bucket_floor_clearance_m": float(clearance.min()),
               "final_bucket_floor_clearance_m": float(clearance[-1]),
               "hydraulic_saturation_fraction": float((joint_field(h, "hydraulic_saturation") > 0).mean()),
               "torque_saturation_fraction": float((joint_field(h, "torque_saturation") > 0).mean()),
               "smoothness": float(data["smoothness"][world]),
               "total_particle_mass_kg": 0., "escaped_mass_kg": 0., "cavity_mass_loss_after_lift_kg": 0.,
               "maximum_ground_penetration_m": float(data["diagnostics"][world, 0]),
               "nonfinite_particle_step_count": int(data["diagnostics"][world, 2])}
        finite = np.isfinite(h).all() and np.isfinite(wrench).all() and np.isfinite(poses).all()
        if not air:
            from .reconciliation import reconcile
            row.update(leakage[world])
            row["hold_leakage_sampling_interval_s"] = dc
            points, masses = data["final_particles"][world], data["particle_masses"][world]
            initial_flags = data["hold_leakage_flags"].reshape(sim["world_count"], len(points), 3)[world, :, 0]
            row["mass_reconciliation"] = reconcile(points, masses, poses[-1], initial_flags, config)
            partition = row["mass_reconciliation"]["all_particles"]
            row["inner_wall_skin_mass_kg"] = partition["inner_skin"]["mass_kg"]
            row["strict_cavity_plus_skin_mass_kg"] = partition["cavity_plus_inner_skin_diagnostic"]["mass_kg"]
            row["retained_mass_definition"] = "Strict actual cavity particle centers, excluding shell and outside-mouth points; near-cavity wall skin is reported separately and is not added to the objective"
            penetration = row["mass_reconciliation"]["wall_penetration"]
            row["maximum_final_bucket_wall_penetration_m"] = penetration["maximum_depth_m"]
            row["final_bucket_wall_particle_mass_kg"] = penetration["mass_kg"]
            inside = cavity_mask(points, poses[-1], config)
            bed = np.asarray(config["soil"]["bed_size_m"])
            outer = bed[:2]/2+config["soil"]["wall_margin_m"]+config["soil"]["wall_thickness_m"]
            escaped = (np.abs(points[:, 0]) > outer[0]) | (np.abs(points[:, 1]) > outer[1]) | (points[:, 2] < -sim["grid_spacing_m"])
            row["retained_mass_kg"] = float(masses[inside].sum(dtype=float))
            row["total_particle_mass_kg"] = float(masses.sum(dtype=float))
            row["escaped_mass_kg"] = float(masses[escaped].sum(dtype=float))
            lifted = clearance > bed[2]+.02
            if np.any(lifted):
                row["cavity_mass_loss_after_lift_kg"] = float(max(0., data["cavity_mass"][lifted, world].max()-row["retained_mass_kg"]))
            row["retained_speed_rms_m_s"] = float(np.sqrt(np.mean(np.sum(data["final_particle_velocities"][world, inside]**2, axis=-1)))) if inside.any() else 0.
            finite = finite and np.isfinite(points).all() and np.isfinite(data["final_particle_velocities"][world]).all()
        numerical_reasons = []
        if not finite or row["nonfinite_particle_step_count"]:
            numerical_reasons.append("nonfinite_state")
        if row["maximum_ground_penetration_m"] > .5*sim["grid_spacing_m"]:
            numerical_reasons.append("soil_floor_leakage")
        if row["escaped_mass_kg"] > .005*max(row["total_particle_mass_kg"], 1e-9):
            numerical_reasons.append("escaped_soil")
        if not air and row["hold_closed_wall_crossing_mass_kg"] > sim.get("maximum_closed_wall_crossing_mass_kg", 0.):
            numerical_reasons.append("bucket_closed_wall_leakage")
        if not air and row["mass_reconciliation"]["wall_penetration"]["particle_count_deeper_than_tolerance"]:
            numerical_reasons.append("bucket_wall_penetration")
        violations = {
            "joint_limit": np.any((all_q < joint_limits[:, 0]-1e-4) | (all_q > joint_limits[:, 1]+1e-4)),
            "joint_speed": np.any(np.abs(all_qd) > np.array(arm["joint_velocity_limits_rad_s"])*1.0001),
            "torque": np.any(np.abs(torque) > np.array(arm["torque_limits_nm"])*1.0001),
            "pressure": np.any(pressure > hyd["pressure_limit_pa"]*1.0001) or np.any(np.minimum(pc, pr) < -1.),
            "pump_pressure": row["peak_supply_pressure_pa"] > hyd["pressure_limit_pa"]*1.0001,
            "individual_flow": np.any(flow > np.array(hyd["cylinder_flow_limits_m3_s"])*1.0001),
            "total_flow": row["peak_total_flow_m3_s"] > hyd["total_flow_limit_m3_s"]*1.0001,
            "stroke": np.any((length < stroke[:, 0]) | (length > stroke[:, 1])),
            "cylinder_speed": np.any(np.abs(speed) > hyd["cylinder_speed_limits_m_s"]),
            "transmission_toggle": np.any(np.abs(joint_field(h, "transmission")) < hyd["minimum_moment_arm_m"]),
            "tracking": row["maximum_tracking_error_m"] > obj["tracking_error_limit_m"],
            "pitch_tracking": row["maximum_pitch_error_rad"] > obj["pitch_error_limit_rad"],
            "terminal_tracking": row["terminal_error_m"] > obj["terminal_error_limit_m"],
            "terminal_pitch": row["terminal_pitch_error_rad"] > obj["pitch_error_limit_rad"],
            "force": row["peak_soil_force_n"] > obj["force_limit_n"],
            "bucket_floor": clearance.min() < config["trajectory"]["minimum_floor_clearance_m"],
            "not_lifted": clearance[-1] < config["soil"]["bed_size_m"][2]+config["trajectory"]["minimum_final_clearance_m"],
            "minimum_payload": row["retained_mass_kg"] < obj["minimum_retained_mass_kg"] and not air,
            "negative_pump_power": np.any(h[:, SCALARS["pump_power"]] < -1e-6),
        }
        row["valid_physics"] = not numerical_reasons
        row["failure_reasons"] = numerical_reasons+[name for name, failed in violations.items() if failed]
        row["feasible"] = not row["failure_reasons"]
        row["loss"] = float(loss(row, config)) if row["feasible"] else None
        row["energy_kind"] = "quasi-static pump-input estimate; not experimentally measured consumption"
        row["flow_control"] = "actual-flow validation only; no command-speed governor"
        rows.append(row)
    return rows
