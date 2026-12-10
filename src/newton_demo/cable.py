"""Measure Franka cable manipulation using Newton's coupled MuJoCo/VBD scene."""

from argparse import Namespace
import time

import numpy as np
import warp as wp

from . import common
from ._cable_scene import CableScene, CABLE_CENTER, CABLE_LENGTH


@wp.kernel
def record_bodies(
    poses: wp.array[wp.transform], velocities: wp.array[wp.spatial_vector], frame: int,
    pose_log: wp.array2d[wp.transform], velocity_log: wp.array2d[wp.spatial_vector],
):
    body = wp.tid()
    pose_log[frame, body] = poses[body]
    velocity_log[frame, body] = velocities[body]


def transform_points(poses, point):
    """Transform a local point with an array of xyz/xyzw body poses."""
    quaternion = poses[..., 3:7]
    point = np.asarray(point)
    rotated = point + 2 * np.cross(
        quaternion[..., :3],
        np.cross(quaternion[..., :3], point) + quaternion[..., 3:4] * point,
    )
    return poses[..., :3] + rotated


def measure(poses, velocities, targets, scene, config, times, final_finger_positions):
    frames = len(times)
    worlds = config["world_count"]
    segments = scene.payload_body_count_per_world
    cable = poses[:, scene.payload_bodies].reshape(frames, worlds, segments, 7)
    cable_centers = cable[..., :3]
    midpoint = cable_centers[:, :, scene.payload_mid_body_offset]
    hand_ids = [index for index, name in enumerate(scene.model.body_label) if name.endswith("fr3_hand")]
    assert len(hand_ids) == worlds
    tool = transform_points(poses[:, hand_ids], [0.0, 0.0, 0.107])
    tool_error = np.linalg.norm(tool - targets, axis=-1)
    target_xy = np.asarray(scene.place_target_xy)
    position_error = np.linalg.norm(midpoint[..., :2] - target_xy, axis=-1)
    rest_length = CABLE_LENGTH / segments
    center_spacing = np.linalg.norm(np.diff(cable_centers, axis=2), axis=-1)
    center_extension = np.maximum(center_spacing / rest_length - 1.0, 0.0)
    # Capsule centerlines align with their local z axes in Newton's Rod model.
    endpoint_0 = transform_points(cable, [0.0, 0.0, -0.5 * rest_length])
    endpoint_1 = transform_points(cable, [0.0, 0.0, 0.5 * rest_length])
    relative_extension = np.linalg.norm(endpoint_0[:, :, 1:] - endpoint_1[:, :, :-1], axis=-1) / rest_length
    minimum_surface_z = np.minimum(endpoint_0[..., 2], endpoint_1[..., 2]) - config["payload_radius"]
    ground_penetration = np.maximum(scene.surface_z - minimum_surface_z, 0.0)
    # Derive center speeds directly from the saved positions to avoid twist-origin ambiguity.
    speeds = np.linalg.norm(np.diff(cable_centers, axis=0), axis=-1) * config["control_hz"]
    settling_frames = max(1, round(config["settling_seconds"] * config["control_hz"]))
    settling_speed = np.max(speeds[-settling_frames:], axis=(0, 2)) if frames > 1 else np.full(worlds, np.inf)
    maximum_lift = np.max(midpoint[..., 2] - float(CABLE_CENTER[2]), axis=0)
    ran_past_release_time = bool(times[-1] >= float(scene.key_times[-1]) + config["settling_seconds"])
    gripper_open = np.min(final_finger_positions, axis=1) >= 0.03
    tool_clear = np.linalg.norm(tool[-1] - midpoint[-1], axis=-1) >= 0.05
    resting_height_error = np.abs(midpoint[-1, :, 2] - (scene.surface_z + config["payload_radius"]))
    on_surface = resting_height_error <= 0.005
    released = ran_past_release_time & gripper_open & tool_clear & on_surface
    settled = settling_speed <= config["settling_speed_m_s"]
    success = (
        (position_error[-1] <= config["target_tolerance_m"])
        & settled & released & (maximum_lift >= config["minimum_lift_m"])
    )
    finite = bool(np.isfinite(poses).all() and np.isfinite(velocities).all() and np.isfinite(targets).all())
    success &= finite
    metrics = {
        "finite": finite,
        "success": bool(np.all(success)),
        "success_by_world": success.tolist(),
        "success_rate": float(np.mean(success)),
        "ran_past_release_time": ran_past_release_time,
        "released_by_world": released.tolist(),
        "gripper_open_by_world": gripper_open.tolist(),
        "tool_clear_by_world": tool_clear.tolist(),
        "on_surface_by_world": on_surface.tolist(),
        "final_resting_height_error_by_world_m": resting_height_error.tolist() if finite else None,
        "settled_by_world": settled.tolist(),
        "final_cable_position_error_m": float(np.mean(position_error[-1])) if finite else None,
        "final_error_by_world_m": position_error[-1].tolist() if finite else None,
        "maximum_relative_segment_stretch": float(np.max(relative_extension)) if finite else None,
        "stretch_definition": "Maximum rod joint endpoint gap / rest segment length; includes shear separation",
        "maximum_relative_center_spacing_extension": float(np.max(center_extension)) if finite else None,
        "end_effector_tracking_rmse_m": float(np.sqrt(np.mean(tool_error ** 2))) if finite else None,
        "maximum_lift_by_world_m": maximum_lift.tolist() if finite else None,
        "settling_max_center_speed_by_world_m_s": settling_speed.tolist() if finite and frames > 1 else None,
        "maximum_cable_ground_penetration_m": float(np.max(ground_penetration)) if finite else None,
        "contact_penetration_scope": "Analytical capsule-ground distance at control frames; gripper penetration unavailable",
        "initial_y_offset_m": scene.initial_y_offset,
        "coupling": "Bidirectional lagged proxy wrench feedback" if config["coupling_mode"] == "lagged" else "Bidirectional staggered proxy wrench feedback",
    }
    trace = {
        "time": times, "body_poses": poses, "body_velocities": velocities,
        "cable_centers": cable_centers, "tool_positions": tool, "tool_targets": targets,
        "cable_midpoint": midpoint, "position_error": position_error,
        "tool_error": tool_error, "relative_extension": relative_extension,
        "ground_penetration": ground_penetration,
        "final_finger_positions": final_finger_positions,
    }
    return metrics, trace


def run(config, device, output):
    run_provenance = common.provenance()
    frames = round(config["duration"] * config["control_hz"])
    viewer = common.make_viewer(config["viewer"], frames)
    args = Namespace(**config, graph_capture=config["graph"] == "on", coupled_view="combined")
    with wp.ScopedDevice(device):
        scene = CableScene(viewer, args)
        pose_log = wp.zeros((frames, scene.model.body_count), dtype=wp.transform, device=device)
        velocity_log = wp.zeros((frames, scene.model.body_count), dtype=wp.spatial_vector, device=device)
        target_log = wp.zeros(frames * config["world_count"], dtype=wp.vec3, device=device)
        scene.step()
        wp.launch(record_bodies, dim=scene.model.body_count, inputs=[
            scene.state_0.body_q, scene.state_0.body_qd, 0, pose_log, velocity_log,
        ], device=device)
        scene.capture()
        for _ in range(config["warmup_frames"] - 1):
            scene.step()
        common.synchronize(device)
        if config["profile"] and device.is_cuda:
            wp.cuda_profiler_start()
        start = time.perf_counter()
        for frame in range(frames):
            scene.step()
            wp.launch(record_bodies, dim=scene.model.body_count, inputs=[
                scene.state_0.body_q, scene.state_0.body_qd, frame, pose_log, velocity_log,
            ], device=device)
            wp.copy(target_log, scene.ik_target_positions, dest_offset=frame * config["world_count"])
            if config["viewer"]:
                scene.render()
        common.synchronize(device)
        elapsed = time.perf_counter() - start
        if config["profile"] and device.is_cuda:
            wp.cuda_profiler_stop()
        poses, velocities = pose_log.numpy(), velocity_log.numpy()
        applied_targets = target_log.numpy().reshape(frames, config["world_count"], 3)
        final_joint_q = scene.state_0.joint_q.numpy().reshape(config["world_count"], -1)
        final_finger_positions = final_joint_q[:, [scene.finger_idx0, scene.finger_idx1]]
        pool_peak = wp.get_mempool_used_mem_high(device) if device.is_cuda else None
    times = (np.arange(frames) + 1 + config["warmup_frames"]) / config["control_hz"]
    reference = np.stack([scene.target_at_time(t)[:3] for t in times])
    targets = np.repeat(reference[:, None, :], config["world_count"], axis=1)
    metrics, trace = measure(poses, velocities, targets, scene, config, times, final_finger_positions)
    trace["applied_tool_targets"] = applied_targets
    metrics.update({
        "task": "cable", "status": "ok" if metrics["finite"] else "failed",
        "solver": "MuJoCo Warp + VBD + SolverCoupledProxy",
        "tracking_reference": "Continuous keyframe interpolation at each recorded state timestamp",
        "gpu_warp_pool_peak_bytes": pool_peak,
        "memory_scope": "Warp memory pool high-water mark, includes setup; excludes non-pool allocations",
        "config": config, "provenance": run_provenance,
        **common.timing_metrics(elapsed, frames, config),
    })
    np.savez_compressed(output / "trajectory.npz", **trace)
    common.write_csv(output / "tracking.csv", (
        {
            "time_s": float(t),
            "cable_position_error_m": float(np.mean(trace["position_error"][index])),
            "end_effector_error_m": float(np.mean(trace["tool_error"][index])),
            "maximum_relative_segment_stretch": float(np.max(trace["relative_extension"][index])),
        }
        for index, t in enumerate(times)
    ))
    common.write_json(output / "metrics.json", metrics)
    viewer.close()
    return metrics


def main():
    parser = common.parser_for("cable")
    for name in ("friction", "stretch-stiffness", "bend-stiffness", "gain-scale"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--vbd-iterations", type=int)
    args = parser.parse_args()
    config = common.load_config(args)
    output = common.output_directory(args, "cable")
    device = common.preflight(args, "cable", config, output)
    if device is None:
        return 2
    metrics = run(config, device, output)
    print(f"{metrics['status']}, task success={metrics['success']}: {output / 'metrics.json'}")
    return 0 if metrics["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
