# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""UR10 control, adapted from Newton 1.8.0's example_robot_ur10.

Preserves the USD asset, pedestal, gains, and MuJoCo solver with contacts
disabled. Adds fixed-rate sinusoidal control, measurements, and graph choice.
"""

import time

import numpy as np
import newton
import newton.solvers
import newton.utils
import warp as wp

from . import common


@wp.kernel
def joint_targets(
    base: wp.array[float], phase: wp.array[float], clock: wp.array[float],
    amplitude: float, frequency: float, targets: wp.array[float],
):
    index = wp.tid()
    joint = index % 6
    targets[index] = base[joint] + amplitude * wp.sin(phase[joint] + 2.0 * wp.pi * frequency * clock[0])


@wp.kernel
def advance_clock(clock: wp.array[float], dt: float):
    clock[0] += dt


@wp.kernel
def record_joints(
    positions: wp.array[float], velocities: wp.array[float], targets: wp.array[float],
    frame: int, position_log: wp.array2d[float], velocity_log: wp.array2d[float],
    target_log: wp.array2d[float],
):
    index = wp.tid()
    position_log[frame, index] = positions[index]
    velocity_log[frame, index] = velocities[index]
    target_log[frame, index] = targets[index]


class Simulation:
    def __init__(self, config, device, viewer):
        self.config = config
        self.device = device
        self.viewer = viewer
        self.frame_dt = 1.0 / config["control_hz"]
        self.sim_time = 0.0
        self.frame_index = 0
        template = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(template)
        asset = newton.utils.download_asset("universal_robots_ur10")
        template.add_usd(
            str(asset / "usd" / "ur10_instanceable.usda"),
            xform=wp.transform(wp.vec3(0.0, 0.0, 1.2)),
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )
        template.add_shape_cylinder(
            -1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.6)), half_height=0.6, radius=0.08,
        )
        assert template.joint_dof_count == 6 and template.joint_coord_count == 6
        base = np.array([0.0, -1.3, 1.4, -1.5, -1.5, 0.0], dtype=np.float32)
        phase = np.random.default_rng(config["seed"]).uniform(-np.pi, np.pi, 6).astype(np.float32)
        initial = base + config["amplitude"] * np.sin(phase)
        template.joint_q[:] = initial.tolist()
        for index in range(6):
            template.joint_target_ke[index] = config["kp"]
            template.joint_target_kd[index] = config["kd"]
            template.joint_target_mode[index] = int(newton.JointTargetMode.POSITION)
            template.joint_target_q[index] = float(initial[index])
        builder = newton.ModelBuilder()
        builder.replicate(template, config["world_count"], spacing=(2, 2, 0))
        builder.add_ground_plane()
        self.model = builder.finalize(device=device)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.solver = newton.solvers.SolverMuJoCo(
            self.model, disable_contacts=True,
        )
        self.base = wp.array(base, dtype=float, device=device)
        self.phase = wp.array(phase, dtype=float, device=device)
        self.clock = wp.zeros(1, dtype=float, device=device)
        self.viewer.set_model(self.model)
        self.graphs = []

    def simulate(self):
        wp.launch(
            joint_targets, dim=self.model.joint_dof_count,
            inputs=[self.base, self.phase, self.clock, self.config["amplitude"],
                    self.config["frequency_hz"], self.control.joint_target_q], device=self.device,
        )
        for _ in range(self.config["substeps"]):
            self.state_0.clear_forces()
            if self.config["viewer"]:
                self.viewer.apply_forces(self.state_0)
            self.solver.step(
                self.state_0, self.state_1, self.control, None, self.config["physics_dt"],
            )
            self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(advance_clock, dim=1, inputs=[self.clock, self.frame_dt], device=self.device)

    def capture(self):
        if self.config["graph"] == "on":
            # Odd substep counts alternate the state buffers between frames.
            count = 2 if self.config["substeps"] % 2 else 1
            for _ in range(count):
                with wp.ScopedCapture(device=self.device) as capture:
                    self.simulate()
                self.graphs.append(capture.graph)
            self.frame_index = 0

    def step(self):
        if self.graphs:
            wp.capture_launch(self.graphs[self.frame_index % len(self.graphs)])
            if self.config["substeps"] % 2:
                self.state_0, self.state_1 = self.state_1, self.state_0
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self.frame_index += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()


def run(config, device, output):
    run_provenance = common.provenance()
    frames = round(config["duration"] * config["control_hz"])
    viewer = common.make_viewer(config["viewer"], frames)
    with wp.ScopedDevice(device):
        simulation = Simulation(config, device, viewer)
        shape = (frames, simulation.model.joint_coord_count)
        position_log = wp.zeros(shape, dtype=float, device=device)
        velocity_log = wp.zeros(shape, dtype=float, device=device)
        target_log = wp.zeros(shape, dtype=float, device=device)
        simulation.step()
        # Compile the recording kernel before timing too.
        wp.launch(record_joints, dim=shape[1], inputs=[
            simulation.state_0.joint_q, simulation.state_0.joint_qd,
            simulation.control.joint_target_q, 0, position_log, velocity_log, target_log,
        ], device=device)
        simulation.capture()
        for _ in range(config["warmup_frames"] - 1):
            simulation.step()
        common.synchronize(device)
        if config["profile"] and device.is_cuda:
            wp.cuda_profiler_start()
        start = time.perf_counter()
        for frame in range(frames):
            simulation.step()
            wp.launch(record_joints, dim=shape[1], inputs=[
                simulation.state_0.joint_q, simulation.state_0.joint_qd,
                simulation.control.joint_target_q, frame, position_log, velocity_log, target_log,
            ], device=device)
            if config["viewer"]:
                simulation.render()
        common.synchronize(device)
        elapsed = time.perf_counter() - start
        if config["profile"] and device.is_cuda:
            wp.cuda_profiler_stop()
        positions = position_log.numpy().reshape(frames, config["world_count"], 6)
        velocities = velocity_log.numpy().reshape(positions.shape)
        applied_targets = target_log.numpy().reshape(positions.shape)
        pool_peak = wp.get_mempool_used_mem_high(device) if device.is_cuda else None
    finite = bool(np.isfinite(positions).all() and np.isfinite(velocities).all())
    times = (np.arange(frames) + 1 + config["warmup_frames"]) / config["control_hz"]
    phase = simulation.phase.numpy()
    base = simulation.base.numpy()
    reference = base + config["amplitude"] * np.sin(
        phase + 2 * np.pi * config["frequency_hz"] * times[:, None],
    )
    targets = np.repeat(reference[:, None, :], config["world_count"], axis=1)
    np.savez_compressed(output / "trajectory.npz", time=times, positions=positions,
                        velocities=velocities, targets=targets, applied_targets=applied_targets)
    errors = positions.astype(np.float64) - targets
    rmse_by_frame = np.sqrt(np.mean(errors ** 2, axis=(1, 2)))
    common.write_csv(output / "tracking.csv", (
        {"time_s": float(t), "tracking_rmse_rad": float(error)}
        for t, error in zip(times, rmse_by_frame)
    ))
    metrics = {
        "task": "ur10", "status": "ok" if finite else "failed", "finite": finite,
        "tracking_rmse_rad": float(np.sqrt(np.mean(errors ** 2))) if finite else None,
        "applied_target_tracking_rmse_rad": float(np.sqrt(np.mean((positions - applied_targets) ** 2))) if finite else None,
        "tracking_reference": "Continuous sinusoid evaluated at each recorded state timestamp",
        "tracking_rmse_per_joint_rad": np.sqrt(np.mean(errors ** 2, axis=(0, 1))).tolist() if finite else None,
        "solver": "MuJoCo Warp",
        "gpu_warp_pool_peak_bytes": pool_peak,
        "memory_scope": "Warp memory pool high-water mark, includes setup; excludes non-pool allocations",
        "config": config, "provenance": run_provenance,
        **common.timing_metrics(elapsed, frames, config),
    }
    common.write_json(output / "metrics.json", metrics)
    viewer.close()
    return metrics


def main():
    parser = common.parser_for("ur10")
    parser.add_argument("--kp", type=float)
    parser.add_argument("--kd", type=float)
    args = parser.parse_args()
    config = common.load_config(args)
    output = common.output_directory(args, "ur10")
    device = common.preflight(args, "ur10", config, output)
    if device is None:
        return 2
    metrics = run(config, device, output)
    print(f"{metrics['status']}: {output / 'metrics.json'}")
    return 0 if metrics["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
