"""Staggered dynamic articulation/MPM coupling with GPU control and logging."""

import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo

from newton_demo.common import initialize, synchronize, provenance, write_json
from newton_demo.newton_earth.rollout import diagnose_particles
from . import kernels
from .scene import make_rigid, make_soil, mass_properties
from .trajectory import prepare, nominal_controls


ARTICULATED_SOURCE_SHA256 = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in Path(__file__).parent.glob("*.py")}


def run_provenance():
    data = provenance()
    data["articulated_source_sha256"] = ARTICULATED_SOURCE_SHA256.copy()
    data["articulated_hash_scope"] = "Package files snapshotted when environment module is imported; immutable during this process"
    data["asset"] = "original_procedural_3R"
    return data


class Environment:
    """MPM first, then integrate its reaction over exactly one rigid interval.

    MPM sees actual current rigid surface poses and a separate contact velocity
    proxy. Optional lagged rewind removes the previous soil impulse using the
    same effective contact inertia; actual rigid velocities are never overwritten.
    MuJoCo receives the COM wrench I/dt_c over n substeps summing to
    dt_c. Thus each impulse is applied once, not once per rigid substep. This is
    explicit partitioned coupling: geometry/velocity used by MPM lag the end-of-
    interval rigid state. Sensitivity to dt_c must be measured.
    """

    def __init__(self, config, air=False):
        self.config = config
        self.air = air
        self.device = initialize(config["simulation"]["device"])
        assert self.device is not None and self.device.is_cuda, "Coupled MPM uses CUDA"
        start = time.perf_counter()
        sim, arm, hyd = [config[k] for k in ["simulation", "excavator", "hydraulics"]]
        self.worlds = sim["world_count"]
        self.substeps = round(sim["mpm_dt_s"]/sim["rigid_dt_s"])
        reference = prepare(config)
        self.times = reference["times"]
        self.rigid_steps = len(self.times)-1
        self.coupling_steps = self.rigid_steps//self.substeps
        assert self.rigid_steps % self.substeps == 0
        self.snapshot_stride = max(1, round(1/config["visualization"]["fps"]/sim["mpm_dt_s"]))
        with wp.ScopedDevice(self.device):
            self.model = make_rigid(config, reference["q"][0], self.device)
            self.states = [self.model.state(), self.model.state()]
            self.state0, self.state1 = self.states
            self.control = self.model.control()
            for state in self.states:
                newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, state)
            self.rigid = SolverMuJoCo(self.model, separate_worlds=True,
                iterations=sim.get("rigid_iterations", 20), ls_iterations=sim.get("rigid_ls_iterations", 5),
                njmax=sim.get("rigid_constraint_capacity", 64), nconmax=sim.get("rigid_contact_capacity", 64),
                strict_capacity=True)
            self.soil_model = self.mpm = self.soil_state = None
            self.effective_contact_mass = []
            self.particles_per_world = 0
            if not air:
                (self.soil_model, self.mpm, self.soil_state, self.particles_per_world,
                 self.effective_contact_mass, self.proxy_mass, self.proxy_inverse_inertia) = make_soil(
                     config, self.model, self.rigid, self.state0, self.device)
                self.initial_particles = wp.clone(self.soil_model.particle_q)
                self.proxy_velocity = wp.zeros_like(self.state0.body_qd)
                self.hold_leakage_flags = wp.zeros((self.soil_model.particle_count, 3), dtype=int)
                self.hold_start_step = int(np.ceil((sim["settle_s"]+config["trajectory"]["duration_s"])/sim["mpm_dt_s"]-1e-9))*self.substeps
            self.wrench = wp.zeros(self.model.body_count, dtype=wp.spatial_vector)
            self.wrench_accumulated = wp.zeros((self.model.body_count, 6), dtype=wp.float64)
            self.rigid_index = wp.zeros(1, dtype=int)
            self.coupling_index = wp.zeros(1, dtype=int)
            self.clocks = wp.zeros(self.worlds, dtype=int)
            self.history = wp.zeros((self.rigid_steps, self.worlds, kernels.HISTORY_WIDTH), dtype=float)
            shape = (self.coupling_steps+1, self.model.body_count)
            self.body_poses = wp.zeros(shape, dtype=wp.transform)
            self.body_velocities = wp.zeros(shape, dtype=wp.spatial_vector)
            self.body_wrenches = wp.zeros(shape, dtype=wp.spatial_vector)
            self.cavity = wp.zeros((self.coupling_steps+1, self.worlds), dtype=float)
            self.diagnostics = wp.zeros((self.worlds, 3), dtype=float)
            self.snapshots = wp.zeros((self.coupling_steps//self.snapshot_stride+1,
                                       self.particles_per_world), dtype=wp.vec3)
            self.qref = wp.array(np.repeat(reference["q"][:, None], self.worlds, axis=1), dtype=float)
            self.vref = wp.array(np.repeat(reference["qd"][:, None], self.worlds, axis=1), dtype=float)
            self.kp, self.kd, self.torque_limit = [wp.array(arm[k], dtype=float) for k in ["kp", "kd", "torque_limits_nm"]]
            mass, com, _ = mass_properties(config)
            self.mass, self.com = wp.array(mass, dtype=float), wp.array(com, dtype=wp.vec3)
            self.parent_pins = wp.array(hyd["parent_pins_m"], dtype=wp.vec3)
            self.child_pins = wp.array(hyd["child_pins_m"], dtype=wp.vec3)
            cap = np.pi*np.array(hyd["bore_diameter_m"])**2/4
            ann = cap-np.pi*np.array(hyd["rod_diameter_m"])**2/4
            self.cap, self.ann = wp.array(cap, dtype=float), wp.array(ann, dtype=float)
            self.graphs = []
            self.reset()
            self.coupled_step()  # Compile/lazily allocate before timing or capture.
            self.reset()
            if sim["cuda_graph"]:
                for _ in range(2 if self.substeps % 2 else 1):
                    with wp.ScopedCapture(device=self.device) as capture:
                        self.coupled_step()
                    self.graphs.append(capture.graph)
                for graph in self.graphs:
                    wp.capture_launch(graph)
            self.reset()
        synchronize(self.device)
        self.setup_seconds = time.perf_counter()-start

    def reset(self, world_mask=None):
        """Reset complete dynamics/history; selective reset preserves neighbors."""
        full = world_mask is None
        mask = np.ones(self.worlds+1, dtype=bool) if full else np.r_[np.asarray(world_mask, dtype=bool), False]
        assert len(mask) == self.worlds+1
        wp_mask = wp.array(mask, dtype=wp.bool, device=self.device)
        if full:
            self.state0, self.state1 = self.states
        for state in self.states:
            self.rigid.reset(state, world_mask=wp_mask)
            newton.eval_fk(self.model, state.joint_q, state.joint_qd, state)
        wp.launch(kernels.reset_world_buffers, dim=self.worlds,
                  inputs=[wp_mask, self.clocks, self.control.joint_f, self.wrench], device=self.device)
        if self.mpm is not None:
            from .leakage import reset_flags
            wp.launch(reset_flags, dim=self.soil_model.particle_count,
                inputs=[wp_mask, self.particles_per_world, self.hold_leakage_flags], device=self.device)
            wp.launch(kernels.reset_proxy_velocity, dim=self.model.body_count,
                inputs=[wp_mask, self.proxy_velocity], device=self.device)
            self.soil_state.body_q, self.soil_state.body_qd = self.state0.body_q, self.state0.body_qd
            wp.launch(kernels.reset_particles, dim=self.soil_model.particle_count,
                inputs=[wp_mask, self.soil_model.particle_world, self.initial_particles,
                        self.soil_state.particle_q, self.soil_state.particle_qd, self.soil_state.particle_f], device=self.device)
            self.mpm.reset(self.soil_state, world_mask=None if full else wp_mask)
        if full:
            for array in [self.rigid_index, self.coupling_index, self.history, self.body_poses,
                          self.body_velocities, self.body_wrenches, self.snapshots, self.cavity, self.diagnostics]:
                array.zero_()

    def record(self):
        wp.launch(kernels.record_bodies, dim=self.model.body_count,
            inputs=[self.coupling_index, self.state0.body_q, self.state0.body_qd, self.wrench,
                    self.body_poses, self.body_velocities, self.body_wrenches], device=self.device)
        if self.mpm is not None:
            from .leakage import monitor_hold
            wp.launch(monitor_hold, dim=self.soil_model.particle_count,
                inputs=[self.clocks, self.hold_start_step, self.soil_state.particle_q,
                        self.state0.body_q, self.particles_per_world,
                        wp.vec3(*self.config["excavator"]["bucket_size_m"]),
                        self.config["excavator"]["wall_thickness_m"], self.hold_leakage_flags], device=self.device)
            wp.launch(kernels.record_particles, dim=self.particles_per_world,
                inputs=[self.coupling_index, self.snapshot_stride, self.soil_state.particle_q, self.snapshots], device=self.device)
            wp.launch(kernels.record_cavity, dim=self.soil_model.particle_count,
                inputs=[self.coupling_index, self.soil_state.particle_q, self.soil_model.particle_mass,
                        self.particles_per_world, self.state0.body_q,
                        wp.vec3(*self.config["excavator"]["bucket_size_m"]), self.cavity], device=self.device)

    def coupled_step(self):
        sim, arm, hyd = [self.config[k] for k in ["simulation", "excavator", "hydraulics"]]
        # Record time-aligned particles/actual bodies before either solve.
        self.record()
        if self.mpm is not None:
            self.soil_state.body_q = self.state0.body_q
            if sim.get("proxy_rewind", False) and sim["feedback"]:
                wp.launch(kernels.prepare_proxy_velocity, dim=self.model.body_count,
                    inputs=[sim["mpm_dt_s"], self.state0.body_q, self.state0.body_qd, self.wrench,
                            self.proxy_mass, self.proxy_inverse_inertia, self.proxy_velocity], device=self.device)
                self.soil_state.body_qd = self.proxy_velocity
            else:
                self.soil_state.body_qd = self.state0.body_qd
        self.wrench.zero_()
        self.wrench_accumulated.zero_()
        if self.mpm is not None:
            self.mpm.step(self.soil_state, self.soil_state, None, None, sim["mpm_dt_s"])
            impulse, positions, ids = self.mpm.collect_collider_impulses(self.soil_state)
            wp.launch(kernels.collect_wrench, dim=ids.shape[0],
                inputs=[sim["mpm_dt_s"], impulse, positions, ids, self.mpm.collider_body_index,
                        self.state0.body_q, self.model.body_com, self.wrench_accumulated], device=self.device)
            wp.launch(kernels.cast_wrench, dim=self.model.body_count,
                      inputs=[self.wrench_accumulated, self.wrench], device=self.device)
            wp.launch(diagnose_particles, dim=self.soil_model.particle_count,
                inputs=[self.soil_state.particle_q, self.soil_state.particle_qd,
                        self.particles_per_world, self.diagnostics], device=self.device)
        # Replace the prior wrench log with the force applied over this interval.
        wp.launch(kernels.record_bodies, dim=self.model.body_count,
            inputs=[self.coupling_index, self.state0.body_q, self.state0.body_qd, self.wrench,
                    self.body_poses, self.body_velocities, self.body_wrenches], device=self.device)
        for _ in range(self.substeps):
            wp.launch(kernels.control_and_record, dim=self.worlds, inputs=[
                self.rigid_index, self.clocks, self.state0.joint_q, self.state0.joint_qd, self.qref, self.vref,
                self.kp, self.kd, self.torque_limit, self.mass, self.com, wp.vec2(*arm["link_lengths_m"]),
                self.parent_pins, self.child_pins, self.cap, self.ann, hyd["pressure_limit_pa"],
                hyd["return_pressure_pa"], hyd["minimum_inlet_pressure_pa"], hyd["valve_margin_pa"],
                hyd["pump_efficiency"], hyd["idle_power_w"], int(hyd["pump_architecture"] == "independent_ideal"),
                int(hyd["mode"] == "quasistatic_limited"), int(arm["gravity_compensation"]),
                self.wrench, self.state0.body_qd,
                self.control.joint_f, self.history], device=self.device)
            self.state0.clear_forces()
            if sim["feedback"]:
                self.state0.body_f.assign(self.wrench)
            self.rigid.step(self.state0, self.state1, self.control, None, sim["rigid_dt_s"])
            self.state0, self.state1 = self.state1, self.state0
            wp.launch(kernels.increment, dim=1, inputs=[self.rigid_index], device=self.device)
        wp.launch(kernels.increment, dim=1, inputs=[self.coupling_index], device=self.device)

    def advance(self, step):
        if self.graphs:
            wp.capture_launch(self.graphs[step % len(self.graphs)])
            if self.substeps % 2:
                self.state0, self.state1 = self.state1, self.state0
        else:
            self.coupled_step()

    def save_settled_state(self, output):
        """Archive complete public particle history after recreated settling.

        Rollouts still recreate settling so private solver caches are regenerated
        through supported APIs instead of serializing private implementation data.
        This diagnostic archive/copy is outside benchmark timing.
        """
        assert self.mpm is not None
        self.reset()
        steps = round(self.config["simulation"]["settle_s"]/self.config["simulation"]["mpm_dt_s"])
        for step in range(steps):
            self.advance(step)
        synchronize(self.device)
        self.mpm.check_sparse_grid_rebuild_status()
        arrays = {"particle_q": self.soil_state.particle_q.numpy(),
                  "particle_qd": self.soil_state.particle_qd.numpy(),
                  "particle_f": self.soil_state.particle_f.numpy(),
                  "particle_mass": self.soil_model.particle_mass.numpy(),
                  "joint_q": self.state0.joint_q.numpy(), "joint_qd": self.state0.joint_qd.numpy(),
                  "body_q": self.state0.body_q.numpy(), "body_qd": self.state0.body_qd.numpy(),
                  "controller_clocks": self.clocks.numpy(), "soil_wrench": self.wrench.numpy(),
                  "mpm_proxy_velocity": self.proxy_velocity.numpy(),
                  "hold_leakage_flags": self.hold_leakage_flags.numpy()}
        for name in ["particle_elastic_strain", "particle_transform", "particle_qd_grad", "particle_stress", "particle_Jp"]:
            arrays["mpm_"+name] = getattr(self.soil_state.mpm, name).numpy()
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output/"settled_state.npz", **arrays)
        write_json(output/"settled_state.json", {"config": self.config,
            "time_s": self.config["simulation"]["settle_s"], "fields": list(arrays),
            "reset_strategy": "recreate settling after full public solver reset; private caches are not serialized",
            "provenance": run_provenance()})

    def run(self, parameters=None, save=None, viewer=None):
        from .metrics import summarize, finite_json
        if parameters is None:
            values = (nominal_controls(self.config)[1:-1].ravel() if self.config["trajectory"]["type"] == "spline"
                      else np.asarray(self.config["trajectory"]["five_parameters"]))
            parameters = np.tile(values, (self.worlds, 1))
        assert len(parameters) == self.worlds
        references = [prepare(self.config, theta) for theta in parameters]
        self.qref.assign(np.stack([ref["q"] for ref in references], axis=1))
        self.vref.assign(np.stack([ref["qd"] for ref in references], axis=1))
        synchronize(self.device)
        start = time.perf_counter()
        self.reset()
        synchronize(self.device)
        reset_seconds = time.perf_counter()-start
        for step in range(self.coupling_steps):
            self.advance(step)
            if viewer is not None and (step+1) % self.snapshot_stride == 0:
                viewer.draw(self, (step+1)*self.config["simulation"]["mpm_dt_s"])
        self.record()
        synchronize(self.device)
        wall_seconds = time.perf_counter()-start
        if self.mpm is not None:
            self.mpm.check_sparse_grid_rebuild_status()
        metric_start = time.perf_counter()
        record = {"times": self.times[:-1], "history": self.history.numpy(),
                  "body_times": self.times[::self.substeps],
                  "body_poses": self.body_poses.numpy().reshape(self.coupling_steps+1, self.worlds, 3, 7),
                  "body_velocities": self.body_velocities.numpy().reshape(self.coupling_steps+1, self.worlds, 3, 6),
                  "body_wrenches": self.body_wrenches.numpy().reshape(self.coupling_steps+1, self.worlds, 3, 6),
                  "cavity_mass": self.cavity.numpy(), "parameters": np.asarray(parameters),
                  "final_q": self.state0.joint_q.numpy().reshape(self.worlds, 3),
                  "final_qd": self.state0.joint_qd.numpy().reshape(self.worlds, 3),
                  "reference_poses": np.stack([ref["pose"] for ref in references], axis=1),
                  "smoothness": np.array([ref["smoothness"] for ref in references]),
                  "particle_snapshots": self.snapshots.numpy(),
                  "snapshot_times": self.times[::self.substeps*self.snapshot_stride],
                  "diagnostics": self.diagnostics.numpy()}
        if self.mpm is not None:
            record.update(final_particles=self.soil_state.particle_q.numpy().reshape(self.worlds, -1, 3),
                          final_particle_velocities=self.soil_state.particle_qd.numpy().reshape(self.worlds, -1, 3),
                          particle_masses=self.soil_model.particle_mass.numpy().reshape(self.worlds, -1),
                          hold_leakage_flags=self.hold_leakage_flags.numpy(),
                          particle_radii=self.soil_model.particle_radius.numpy()[:self.particles_per_world])
        rows = summarize(record, self.config, self.air)
        result = {"run_id": datetime.now(timezone.utc).strftime("articulated_%Y%m%dT%H%M%S%fZ"),
                  "config": self.config, "metrics": rows, "air": self.air, "world_count": self.worlds,
                  "setup_seconds": self.setup_seconds, "reset_seconds": reset_seconds,
                  "wall_seconds": wall_seconds, "rollouts_per_second": self.worlds/wall_seconds,
                  "coupling_world_steps_per_second": self.coupling_steps*self.worlds/wall_seconds,
                  "rigid_world_steps_per_second": self.rigid_steps*self.worlds/wall_seconds,
                  "warp_pool_peak_bytes": wp.get_mempool_used_mem_high(self.device),
                  "particles_per_world": self.particles_per_world,
                  "effective_contact_mass_kg": self.effective_contact_mass,
                  "wrench_accumulation": "float64 atomic sum, one float32 cast per body",
                  "host_copy_and_metric_seconds": time.perf_counter()-metric_start,
                  "rendering_in_timed_loop": viewer is not None,
                  "mpm_status": "not_used" if self.air else "sparse_grid_ok; convergence residual not exposed",
                  "timing": "includes full reset, recreated settling, control, physics and GPU logging; excludes setup, parameter upload, host copies, metrics and file writes",
                  "provenance": run_provenance()}
        if save is not None:
            output = Path(save)
            output.mkdir(parents=True, exist_ok=True)
            write_json(output/"config.json", self.config)
            write_json(output/"parameters.json", np.asarray(parameters).tolist())
            write_json(output/"metrics.json", finite_json(result))
            np.savez_compressed(output/"trajectory.npz", **record)
        self.last_record = record
        return result
