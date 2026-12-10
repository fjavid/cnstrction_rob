"""GPU rollouts with full reset, prescribed bucket motion and physical metrics."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import warp as wp

from newton_demo.common import ROOT, initialize, provenance, synchronize, write_json
from .scene import make_scene
from .trajectory import cavity_mask, motion_arrays


@wp.kernel
def set_motion(index: wp.array[int], poses: wp.array2d[wp.transform],
               velocities: wp.array2d[wp.spatial_vector],
               q: wp.array[wp.transform], qd: wp.array[wp.spatial_vector]):
    w = wp.tid()
    q[w] = poses[index[0], w]
    qd[w] = velocities[index[0], w]


@wp.kernel
def sum_wrench(index: wp.array[int], impulses: wp.array[wp.vec3],
               positions: wp.array[wp.vec3], ids: wp.array[int],
               body_ids: wp.array[int], q: wp.array[wp.transform], dt: float,
               history: wp.array2d[wp.spatial_vector]):
    i = wp.tid()
    cid = ids[i]
    if cid >= 0 and cid < body_ids.shape[0]:
        body = body_ids[cid]
        if body >= 0:
            f = impulses[i]/dt
            r = positions[i] - wp.transform_get_translation(q[body])
            wp.atomic_add(history, index[0], body, wp.spatial_vector(f, wp.cross(r, f)))


@wp.kernel
def record_particles(index: wp.array[int], positions: wp.array[wp.vec3], stride: int,
                     history: wp.array2d[wp.vec3]):
    i = wp.tid()
    if (index[0]+1) % stride == 0:
        history[(index[0]+1)//stride-1, i] = positions[i]


@wp.kernel
def increment(index: wp.array[int]):
    index[0] += 1


@wp.kernel
def diagnose_particles(q: wp.array[wp.vec3], v: wp.array[wp.vec3], per_world: int,
                       diagnostics: wp.array2d[float]):
    i = wp.tid()
    world = i//per_world
    wp.atomic_max(diagnostics, world, 0, wp.max(0.0, -q[i][2]))
    wp.atomic_max(diagnostics, world, 1, wp.length(v[i]))
    if not (wp.isfinite(q[i][0]) and wp.isfinite(q[i][1]) and wp.isfinite(q[i][2])
            and wp.isfinite(v[i][0]) and wp.isfinite(v[i][1]) and wp.isfinite(v[i][2])):
        wp.atomic_add(diagnostics, world, 2, 1.0)


def load_settings(path=None, smoke=False):
    config = json.loads(Path(path or ROOT/"configs/newton_earth.json").read_text())
    if smoke:
        config["voxel_size"] = 0.05
        config["max_iterations"] = 20
    return config


def earth_provenance():
    info = provenance()
    info["earth_source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))}
    return info


def physical_metrics(points, velocities, masses, pose, wrench, motion_velocity, times, config):
    retained = cavity_mask(points, pose, config)
    finite = bool(np.isfinite(points).all() and np.isfinite(velocities).all() and np.isfinite(wrench).all())
    escaped = ((np.abs(points[:, 0]) > 0.40) | (np.abs(points[:, 1]) > 0.24)
               | (points[:, 2] < -config["voxel_size"]))
    dig = times[:-1] >= config["settle_seconds"]
    force = np.linalg.norm(wrench[:, :3], axis=1)
    power = -np.sum(wrench*motion_velocity[:-1], axis=1)
    total = float(masses.sum(dtype=np.float64))
    mass = float(masses[retained].sum(dtype=np.float64))
    escaped_mass = float(masses[escaped].sum(dtype=np.float64))
    return {
        "retained_mass_kg": mass,
        "positive_work_j": float(np.maximum(power[dig], 0).sum()*config["dt"]),
        "peak_force_n": float(force[dig].max()),
        "total_particle_mass_kg": total,
        "expected_initial_mass_kg": float(np.prod(config["bed_size"])*config["density"]),
        "escaped_mass_kg": escaped_mass,
        "minimum_particle_z_m": float(points[:, 2].min()),
        "lifted_mass_including_on_plates_kg": float(masses[points[:, 2] > .35].sum(dtype=np.float64)),
        "final_mean_vertical_reaction_n": float(wrench[-round(.3/config["dt"]):, 2].mean()),
        "retained_speed_rms_m_s": float(np.sqrt(np.mean(velocities[retained]**2)*3)) if retained.any() else 0.0,
        "nonfinite": not finite,
        "valid": finite and escaped_mass/total < 0.005,
    }


def height_map(points, pose, config):
    # Terrain below the 0.30 m wall top. Excludes soil on plates as well as in
    # the lifted cavity; this height cutoff is part of the reported definition.
    ground = points[points[:, 2] <= .30]
    edges_x = np.linspace(-0.4, 0.4, 33)
    edges_y = np.linspace(-0.24, 0.24, 25)
    ix = np.searchsorted(edges_x, ground[:, 0], side="right")-1
    iy = np.searchsorted(edges_y, ground[:, 1], side="right")-1
    valid = (ix >= 0) & (ix < 32) & (iy >= 0) & (iy < 24)
    heights = np.zeros((32, 24))
    np.maximum.at(heights, (ix[valid], iy[valid]), ground[valid, 2])
    return heights


class EarthRollout:
    """Shared persistent Newton state and graph for repeated batched rollouts."""

    def __init__(self, config, worlds=1, device="cuda:0", graph=True):
        self.config = dict(config)
        self.worlds = worlds
        self.device = initialize(device)
        assert self.device is not None and self.device.is_cuda, "Implicit sparse MPM requires CUDA"
        begin = time.perf_counter()
        with wp.ScopedDevice(self.device):
            self.model, self.solver, self.particles_per_world = make_scene(config, worlds, self.device)
            self.state = self.model.state()
            self.initial_positions = wp.clone(self.model.particle_q)
            self.parameters = np.tile(config["baseline_parameters"], (worlds, 1))
            self.times, poses, velocities = motion_arrays(self.parameters, config)
            self.steps = len(self.times)-1
            self.poses = wp.array(poses, dtype=wp.transform)
            self.velocities = wp.array(velocities, dtype=wp.spatial_vector)
            self.index = wp.zeros(1, dtype=int)
            self.wrench = wp.zeros((self.steps, worlds), dtype=wp.spatial_vector)
            self.diagnostics = wp.zeros((worlds, 3), dtype=float)
            self.stride = max(1, round(0.10/config["dt"]))
            self.snapshots = wp.zeros((self.steps//self.stride, self.particles_per_world), dtype=wp.vec3)
            self.graph = None
            self.reset()
            self.step()  # Compile all kernels and initialize lazy solver resources.
            self.reset()
            if graph:
                with wp.ScopedCapture(device=self.device) as capture:
                    self.step()
                self.graph = capture.graph
                wp.capture_launch(self.graph)  # Exclude graph instantiation from timing.
            self.reset()
        synchronize(self.device)
        self.setup_seconds = time.perf_counter()-begin

    def reset(self):
        self.state.particle_q.assign(self.initial_positions)
        self.state.particle_qd.zero_()
        self.state.particle_f.zero_()
        self.index.zero_()
        self.wrench.zero_()
        self.diagnostics.zero_()
        self.snapshots.zero_()
        wp.launch(set_motion, dim=self.worlds,
                  inputs=[self.index, self.poses, self.velocities, self.state.body_q, self.state.body_qd], device=self.device)
        self.solver.reset(self.state)  # MPM stress, strains, APIC gradients, Jp, warm starts and collider caches.

    def step(self):
        wp.launch(set_motion, dim=self.worlds,
                  inputs=[self.index, self.poses, self.velocities, self.state.body_q, self.state.body_qd], device=self.device)
        self.solver.step(self.state, self.state, None, None, self.config["dt"])
        impulses, positions, ids = self.solver.collect_collider_impulses(self.state)
        wp.launch(sum_wrench, dim=ids.shape[0], inputs=[self.index, impulses, positions, ids,
                  self.solver.collider_body_index, self.state.body_q, self.config["dt"], self.wrench], device=self.device)
        wp.launch(record_particles, dim=self.particles_per_world,
                  inputs=[self.index, self.state.particle_q, self.stride, self.snapshots], device=self.device)
        wp.launch(diagnose_particles, dim=self.model.particle_count,
                  inputs=[self.state.particle_q, self.state.particle_qd, self.particles_per_world,
                          self.diagnostics], device=self.device)
        wp.launch(increment, dim=1, inputs=[self.index], device=self.device)

    def run(self, parameters=None, save=None):
        theta = np.asarray(self.parameters if parameters is None else parameters, dtype=float).reshape(self.worlds, 3)
        bounds = np.asarray(self.config["parameter_bounds"])
        assert np.all(theta >= bounds[:, 0]-1e-8) and np.all(theta <= bounds[:, 1]+1e-8)
        times, poses, velocities = motion_arrays(theta, self.config)
        with wp.ScopedDevice(self.device):
            self.poses.assign(poses)
            self.velocities.assign(velocities)
            synchronize(self.device)
            begin = time.perf_counter()
            self.reset()
            for _ in range(self.steps):
                if self.graph is not None:
                    wp.capture_launch(self.graph)
                else:
                    self.step()
            synchronize(self.device)
            elapsed = time.perf_counter()-begin
            self.solver.check_sparse_grid_rebuild_status()
        points = self.state.particle_q.numpy().reshape(self.worlds, -1, 3)
        particle_velocities = self.state.particle_qd.numpy().reshape(self.worlds, -1, 3)
        masses = self.model.particle_mass.numpy().reshape(self.worlds, -1)
        wrench = self.wrench.numpy()
        diagnostics = self.diagnostics.numpy()
        rows = [physical_metrics(points[w], particle_velocities[w], masses[w], poses[-1, w],
                                 wrench[:, w], velocities[:, w], times, self.config) for w in range(self.worlds)]
        for w, row in enumerate(rows):
            row.update(world=w, parameters=theta[w].tolist())
            row.update(maximum_ground_penetration_m=float(diagnostics[w,0]),
                       maximum_particle_speed_m_s=float(diagnostics[w,1]),
                       nonfinite_particle_step_count=int(diagnostics[w,2]))
            row["valid"] = bool(row["valid"] and diagnostics[w,0] <= .5*self.config["voxel_size"]
                                and diagnostics[w,2] == 0)
        result = {"config": self.config, "metrics": rows, "world_count": self.worlds,
                  "particles_per_world": self.particles_per_world,
                  "setup_seconds": self.setup_seconds, "wall_seconds": elapsed,
                  "trajectories_per_second": self.worlds/elapsed,
                  "world_steps_per_second": self.worlds*self.steps/elapsed,
                  "warp_pool_peak_bytes": wp.get_mempool_used_mem_high(self.device),
                  "graph": self.graph is not None, "sparse_grid_status": "ok",
                  "solver_convergence_status": "not exposed as a public per-step observable",
                  "timing_includes": "reset, initial settling, digging, final settling, GPU metric/snapshot recording",
                  "timing_excludes": "setup/JIT/capture, parameter upload, host copies and output files"}
        if save is not None:
            output = Path(save)
            output.mkdir(parents=True, exist_ok=True)
            result["provenance"] = earth_provenance()
            write_json(output/"metrics.json", result)
            np.savez_compressed(output/"trajectory.npz", times=times, parameters=theta,
                poses=poses, velocities=velocities, wrench=wrench, final_positions=points,
                final_velocities=particle_velocities, masses=masses,
                snapshots=self.snapshots.numpy(), snapshot_times=times[self.stride::self.stride],
                initial_positions=self.initial_positions.numpy().reshape(self.worlds, -1, 3),
                height_maps=np.stack([height_map(points[w], poses[-1, w], self.config) for w in range(self.worlds)]))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--world-count", type=int, default=1)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"results/newton_earth/baseline")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--graph", choices=["on", "off"], default="on")
    args = parser.parse_args()
    config = load_settings(args.config, args.smoke)
    if args.seed is not None:
        config["seed"] = args.seed
    simulation = EarthRollout(config, args.world_count, args.device, args.graph == "on")
    result = simulation.run(save=args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
