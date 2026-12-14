"""Contact diagnostics on the preserved 3R machine.

The preserved environment's code is not edited. A subclass adds read-only logging
at every coupling step: bucket-wall passage over the whole trajectory, particle
centres inside the wall slabs, total soil momentum and total collider impulse.
For the candidate repairs the subclass can also replace the soil's collider set
with watertight surfaces (`watertight_colliders`) or call `project_outside`.
"""

import copy
import gc
import json
from pathlib import Path

import numpy as np
import warp as wp

from newton_demo.common import ROOT, write_json
from newton_demo.earth_articulated.environment import Environment
from newton_demo.earth_articulated.kinematics import forward, joint_origins, rotate_y
from newton_demo.earth_articulated.metrics import finite_json, joint_field
from newton_demo.earth_articulated.scene import bucket_boxes, mass_properties
from newton_demo.earth_articulated.trajectory import nominal_controls

PRESERVED = ROOT/"results/earth_articulated_corrected"
FAILED_CASES = ("k6_cem", "k6_finite_difference", "k6_surrogate", "k8_surrogate")
GRAVITY = 9.81
# Passage series columns, all in kg per coupling step and world.
SERIES = ("cavity", "wall_slab", "wall_slab_deep", "closed_wall_outflow", "closed_wall_inflow",
          "open_outflow", "open_inflow")
FACES = ("none", "back", "bottom", "side")


@wp.kernel
def monitor_passage(index: wp.array[int], points: wp.array[wp.vec3], mass: wp.array[float],
    body_q: wp.array[wp.transform], bodies_per_world: int, bucket: int, per_world: int,
    size: wp.vec3, thickness: float, centers: wp.array[wp.vec3], halves: wp.array[wp.vec3], deep: float,
    last: wp.array[int], event: wp.array2d[int], leave: wp.array[wp.vec3],
    series: wp.array3d[float], depth: wp.array2d[float]):
    """Follow every particle between the cavity, the open side and the closed walls.

    last is 0 after an open-side or unknown sample, 1 after a cavity sample and
    2, 3, 4 after a sample beyond the outer back, bottom or side plane. A change
    between 1 and 2..4 without an open-side sample in between crossed a full
    wall slab. leave keeps the last bucket-frame position sampled inside the
    cavity, which is where a crossing particle left it. Samples are particle
    centres at the coupling cadence.
    """
    i = wp.tid()
    world = i//per_world
    step = index[0]
    p = wp.transform_point(wp.transform_inverse(body_q[bodies_per_world*world+bucket]), points[i])
    before = last[i]
    cavity = (p[0] >= -size[0] and p[0] <= 0. and wp.abs(p[1]) <= .5*size[1]
              and p[2] >= -size[2] and p[2] <= 0.)
    if cavity:
        wp.atomic_add(series, step, world, 0, mass[i])
        if before >= 2:
            wp.atomic_add(series, step, world, 4, mass[i])
            if event[i, 2] == 0:
                event[i, 2] = step+1
                event[i, 3] = before-1
        elif before == 0 and step > 0:
            wp.atomic_add(series, step, world, 6, mass[i])
        last[i] = 1
        leave[i] = p
        return
    inside = float(0.)
    for box in range(centers.shape[0]):
        offset = p-centers[box]
        nearest = wp.min(halves[box][0]-wp.abs(offset[0]),
                         wp.min(halves[box][1]-wp.abs(offset[1]), halves[box][2]-wp.abs(offset[2])))
        inside = wp.max(inside, nearest)
    if inside > 0.:
        wp.atomic_add(series, step, world, 1, mass[i])
        wp.atomic_max(depth, step, world, inside)
        if inside > deep:
            wp.atomic_add(series, step, world, 2, mass[i])
    side = 0
    if p[0] < -size[0] or p[2] > 0.:
        if before == 1:
            wp.atomic_add(series, step, world, 5, mass[i])
        last[i] = 0
    else:
        if p[0] > thickness:
            side = 2
        elif p[2] < -size[2]-thickness:
            side = 3
        elif wp.abs(p[1]) > .5*size[1]+thickness:
            side = 4
        if side > 0:
            if before == 1:
                wp.atomic_add(series, step, world, 3, mass[i])
                if event[i, 0] == 0:
                    event[i, 0] = step+1
                    event[i, 1] = side-1
            last[i] = side


@wp.kernel
def monitor_floor(index: wp.array[int], points: wp.array[wp.vec3], body_q: wp.array[wp.transform],
    bodies_per_world: int, bucket: int, per_world: int, limit: float,
    event: wp.array[int], where: wp.array2d[wp.vec3]):
    """First coupling step at which a particle centre is deeper than limit below the ground plane,
    with its position in the world frame (column 0) and in the bucket frame (column 1)."""
    i = wp.tid()
    if event[i] == 0 and points[i][2] < -limit:
        event[i] = index[0]+1
        where[i, 0] = points[i]
        where[i, 1] = wp.transform_point(wp.transform_inverse(body_q[bodies_per_world*(i//per_world)+bucket]), points[i])


@wp.kernel
def sum_momentum(index: wp.array[int], velocity: wp.array[wp.vec3], mass: wp.array[float],
                 total: wp.array2d[wp.float64]):
    i = wp.tid()
    for j in range(3):
        wp.atomic_add(total, index[0], j, wp.float64(mass[i]*velocity[i][j]))


@wp.kernel
def sum_impulse(index: wp.array[int], impulses: wp.array[wp.vec3], ids: wp.array[int],
                bodies: wp.array[int], total: wp.array2d[wp.float64]):
    """Columns 0..2 are impulses on moving bodies, 3..5 on static colliders."""
    i = wp.tid()
    collider = ids[i]
    if collider >= 0 and collider < bodies.shape[0]:
        offset = 3
        if bodies[collider] >= 0:
            offset = 0
        for j in range(3):
            wp.atomic_add(total, index[0], offset+j, wp.float64(impulses[i][j]))


def watertight_collider_model(config, device):
    """The preserved solids with one watertight collider surface per body and one for the bed.

    Links, bucket and bed walls keep their shape (the chassis box and the ground outside the bed
    are left out): links and bucket are the unions of their preserved boxes and
    the bed is its four walls on a floor slab whose top is the old ground plane. Only the mesh
    differs: no face is left inside a solid. Bodies carry no dynamics here; the model is read
    by the MPM collider setup for shapes and world ids only.
    """
    from .scene import collider_model
    arm, soil = config["excavator"], config["soil"]
    length, _, height = arm["bucket_size_m"]
    links = [[([size/2, 0, 0], [size/2, width/2, depth/2])]
             for size, (width, depth) in zip(arm["link_lengths_m"], arm["link_cross_sections_m"])]
    links.append([(np.asarray(center)-[length, 0, height], half) for center, half in bucket_boxes(config)])
    lx, ly, _ = soil["bed_size_m"]
    margin, thick, wall = soil["wall_margin_m"], soil["wall_thickness_m"], soil["wall_height_m"]
    bx, by, slab = lx/2+margin, ly/2+margin, .1
    bed = [([-(bx+thick/2), 0, wall/2], [thick/2, by+thick, wall/2]), ([bx+thick/2, 0, wall/2], [thick/2, by+thick, wall/2]),
           ([0, -(by+thick/2), wall/2], [bx, thick/2, wall/2]), ([0, by+thick/2, wall/2], [bx, thick/2, wall/2]),
           ([0, 0, -slab/2], [bx+thick, by+thick, slab/2])]
    return collider_model(links, bed, soil["collider_friction"], config["simulation"]["world_count"], device)


class MonitoredEnvironment(Environment):
    """The preserved environment with extra logging; the physics calls are inherited."""

    def __init__(self, config, air=False):
        # Repair candidate `watertight_colliders`: the preserved constructor builds the soil and
        # captures its step in one go, so the collider surfaces are swapped right after its soil
        # setup by wrapping that one call. The preserved module is restored afterwards.
        from newton_demo.earth_articulated import environment as preserved
        original = preserved.make_soil

        def make_soil(config, rigid_model, rigid_solver, initial_state, device):
            result = original(config, rigid_model, rigid_solver, initial_state, device)
            if config["simulation"].get("watertight_colliders", False):
                result[1].setup_collider(model=watertight_collider_model(config, device), body_q=initial_state.body_q,
                    body_com=rigid_model.body_com, body_mass=result[5], body_inv_inertia=result[6])
            return result

        preserved.make_soil = make_soil
        try:
            super().__init__(config, air)
        finally:
            preserved.make_soil = original

    def reset(self, world_mask=None):
        super().reset(world_mask)
        if self.mpm is None:
            return
        assert world_mask is None, "Contact diagnostics use full resets"
        if not hasattr(self, "passage_last"):
            count, steps = self.soil_model.particle_count, self.coupling_steps+1
            arm = self.config["excavator"]
            length, _, height = arm["bucket_size_m"]
            boxes = bucket_boxes(self.config)
            self.passage_last = wp.zeros(count, dtype=int, device=self.device)
            self.passage_event = wp.zeros((count, 4), dtype=int, device=self.device)
            self.passage_leave = wp.zeros(count, dtype=wp.vec3, device=self.device)
            self.floor_event = wp.zeros(count, dtype=int, device=self.device)
            self.floor_where = wp.zeros((count, 2), dtype=wp.vec3, device=self.device)
            self.passage_series = wp.zeros((steps, self.worlds, len(SERIES)), dtype=float, device=self.device)
            self.passage_depth = wp.zeros((steps, self.worlds), dtype=float, device=self.device)
            self.soil_momentum = wp.zeros((steps, 3), dtype=wp.float64, device=self.device)
            self.collider_impulse = wp.zeros((steps, 6), dtype=wp.float64, device=self.device)
            self.box_centers = wp.array([np.asarray(c)-[length, 0, height] for c, _ in boxes],
                                        dtype=wp.vec3, device=self.device)
            self.box_halves = wp.array([h for _, h in boxes], dtype=wp.vec3, device=self.device)
            # The preserved step reads the impulses once, right after the MPM
            # solve. Summing there keeps the arrays valid inside a captured graph;
            # reading them at the next record would replay stale memory.
            harvest = self.mpm.collect_collider_impulses

            def harvest_and_sum(state):
                impulses, positions, ids = harvest(state)
                wp.launch(sum_impulse, dim=ids.shape[0], inputs=[self.coupling_index, impulses, ids,
                    self.mpm.collider_body_index, self.collider_impulse], device=self.device)
                # Diagnostic repair candidate from the official one-way examples.
                # The pushed-out particles change momentum with no reaction on the body.
                if self.config["simulation"].get("project_outside", False):
                    self.mpm.project_outside(state, state, self.config["simulation"]["mpm_dt_s"])
                return impulses, positions, ids
            self.mpm.collect_collider_impulses = harvest_and_sum
        for array in [self.passage_last, self.passage_event, self.passage_leave, self.passage_series,
                      self.passage_depth, self.soil_momentum, self.collider_impulse, self.floor_event,
                      self.floor_where]:
            array.zero_()

    def record(self):
        super().record()
        if self.mpm is None:
            return
        arm, sim = self.config["excavator"], self.config["simulation"]
        count = self.soil_model.particle_count
        deep = sim.get("maximum_bucket_wall_penetration_m", .25*arm["wall_thickness_m"])
        wp.launch(monitor_passage, dim=count, inputs=[self.coupling_index, self.soil_state.particle_q,
            self.soil_model.particle_mass, self.state0.body_q, 3, 2, self.particles_per_world,
            wp.vec3(*arm["bucket_size_m"]), arm["wall_thickness_m"], self.box_centers, self.box_halves,
            deep, self.passage_last, self.passage_event, self.passage_leave, self.passage_series,
            self.passage_depth],
            device=self.device)
        wp.launch(sum_momentum, dim=count, inputs=[self.coupling_index, self.soil_state.particle_qd,
            self.soil_model.particle_mass, self.soil_momentum], device=self.device)
        # Same depth as the preserved soil_floor_leakage gate: half a grid cell.
        wp.launch(monitor_floor, dim=count, inputs=[self.coupling_index, self.soil_state.particle_q,
            self.state0.body_q, 3, 2, self.particles_per_world, .5*sim["grid_spacing_m"],
            self.floor_event, self.floor_where], device=self.device)

    def diagnostics_record(self):
        return {"passage_series": self.passage_series.numpy(), "passage_depth": self.passage_depth.numpy(),
                "passage_event": self.passage_event.numpy(), "passage_leave": self.passage_leave.numpy(),
                "floor_event": self.floor_event.numpy(), "floor_where": self.floor_where.numpy(),
                "soil_momentum": self.soil_momentum.numpy(),
                "collider_impulse": self.collider_impulse.numpy()}


def momentum_balance(momentum, impulse, total_mass, dt):
    """Residual of soil momentum change against gravity and collider impulses.

    Momentum row k is sampled before coupling step k and impulse row k is
    harvested from that step, so momentum[k+1]-momentum[k] = gravity*dt-impulse[k].
    The residual also contains the solver's air drag and anything the impulse
    harvest misses.
    """
    change = np.diff(momentum, axis=0)
    impulse = impulse[:-1]
    collider = impulse[:, :3]+impulse[:, 3:]
    gravity = np.array([0., 0., -total_mass*GRAVITY*dt])
    residual = change-(gravity-collider)
    scale = np.abs(collider).sum(axis=0)
    moving = np.abs(impulse[:, :3]).sum()
    return {"steps": len(change),
            # The machine's own share: unaccounted soil momentum against all impulse on the arm.
            "residual_fraction_of_moving_body_impulse": float(np.abs(residual).sum()/max(moving, 1e-12)),
            "collider_impulse_abs_sum_ns": scale.tolist(),
            "moving_body_impulse_abs_sum_ns": np.abs(impulse[:, :3]).sum(axis=0).tolist(),
            "residual_abs_sum_ns": np.abs(residual).sum(axis=0).tolist(),
            "residual_sum_ns": residual.sum(axis=0).tolist(),
            "residual_fraction_of_collider_impulse": (np.abs(residual).sum(axis=0)/np.maximum(scale, 1e-12)).tolist(),
            "net_residual_fraction_of_collider_impulse": (np.abs(residual.sum(axis=0))/np.maximum(scale, 1e-12)).tolist(),
            "maximum_step_residual_ns": np.abs(residual).max(axis=0).tolist()}


def static_balance(record, config, world=0, window_s=.5):
    """Three estimates of the soil load at the end of the lifted hold.

    The controller estimate is kp*(q_ref-q): with gravity compensation and a
    static arm, the proportional term alone carries the soil moment. The wrench
    estimate takes the harvested COM wrenches about each joint. The weight
    estimate uses the particles carried above the bed. Moments are about +Y.
    """
    sim, arm = config["simulation"], config["excavator"]
    history = record["history"][:, world].astype(float)
    count = round(window_s/sim["rigid_dt_s"])
    q = joint_field(history, "q")[-count:].mean(axis=0)
    q_ref = joint_field(history, "q_ref")[-count:].mean(axis=0)
    speed = np.abs(joint_field(history, "qd")[-count:]).max(axis=0)
    controller = np.asarray(arm["kp"])*(q_ref-q)
    samples = round(window_s/sim["mpm_dt_s"])
    wrench = record["body_wrenches"][-samples-1:-1, world].astype(float).mean(axis=0)
    pose = record["body_poses"][-1, world].astype(float)
    origins = joint_origins(q, config)
    _, com, _ = mass_properties(config)
    points = record["final_particles"][world].astype(float)
    masses = record["particle_masses"][world].astype(float)
    carried = points[:, 2] > config["soil"]["bed_size_m"][2]+.05
    weight = masses[carried]*GRAVITY
    wrench_moment, weight_moment = [], []
    for joint in range(3):
        moment = 0.
        for body in range(joint, 3):
            center = pose[body, :3]+rotate_y(com[body], 2*np.arctan2(pose[body, 4], pose[body, 6]))
            moment += np.cross(center-origins[joint], wrench[body, :3])[1]+wrench[body, 4]
        wrench_moment.append(float(moment))
        # A downward force at +x offset turns about +Y by +x*weight.
        weight_moment.append(float(np.sum((points[carried, 0]-origins[joint, 0])*weight)))
    return {"window_s": window_s, "maximum_joint_speed_rad_s": speed.tolist(),
            "soil_vertical_force_n": float(wrench[:, 2].sum()),
            "carried_weight_n": float(weight.sum()), "carried_mass_kg": float(masses[carried].sum()),
            "controller_moment_nm": controller.tolist(),
            "wrench_moment_nm": wrench_moment, "weight_moment_nm": weight_moment,
            "sign": "Moments about +Y at boom, stick and bucket joints; the controller holds minus the soil moment"}


def tracking_timeline(record, config, world=0):
    """Where the largest path error happens and which actuator limits are active there."""
    sim = config["simulation"]
    history = record["history"][:, world].astype(float)
    tool = forward(joint_field(history, "q"), config)
    error = np.linalg.norm((tool-record["reference_poses"][:-1, world])[:, :2], axis=1)
    peak = int(error.argmax())
    window = slice(max(0, peak-round(.25/sim["rigid_dt_s"])), peak+1)
    time = peak*sim["rigid_dt_s"]
    start, end = sim["settle_s"], sim["settle_s"]+config["trajectory"]["duration_s"]
    requested = joint_field(history, "requested_torque")
    delivered = joint_field(history, "delivered_torque")
    limits = np.asarray(config["excavator"]["torque_limits_nm"])
    return {"peak_error_m": float(error[peak]), "peak_time_s": float(time),
            "peak_phase": "settle" if time < start else "motion" if time <= end else "hold",
            "motion_fraction_at_peak": float((time-start)/(end-start)),
            "hydraulic_saturation_fraction_before_peak": (joint_field(history, "hydraulic_saturation")[window] > 0).mean(axis=0).tolist(),
            "torque_saturation_fraction_before_peak": (joint_field(history, "torque_saturation")[window] > 0).mean(axis=0).tolist(),
            "requested_over_limit_at_peak": (np.abs(requested[peak])/limits).tolist(),
            "delivered_over_limit_at_peak": (np.abs(delivered[peak])/limits).tolist(),
            "seconds_above_limit": float((error > config["objective"]["tracking_error_limit_m"]).sum()*sim["rigid_dt_s"]),
            "soil_force_at_peak_n": float(np.linalg.norm(record["body_wrenches"][
                peak//round(sim["mpm_dt_s"]/sim["rigid_dt_s"]), world, :, :3].sum(axis=0)))}


def passage_summary(diagnostics, config, world=0):
    sim = config["simulation"]
    series = diagnostics["passage_series"][:, world].astype(float)
    depth = diagnostics["passage_depth"][:, world].astype(float)
    times = np.arange(len(series))*sim["mpm_dt_s"]
    lift = sim["settle_s"]+config["trajectory"]["duration_s"]
    result = {name+"_mass_kg": float(series[:, column].sum()) for column, name in enumerate(SERIES) if column >= 3}
    result.update(
        maximum_wall_slab_depth_m=float(depth.max()), maximum_wall_slab_depth_time_s=float(times[depth.argmax()]),
        final_wall_slab_depth_m=float(depth[-1]), final_wall_slab_mass_kg=float(series[-1, 1]),
        final_deep_wall_slab_mass_kg=float(series[-1, 2]), maximum_deep_wall_slab_mass_kg=float(series[:, 2].max()),
        maximum_cavity_mass_kg=float(series[:, 0].max()), final_cavity_mass_kg=float(series[-1, 0]),
        cavity_mass_at_motion_end_kg=float(series[np.searchsorted(times, lift-1e-9), 0]),
        closed_wall_outflow_mass_during_hold_kg=float(series[times >= lift-1e-9, 3].sum()),
        sampling_interval_s=sim["mpm_dt_s"],
        scope="Particle centres sampled at every coupling step over settle, motion and hold")
    events = diagnostics["passage_event"]
    per_world = len(events)//diagnostics["passage_series"].shape[1]
    events = events[world*per_world:(world+1)*per_world]
    for column, label in [(0, "outflow"), (2, "inflow")]:
        hit = events[:, column] > 0
        result[f"closed_wall_{label}_particle_count"] = int(hit.sum())
        result[f"closed_wall_{label}_faces"] = {FACES[face]: int((events[hit, column+1] == face).sum()) for face in range(1, 4)}
        result[f"closed_wall_{label}_first_time_s"] = float((events[hit, column].min()-1)*sim["mpm_dt_s"]) if hit.any() else None
    return result


def floor_exits(diagnostics, record, config, world, most=20):
    """Where particles went through the ground plane, relative to the bucket at that moment."""
    sim, arm = config["simulation"], config["excavator"]
    length, _, height = arm["bucket_size_m"]
    per_world = len(diagnostics["floor_event"])//record["body_poses"].shape[1]
    events = diagnostics["floor_event"][world*per_world:(world+1)*per_world]
    where = diagnostics["floor_where"][world*per_world:(world+1)*per_world].astype(float)
    corners = np.array([np.asarray(c)-[length, 0, height]+np.asarray(h)*signs for c, h in bucket_boxes(config)
                        for signs in np.stack(np.meshgrid(*[[-1, 1]]*3), -1).reshape(-1, 3)])
    front = -length-arm["wall_thickness_m"]
    if arm.get("lip_bevel") is not None:
        from .machine import bucket_corners
        corners = bucket_corners(config)-[length, 0, height]
        front = min(front, corners[:, 0].min())
    rows = []
    for particle in np.flatnonzero(events)[np.argsort(events[events > 0])][:most]:
        step = int(events[particle]-1)
        pose = record["body_poses"][min(step, len(record["body_poses"])-1), world, 2].astype(float)
        lowest = float((pose[2]+rotate_y(corners, 2*np.arctan2(pose[4], pose[6]))[:, 2]).min())
        point = where[particle, 1]
        rows.append({"time_s": step*sim["mpm_dt_s"], "world_xyz_m": where[particle, 0].tolist(),
                     "bucket_frame_xyz_m": point.tolist(), "bucket_lowest_point_height_m": lowest,
                     "under_bucket_footprint": bool(front <= point[0] <= arm["wall_thickness_m"]
                         and abs(point[1]) <= .5*arm["bucket_size_m"][1]+arm["wall_thickness_m"])})
    return {"count": int((events > 0).sum()), "first": rows}


ROW_KEYS = ("retained_mass_kg", "pump_energy_j", "peak_soil_force_n", "maximum_tracking_error_m",
            "maximum_final_bucket_wall_penetration_m", "hold_closed_wall_crossing_mass_kg",
            "strict_cavity_plus_skin_mass_kg", "maximum_ground_penetration_m", "escaped_mass_kg",
            "hydraulic_saturation_fraction", "valid_physics", "feasible", "failure_reasons")


def run_environment(config, parameters, output, monitored=True, save_trajectory=False):
    """One environment, one row per world; returns the rows and the raw record."""
    output = Path(output)
    env = (MonitoredEnvironment if monitored else Environment)(config)
    result = env.run(np.asarray(parameters), save=output if save_trajectory else None)
    record = env.last_record
    diagnostics = env.diagnostics_record() if monitored else None
    rows = []
    for world, metrics in enumerate(result["metrics"]):
        row = {"world": world, **{key: metrics[key] for key in ROW_KEYS}}
        row["tracking"] = tracking_timeline(record, config, world)
        row["static"] = static_balance(record, config, world)
        if monitored:
            row["passage"] = passage_summary(diagnostics, config, world)
            row["floor_exits"] = floor_exits(diagnostics, record, config, world)
        rows.append(row)
    summary = {"config": config, "parameters": np.asarray(parameters).tolist(), "rows": rows,
               "wall_seconds": result["wall_seconds"], "setup_seconds": result["setup_seconds"],
               "warp_pool_peak_bytes": result["warp_pool_peak_bytes"],
               "particles_per_world": result["particles_per_world"], "monitored": monitored,
               "provenance": result["provenance"]}
    if monitored:
        total_mass = float(record["particle_masses"].sum(dtype=float))
        summary["momentum_balance"] = momentum_balance(diagnostics["soil_momentum"],
            diagnostics["collider_impulse"], total_mass, config["simulation"]["mpm_dt_s"])
        summary["total_particle_mass_kg"] = total_mass
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"summary.json", finite_json(summary))
    if monitored:
        np.savez_compressed(output/"diagnostics.npz", **diagnostics,
            tracking_error=np.stack([np.linalg.norm((forward(joint_field(record["history"][:, w].astype(float), "q"), config)
                -record["reference_poses"][:-1, w])[:, :2], axis=1) for w in range(len(rows))], axis=1),
            body_force=record["body_wrenches"][..., :3].sum(axis=2), cavity_mass=record["cavity_mass"])
    del env
    gc.collect()
    return summary


def preserved_case(name):
    folder = PRESERVED/"refined_optimization"/name
    config = json.loads((folder/"config.json").read_text())
    parameters = np.asarray(json.loads((folder/"parameters.json").read_text()))
    metrics = json.loads((folder/"metrics.json").read_text())["metrics"][0]
    return config, parameters, metrics


def reproduce(output):
    """Rerun each preserved finer-reference failure with its saved configuration."""
    output = Path(output)/"reproduce"
    records = []
    for name in FAILED_CASES:
        config, parameters, saved = preserved_case(name)
        for monitored in [False, True]:
            target = output/name/("monitored" if monitored else "plain")
            summary = run_environment(config, parameters, target, monitored=monitored)
            row = summary["rows"][0]
            record = {"case": name, "monitored": monitored, "wall_seconds": summary["wall_seconds"]}
            for key in ROW_KEYS:
                record[key] = row[key]
                record["saved_"+key] = saved[key]
            record["same_failure_reasons"] = row["failure_reasons"] == saved["failure_reasons"]
            record["maximum_relative_difference"] = max(
                abs(row[key]-saved[key])/max(abs(saved[key]), 1e-12) for key in ROW_KEYS[:5])
            records.append(record)
            print(json.dumps({k: record[k] for k in ["case", "monitored", "failure_reasons",
                "saved_failure_reasons", "maximum_relative_difference", "wall_seconds"]}), flush=True)
    write_json(output/"reproduction.json", finite_json({"records": records,
        "source": str(PRESERVED/"refined_optimization"),
        "scope": "Saved config.json and parameters.json rerun unchanged; plain is the preserved environment, monitored adds read-only logging"}))
    return records


# Numerical settings of the two preserved references; physical parameters never change here.
NUMERICS = {
    "nominal": {"grid_spacing_m": .04, "mpm_dt_s": .005, "rigid_dt_s": .00125, "mpm_iterations": 50,
                "cells_per_world": 16384},
    "refined": {"grid_spacing_m": .03, "mpm_dt_s": .0025, "rigid_dt_s": .000625, "mpm_iterations": 100,
                "cells_per_world": 32768}}
SEEDS = (42, 1, 2, 3, 4, 5)
# One change at a time from the refined reference. The fixed-cloud entries keep
# a 10 mm particle lattice (within 1% along x) while the grid changes.
FIXED_CLOUD = {"mpm_dt_s": .00125, "mpm_iterations": 200, "cells_per_world": 65536}
FACTORS = {
    "reference": {},
    "coupling_dt_5ms": {"simulation": {"mpm_dt_s": .005}},
    "coupling_dt_1p25ms": {"simulation": {"mpm_dt_s": .00125}},
    "rigid_dt_0p3125ms_and_controller": {"simulation": {"rigid_dt_s": .0003125}},
    "mpm_iterations_50": {"simulation": {"mpm_iterations": 50}},
    "mpm_iterations_200": {"simulation": {"mpm_iterations": 200}},
    "rigid_iterations_40": {"simulation": {"rigid_iterations": 40, "rigid_ls_iterations": 10}},
    "particles_27_per_cell": {"simulation": {"particles_per_cell": 27}},
    "no_proxy_rewind": {"simulation": {"proxy_rewind": False}},
    # The preserved scene builder gives the collider its articulated effective mass only for
    # "articulated_effective"; any other value, like its own "zero", leaves the mass at zero,
    # so the soil sees an immovable tool. The run on disk was made with the value below.
    "kinematic_collider": {"simulation": {"collider_mobility": "kinematic", "proxy_rewind": False}},
    "no_cuda_graph": {"simulation": {"cuda_graph": False}},
    "project_outside": {"simulation": {"project_outside": True}},
    "bed_wall_margin_0p2m": {"soil": {"wall_margin_m": .2}},
    "settle_1p2s": {"simulation": {"settle_s": 1.2}},
    "grid_40mm_fixed_cloud": {"simulation": {**FIXED_CLOUD, "grid_spacing_m": .04, "particles_per_cell": 64}},
    "grid_30mm_fixed_cloud": {"simulation": {**FIXED_CLOUD, "grid_spacing_m": .03, "particles_per_cell": 27}},
    "grid_20mm_fixed_cloud": {"simulation": {**FIXED_CLOUD, "grid_spacing_m": .02, "particles_per_cell": 8}},
}


def trajectory_sets():
    """Per spline size: configuration, labels and one parameter row per world."""
    sets = {}
    for label, names in [("k6", FAILED_CASES[:3]), ("k8", FAILED_CASES[3:])]:
        config = preserved_case(names[0])[0]
        nominal = nominal_controls(config)[1:-1].ravel()
        sets[label] = (config, ["nominal_"+label, *names],
                       np.stack([nominal, *[preserved_case(name)[1][0] for name in names]]))
    return sets


def variant(config, changes, worlds):
    from newton_demo.earth_articulated.config import merge
    result = merge(copy.deepcopy(config), changes)
    result["simulation"]["world_count"] = worlds
    return result


def flat_rows(summary, labels, **extra):
    rows = []
    for label, row in zip(labels, summary["rows"]):
        flat = {**extra, "trajectory": label, **{key: row[key] for key in ROW_KEYS}}
        flat["failure_reasons"] = ",".join(row["failure_reasons"])
        flat["carried_mass_kg"] = row["static"]["carried_mass_kg"]
        flat["tracking_peak_time_s"] = row["tracking"]["peak_time_s"]
        for key in ["closed_wall_outflow_mass_kg", "closed_wall_inflow_mass_kg", "maximum_wall_slab_depth_m",
                    "maximum_deep_wall_slab_mass_kg", "final_deep_wall_slab_mass_kg"]:
            flat[key] = row["passage"][key]
        flat["wall_seconds"] = summary["wall_seconds"]
        flat["particles_per_world"] = summary["particles_per_world"]
        rows.append(flat)
    return rows


def raised(config, parameters, height):
    """The same machine and paths lifted by `height`: boom pivot and every path height."""
    config = copy.deepcopy(config)
    config["excavator"]["base_pose_xyz_m"][2] += height
    points = np.array(config["trajectory"]["control_points"], dtype=float)
    points[:, 1] += height
    config["trajectory"]["control_points"] = points.tolist()
    parameters = np.array(parameters, dtype=float).reshape(len(parameters), -1, 3)
    parameters[..., 1] += height
    return config, parameters.reshape(len(parameters), -1)


def deepened(config, parameters, extra_depth):
    """The same machine and paths over a bed whose floor is `extra_depth` lower.

    Everything above the floor is raised together: soil surface, bed walls, boom
    pivot and every path height. The task relative to the soil surface is unchanged.
    """
    config, parameters = raised(config, parameters, extra_depth)
    config["soil"]["bed_size_m"][2] += extra_depth
    config["soil"]["wall_height_m"] += extra_depth
    return config, parameters


def run_matrix(output, cases):
    """Run named (set, changes) cases once each; finished cases are reused from disk."""
    from newton_demo.common import write_csv
    output = Path(output)
    sets = trajectory_sets()
    rows = []
    for name, (set_name, changes, extra) in cases.items():
        config, labels, parameters = sets[set_name]
        if "extra_bed_depth_m" in extra:
            config, parameters = deepened(config, parameters, extra["extra_bed_depth_m"])
        if "raise_path_m" in extra:
            config, parameters = raised(config, parameters, extra["raise_path_m"])
        target = output/name
        if (target/"summary.json").exists():
            summary = json.loads((target/"summary.json").read_text())
        else:
            try:
                summary = run_environment(variant(config, changes, len(labels)), parameters, target)
            except AssertionError as error:
                # A reference that cannot be built at these settings is itself a result.
                write_json(target/"failed.json", {"error": str(error), "changes": changes})
                print(json.dumps({"case": name, "error": str(error)}), flush=True)
                continue
        rows += flat_rows(summary, labels, case=name, **extra)
        print(json.dumps({"case": name, "wall_seconds": summary["wall_seconds"],
            "failures": [row["failure_reasons"] for row in rows[-len(labels):]]}), flush=True)
    write_csv(output/"rows.csv", rows)
    return rows


def variability(output):
    """Repeat both references over particle samplings to bound run-to-run scatter."""
    cases = {f"{set_name}_{preset}_seed{seed}": (set_name, {"simulation": {**NUMERICS[preset], "seed": seed}},
                                                 {"preset": preset, "seed": seed})
             for preset in NUMERICS for seed in SEEDS for set_name in ["k6", "k8"]}
    return run_matrix(Path(output)/"variability", cases)


def sweep(output):
    """Change one numerical factor at a time from the refined reference."""
    cases = {name: ("k6", {**changes, "simulation": {**NUMERICS["refined"], **changes.get("simulation", {})}},
                    {"factor": name}) for name, changes in FACTORS.items()}
    return run_matrix(Path(output)/"sweep", cases)


# Dig as the nominal path, then uncurl to a mouth-down pose above the bed.
DUMP_POINTS = [[.25, .48, -.17], [.23, .3, -.17], [.13, .06, -.12], [-.08, .1, 0.], [-.18, .52, 1.1],
               [-.18, .72, 1.15], [-.18, .74, 1.15], [0., .76, .6], [.2, .76, -.6], [.25, .76, -1.2],
               [.25, .76, -1.2]]


def scenes(output):
    """Long static hold and a dump-like uncurl, at both numerical references,
    with the preserved box colliders and with watertight collider surfaces."""
    output = Path(output)/"scenes"
    base = preserved_case("k6_cem")[0]
    records = []
    for preset, colliders in [(preset, colliders) for colliders in ["boxes", "watertight"] for preset in NUMERICS]:
        numerics = {**NUMERICS[preset], "watertight_colliders": colliders == "watertight"}
        cases = {
            "long_hold": {"simulation": {**numerics, "hold_s": 8.}},
            "dump": {"simulation": {**numerics, "hold_s": 3.},
                     "trajectory": {"control_points": DUMP_POINTS, "num_control_points": len(DUMP_POINTS),
                                    "duration_s": 12.}}}
        for name, changes in cases.items():
            config = variant(base, changes, 1)
            target = output/(f"{name}_{preset}" if colliders == "boxes" else f"{name}_{preset}_watertight")
            if (target/"summary.json").exists():
                summary = json.loads((target/"summary.json").read_text())
            else:
                summary = run_environment(config, [nominal_controls(config)[1:-1].ravel()], target)
            with np.load(target/"diagnostics.npz") as archive:
                series = archive["passage_series"][:, 0].astype(float)
            sim = config["simulation"]
            times = np.arange(len(series))*sim["mpm_dt_s"]
            row = summary["rows"][0]
            record = {"scene": name, "preset": preset, "colliders": colliders, "valid_physics": row["valid_physics"],
                      "floor_leak": row["maximum_ground_penetration_m"] > .5*sim["grid_spacing_m"],
                      "failure_reasons": row["failure_reasons"], **row["passage"],
                      "momentum_balance": summary["momentum_balance"], "static": row["static"],
                      "wall_seconds": summary["wall_seconds"]}
            if name == "long_hold":
                # Creep of the strict cavity mass over the last five seconds of the hold.
                start = np.searchsorted(times, times[-1]-5.)
                record["cavity_mass_rate_last_5s_kg_s"] = float((series[-1, 0]-series[start, 0])/5.)
            else:
                record["net_open_outflow_mass_kg"] = float(series[:, 5].sum()-series[:, 6].sum())
                record["emptied_fraction_of_peak_cavity_mass"] = float(1-series[-1, 0]/series[:, 0].max())
            records.append(record)
            print(json.dumps({key: record[key] for key in ["scene", "preset", "colliders", "valid_physics", "floor_leak",
                "closed_wall_outflow_mass_kg", "closed_wall_inflow_mass_kg", "maximum_wall_slab_depth_m",
                "final_cavity_mass_kg", "wall_seconds"]}), flush=True)
    write_json(output/"scenes.json", finite_json({"records": records}))
    return records


def repair(output):
    """Both references over the same samplings, with particles projected out of
    colliders after every MPM step (`SolverImplicitMPM.project_outside`)."""
    cases = {f"k6_{preset}_seed{seed}": ("k6", {"simulation": {**NUMERICS[preset], "seed": seed, "project_outside": True}},
                                         {"preset": preset, "seed": seed})
             for preset in NUMERICS for seed in SEEDS}
    return run_matrix(Path(output)/"repair_project_outside", cases)


def leak(output):
    """Rerun samplings that lost particles through the ground plane, recording where each one left."""
    cases = {f"k6_{preset}_seed{seed}": ("k6", {"simulation": {**NUMERICS[preset], "seed": seed}},
                                         {"preset": preset, "seed": seed})
             for preset, seed in [("nominal", 1), ("refined", 1), ("refined", 2)]}
    return run_matrix(Path(output)/"leak", cases)


def geometry(output):
    """Bucket walls of 40 mm on the unchanged paths and bed (preserved walls are 25 mm).

    40 mm is one cell of the nominal grid and 1.33 cells of the refined one. It is the thickest
    wall with which all four preserved paths still pass their floor and end-wall screening; at
    50 mm one path fails it and at 60 mm all four do. The cavity and the 8 kg bucket mass stay;
    the outer shape, centre of mass and inertia change, so this is a different machine.
    """
    cases = {f"k6_{preset}_seed{seed}": ("k6", {"simulation": {**NUMERICS[preset], "seed": seed},
                                                "excavator": {"wall_thickness_m": .04}},
                                         {"preset": preset, "seed": seed, "wall_thickness_m": .04})
             for preset in NUMERICS for seed in SEEDS[:3]}
    return run_matrix(Path(output)/"geometry_wall_40mm", cases)


def depth(output):
    """Floor 0.15 m lower with the task unchanged: does the rigid floor under the bucket set the load?"""
    cases = {}
    for name, numerics in [("nominal", NUMERICS["nominal"]), ("refined", NUMERICS["refined"]),
                           ("refined_27_per_cell", {**NUMERICS["refined"], "particles_per_cell": 27, "cells_per_world": 65536})]:
        cases[f"deep_{name}"] = ("k6", {"simulation": {**numerics, "seed": 42}}, {"numerics": name, "extra_bed_depth_m": .15})
    rows = run_matrix(Path(output)/"depth", cases)
    settled_surface(Path(output)/"depth")
    return rows


def settled_surface(output):
    """How far the soil surface under the bucket's track has dropped when the settle ends.

    The preserved soil block stands free, 0.1 m from the bed walls, and slumps into that gap
    before the dig starts. A deeper bed is a taller free block. This measures the drop for both
    depths so the deeper-bed comparison can be read: per 50 mm of track, the highest particle
    centre inside the bucket's width, at the start and at the end of the settle.
    """
    from newton_demo.earth_articulated.trajectory import prepare
    target = Path(output)/"settled_surface.json"
    if target.exists():
        return json.loads(target.read_text())["records"]
    base, _, parameters = trajectory_sets()["k6"]
    records = []
    for preset in NUMERICS:
        for extra in [0., .15]:
            config, theta = deepened(base, parameters[:1], extra)
            config = variant(config, {"simulation": {**NUMERICS[preset], "seed": 42}}, 1)
            sim, soil = config["simulation"], config["soil"]
            reference = prepare(config, theta[0])
            env = MonitoredEnvironment(config)
            env.qref.assign(reference["q"][:, None])
            env.vref.assign(reference["qd"][:, None])
            env.reset()
            before = env.soil_state.particle_q.numpy()
            for step in range(round(sim["settle_s"]/sim["mpm_dt_s"])):
                env.advance(step)
            after = env.soil_state.particle_q.numpy()
            speed = np.linalg.norm(env.soil_state.particle_qd.numpy(), axis=1)
            del env
            gc.collect()
            top = soil["bed_size_m"][2]
            edges = np.arange(-soil["bed_size_m"][0]/2, soil["bed_size_m"][0]/2+1e-9, .05)
            heights = []
            for points in [before, after]:
                track = points[np.abs(points[:, 1]) <= config["excavator"]["bucket_size_m"][1]/2]
                column = np.digitize(track[:, 0], edges)-1
                heights.append([float(track[column == index, 2].max()) for index in range(len(edges)-1)])
            drop = np.subtract(*heights)
            # The part of the track where the reference lip is below the initial soil surface.
            below = reference["pose"][reference["pose"][:, 1] < top, 0]
            dug = (edges[1:] > below.min()) & (edges[:-1] < below.max())
            records.append({"preset": preset, "extra_bed_depth_m": extra, "block_height_m": top,
                            "track_x_m": (.5*(edges[1:]+edges[:-1])).tolist(), "surface_drop_m": drop.tolist(),
                            "dug_span_x_m": [float(below.min()), float(below.max())],
                            "mean_drop_over_dug_span_m": float(drop[dug].mean()),
                            "largest_drop_over_dug_span_m": float(drop[dug].max()),
                            "deepest_reference_cut_m": float(top-reference["pose"][:, 1].min()),
                            "largest_particle_speed_at_settle_end_m_s": float(speed.max()),
                            "mean_particle_speed_at_settle_end_m_s": float(speed.mean())})
            print(json.dumps({key: value for key, value in records[-1].items()
                              if key not in ("track_x_m", "surface_drop_m")}), flush=True)
    write_json(target, {"records": records})
    return records


def qualify(output):
    """Watertight collider surfaces at 27 particles per cell, both references, three samplings.

    The preserved machine, bed and paths are unchanged. 27 particles per cell is the lowest density
    of the fixed-cloud sweep rows at which two grids agreed on peak force (30 mm with 27 per cell, 40 mm with 64).
    No density series above 27 exists at one grid and one coupling step.
    """
    cases = {f"k6_{preset}_seed{seed}": ("k6", {"simulation": {**NUMERICS[preset], "seed": seed, "particles_per_cell": 27,
                 "cells_per_world": 65536, "watertight_colliders": True}}, {"preset": preset, "seed": seed})
             for preset in NUMERICS for seed in SEEDS[:3]}
    return run_matrix(Path(output)/"qualify", cases)


def watertight(output):
    """Repair candidate: the same solids with watertight collider surfaces, over the variability samplings."""
    cases = {f"k6_{preset}_seed{seed}": ("k6", {"simulation": {**NUMERICS[preset], "seed": seed, "watertight_colliders": True}},
                                         {"preset": preset, "seed": seed})
             for preset in NUMERICS for seed in SEEDS}
    return run_matrix(Path(output)/"repair_watertight", cases)
