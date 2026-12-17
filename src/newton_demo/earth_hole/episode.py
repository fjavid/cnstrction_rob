"""Persistent episode of the four-joint machine: rigid dynamics, soil, controller and logs.

The state is never reset between cycles. A cycle loads one joint reference per
world and advances it. The controller has its own clock: it samples the joints
and holds its efforts for `control_dt_s`, whatever the rigid step is, so a
timestep sweep does not change the controller. Efforts are PD plus gravity
compensation, clipped by the joint limit and by the quasi-static hydraulics.
The opt-in flow_elastic_time mode instead meters a speed command through the
same effort and pressure clamps. A device-local progress clock slows the plan
at 10 to 20 mm lip error, with a two-times nominal motion deadline per phase.

With a `soil` section in the configuration the machine digs an implicit MPM bed
through the preserved explicit partitioned coupling: MPM steps first against the
current body poses and a contact velocity proxy, and its collider impulses act
on the bodies as one wrench over exactly one coupling interval. The proxy has
the previous soil reaction removed with the same effective mass and inertia the
contact solve uses. Soil particles are never reset, deleted or moved by hand,
except by `Episode.remove_particles`, which the cycle without dumping uses.
"""

import time

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo

from newton_demo.common import initialize, synchronize
from newton_demo.earth_articulated.hydraulics import cylinder_state
from newton_demo.earth_articulated.kernels import (cast_wrench, collect_wrench, increment, prepare_proxy_velocity,
                                                   record_bodies, record_particles)
from newton_demo.earth_articulated.scene import bucket_boxes
from .actuation import motor_state
from .machine import forward, inverse, mass_properties, world_point
from .scene import BODIES, make_machine, make_soil, site_walls

# History columns at the controller cadence. Each joint quantity has four
# columns in the order swing, boom, stick, bucket. For the swing motor the
# actuator columns hold: speed = joint rate, force = torque, cap = inlet
# pressure, rod = outlet pressure, length = 0, transmission = 1.
FIELDS = {name: 4*i for i, name in enumerate([
    "q", "qd", "q_ref", "qd_ref", "requested_torque", "delivered_torque", "length", "actuator_speed",
    "actuator_force", "cap_pressure", "rod_pressure", "inlet_flow", "return_flow", "transmission",
    "hydraulic_saturation", "torque_saturation"])}
SCALARS = {name: 4*len(FIELDS)+i for i, name in enumerate([
    "supply_pressure", "total_flow", "hydraulic_power", "pump_power", "positive_joint_power",
    "signed_actuator_power", "soil_positive_power", "flow_exceeded"])}
WIDTH = 4*len(FIELDS)+len(SCALARS)


REMOVED_SHIFT_M = 10.       # removed particles are parked this far above where they were


def joint_field(history, name):
    return history[..., FIELDS[name]:FIELDS[name]+4]


@wp.kernel
def deactivate(remove: wp.array[int], active: int, shift: wp.vec3, model_flags: wp.array[wp.int32],
               transfer_flags: wp.array[wp.int32], material_flags: wp.array[wp.int32],
               q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """Clear the ACTIVE bit of the marked particles in place, park them and stop them."""
    i = wp.tid()
    if remove[i] != 0:
        model_flags[i] = model_flags[i] & ~active
        transfer_flags[i] = transfer_flags[i] & ~active
        material_flags[i] = material_flags[i] & ~active
        q[i] = q[i]+shift
        qd[i] = wp.vec3(0.)


@wp.kernel
def control(index: wp.array[int], q: wp.array[float], qd: wp.array[float],
    qref: wp.array3d[float], vref: wp.array3d[float], kp: wp.array[float], kd: wp.array[float],
    torque_limit: wp.array[float], mass: wp.array[float], com: wp.array[wp.vec3], lengths: wp.vec2,
    parent_pin: wp.array[wp.vec3], child_pin: wp.array[wp.vec3], cap: wp.array[float], ann: wp.array[float],
    motor: wp.vec3, maximum: float, back: float, makeup: float, margin: float, efficiency: float,
    idle_power: float, flow_limit: float, limit: int, compensate_gravity: int,
    soil_wrench: wp.array[wp.spatial_vector], body_velocity: wp.array[wp.spatial_vector],
    effort: wp.array[float], history: wp.array3d[float]):
    world = wp.tid()
    step = index[0]
    row = wp.min(step, qref.shape[0]-1)
    base = 4*world
    angles = wp.vec4(q[base], q[base+1], q[base+2], q[base+3])
    rates = wp.vec4(qd[base], qd[base+1], qd[base+2], qd[base+3])
    angle0 = angles[1]
    angle1 = angle0+angles[2]
    angle2 = angle1+angles[3]
    axis = wp.vec3(0., 1., 0.)
    elbow_x = lengths[0]*wp.cos(angle0)
    wrist_x = elbow_x+lengths[1]*wp.cos(angle1)
    c0 = wp.quat_rotate(wp.quat_from_axis_angle(axis, angle0), com[1])[0]
    c1 = elbow_x+wp.quat_rotate(wp.quat_from_axis_angle(axis, angle1), com[2])[0]
    c2 = wrist_x+wp.quat_rotate(wp.quat_from_axis_angle(axis, angle2), com[3])[0]
    # The swing axis is vertical, so gravity loads only the three arm joints.
    # Gravity torque about +Y is +m*g*x in the arm plane; compensation is its negative.
    gravity = wp.vec4(0., -9.81*(mass[1]*c0+mass[2]*c1+mass[3]*c2),
                      -9.81*(mass[2]*(c1-elbow_x)+mass[3]*(c2-elbow_x)), -9.81*mass[3]*(c2-wrist_x))
    supply = makeup+margin
    total_flow = float(0.0)
    positive_work = float(0.0)
    signed_work = float(0.0)
    soil_power = float(0.0)
    for j in range(4):
        angle = angles[j]
        rate = rates[j]
        requested = kp[j]*(qref[row, world, j]-angle)+kd[j]*(vref[row, world, j]-rate)
        if compensate_gravity != 0:
            requested += gravity[j]
        limited = wp.clamp(requested, -torque_limit[j], torque_limit[j])
        delivered = float(0.0)
        length = float(0.0)
        speed = rate
        force = float(0.0)
        high = float(0.0)
        low = float(0.0)
        inlet_flow = float(0.0)
        return_flow = float(0.0)
        inlet_pressure = float(0.0)
        transmission = float(1.0)
        if j == 0:
            state = motor_state(limited, rate, motor[0], motor[1], motor[2], maximum, back, makeup, margin, limit)
            delivered = state.torque
            force = state.torque
            high = state.inlet_pressure
            low = state.outlet_pressure
            inlet_flow = state.inlet_flow
            return_flow = state.inlet_flow
            inlet_pressure = state.inlet_pressure
        else:
            pin = wp.quat_rotate(wp.quat_from_axis_angle(axis, angle), child_pin[j-1])
            delta = pin-parent_pin[j-1]
            length = wp.length(delta)
            transmission = wp.dot(delta, wp.cross(axis, pin))/length
            # A near-toggle state stays finite and is reported as a failed run.
            denominator = wp.where(wp.abs(transmission) > 1.0e-8, transmission, 1.0e-8)
            speed = transmission*rate
            cylinder = cylinder_state(limited/denominator, speed, cap[j-1], ann[j-1], maximum, back, makeup, margin, limit)
            delivered = cylinder.force*transmission
            force = cylinder.force
            high = cylinder.cap_pressure
            low = cylinder.rod_pressure
            inlet_flow = cylinder.inlet_flow
            return_flow = cylinder.return_flow
            inlet_pressure = cylinder.inlet_pressure
        effort[base+j] = delivered
        history[step, world, j] = angle
        history[step, world, 4+j] = rate
        history[step, world, 8+j] = qref[row, world, j]
        history[step, world, 12+j] = vref[row, world, j]
        history[step, world, 16+j] = requested
        history[step, world, 20+j] = delivered
        history[step, world, 24+j] = length
        history[step, world, 28+j] = speed
        history[step, world, 32+j] = force
        history[step, world, 36+j] = high
        history[step, world, 40+j] = low
        history[step, world, 44+j] = inlet_flow
        history[step, world, 48+j] = return_flow
        history[step, world, 52+j] = transmission
        history[step, world, 56+j] = wp.where(wp.abs(delivered-limited) > .01, 1., 0.)
        history[step, world, 60+j] = wp.where(wp.abs(requested-limited) > .01, 1., 0.)
        if inlet_flow > 0.0:
            supply = wp.max(supply, inlet_pressure+margin)
        total_flow += inlet_flow
        positive_work += wp.max(0., delivered*rate)
        signed_work += force*speed
        soil_power += wp.max(0., -wp.dot(soil_wrench[base+j], body_velocity[base+j]))
    power = supply*total_flow
    history[step, world, 64] = supply
    history[step, world, 65] = total_flow
    history[step, world, 66] = power
    history[step, world, 67] = power/efficiency+idle_power
    history[step, world, 68] = positive_work
    history[step, world, 69] = signed_work
    history[step, world, 70] = soil_power
    history[step, world, 71] = wp.where(total_flow > flow_limit, 1., 0.)


# Flow mode reuses control's clamps and measured pressure/work accounting. These
# gains define a sampled speed servo, not a hydraulic compressibility model.
# At the default 1.25 ms control/rigid steps, 800 1/s remains linearly stable
# over the replay poses, whereas 1000 1/s does not. Use half the stable value.
FLOW_POSITION_GAIN = 400.  # 1/s; speed gain is the existing kd [Nm s/rad]
CLOCK_FULL_ERROR_M = .010
CLOCK_STOP_ERROR_M = .020
EARLY_CURL_FILTER_S = .050  # 10-18 Hz replay ripple is attenuated to 30-17%.


@wp.func
def lip_point(q: wp.vec4, lengths: wp.vec2, bucket: wp.vec2, pivot: wp.vec2):
    a, b, c = q[1], q[1]+q[2], q[1]+q[2]+q[3]
    r = pivot[0]+lengths[0]*wp.cos(a)+lengths[1]*wp.cos(b)-bucket[0]*wp.cos(c)-bucket[1]*wp.sin(c)
    z = pivot[1]-lengths[0]*wp.sin(a)-lengths[1]*wp.sin(b)+bucket[0]*wp.sin(c)-bucket[1]*wp.cos(c)
    return wp.vec3(r*wp.cos(q[0]), r*wp.sin(q[0]), z)


@wp.func
def shared_flow_scale(command: wp.vec4, transmission: wp.vec4, cap: wp.array[float],
                      ann: wp.array[float], motor_flow: float, flow_limit: float):
    # Reserve the driving motor flow (also bounds its smaller makeup flow).
    flow = motor_flow*wp.abs(command[0])
    for j in range(1, 4):
        speed = transmission[j]*command[j]
        flow += wp.abs(speed)*wp.where(speed >= 0., cap[j-1], ann[j-1])
    return wp.min(1., flow_limit/wp.max(flow, 1.0e-20))


@wp.kernel
def elastic_reference(index: wp.array[int], q: wp.array[float], qref: wp.array3d[float],
    vref: wp.array3d[float], progress: wp.array[float], phase: wp.array[int],
    deadlines: wp.array2d[int], phase_count: wp.array[int], done: wp.array[int],
    lengths: wp.vec2, bucket: wp.vec2, pivot: wp.vec2, parent: wp.array[wp.vec3],
    child: wp.array[wp.vec3], cap: wp.array[float], ann: wp.array[float], motor_flow: float,
    flow_limit: float, gain: float, rate: wp.array[float], sampled_q: wp.array3d[float],
    sampled_v: wp.array3d[float], execution: wp.array3d[float]):
    world = wp.tid()
    step, base = index[0], 4*world
    row = progress[world]
    low = wp.min(int(row), qref.shape[0]-2)
    alpha = row-float(low)
    target, velocity, angles = wp.vec4(), wp.vec4(), wp.vec4()
    for j in range(4):
        target[j] = wp.lerp(qref[low, world, j], qref[low+1, world, j], alpha)
        velocity[j] = wp.lerp(vref[low, world, j], vref[low+1, world, j], alpha)
        angles[j] = q[base+j]
    error = wp.length(lip_point(target, lengths, bucket, pivot)-lip_point(angles, lengths, bucket, pivot))
    advance = wp.clamp((CLOCK_STOP_ERROR_M-error)/(CLOCK_STOP_ERROR_M-CLOCK_FULL_ERROR_M), 0., 1.)
    current = wp.min(phase[world], phase_count[world]-1)
    if row >= float(deadlines[world, current]):
        advance = 1.  # Dwell uses wall time; it cannot rescue a missed arrival.
    if done[world] != 0:
        advance = 0.
    command = advance*velocity+gain*(target-angles)
    transmission = wp.vec4(1., 0., 0., 0.)
    axis = wp.vec3(0., 1., 0.)
    for j in range(1, 4):
        pin = wp.quat_rotate(wp.quat_from_axis_angle(axis, angles[j]), child[j-1])
        delta = pin-parent[j-1]
        transmission[j] = wp.dot(delta, wp.cross(axis, pin))/wp.length(delta)
    scale = shared_flow_scale(command, transmission, cap, ann, motor_flow, flow_limit)
    command *= scale
    rate[world] = advance
    execution[step, world, 0] = row
    execution[step, world, 1] = advance
    execution[step, world, 2] = scale
    for j in range(4):
        sampled_q[step, world, j] = target[j]
        sampled_v[step, world, j] = command[j]
        execution[step, world, 3+j] = command[j]


@wp.kernel
def elastic_advance(index: wp.array[int], rate: wp.array[float], progress: wp.array[float],
    phase: wp.array[int], phase_start: wp.array[int], deadlines: wp.array2d[int],
    ends: wp.array2d[int], phase_count: wp.array[int], arrivals: wp.array2d[int],
    expired: wp.array2d[int], done: wp.array[int], finish_step: wp.array[int],
    q: wp.array[float], qd: wp.array[float], finish_q: wp.array2d[float], finish_qd: wp.array2d[float]):
    world = wp.tid()
    if done[world] != 0:
        return
    p, step = phase[world], index[0]
    deadline, end = deadlines[world, p], ends[world, p]
    start_row = int(0)
    if p > 0:
        start_row = ends[world, p-1]
    row = progress[world]
    if arrivals[world, p] < 0:
        row = wp.min(row+rate[world], float(deadline))
        if row >= float(deadline):
            arrivals[world, p] = step
        elif step-phase_start[world] >= 2*(deadline-start_row):
            expired[world, p] = 1
            done[world] = 1
    else:
        row = wp.min(row+1., float(end))
    progress[world] = row
    if row >= float(end):
        if p+1 == phase_count[world]:
            done[world] = 1
        phase_start[world] = step
        phase[world] = p+1
    if done[world] != 0:
        finish_step[world] = step
        for j in range(4):
            finish_q[world, j] = q[4*world+j]
            finish_qd[world, j] = qd[4*world+j]


@wp.kernel
def early_curl_update(index: wp.array[int], history: wp.array3d[float], alpha: float, threshold: float,
    filtered: wp.array[float], filtered_history: wp.array2d[float], cut_phase: wp.array[int],
    progress: wp.array[float], phase: wp.array[int], phase_start: wp.array[int],
    lookup: wp.array2d[int], exit_lookup: wp.array2d[int], curl_steps: wp.array[int],
    deadlines: wp.array2d[int], ends: wp.array2d[int], arrivals: wp.array2d[int], done: wp.array[int],
    trip_step: wp.array[int], trip_torque: wp.array[float], trip_row: wp.array[float],
    exit_row: wp.array[int], branch_row: wp.array[int], unavailable_step: wp.array[int]):
    world = wp.tid()
    step = index[0]
    value = filtered[world]+alpha*(wp.abs(history[step-1, world, 22])-filtered[world])
    filtered[world] = value
    filtered_history[step-1, world] = value
    cut = cut_phase[world]
    if cut < 0 or phase[world] != cut or done[world] != 0 or trip_step[world] >= 0:
        return
    if value < threshold:
        return
    row = progress[world]
    branch = lookup[int(row), world]
    if branch < 0:
        if unavailable_step[world] < 0:
            unavailable_step[world] = step
        return
    trip_step[world] = step
    trip_torque[world] = value
    trip_row[world] = row
    exit_row[world] = exit_lookup[int(row), world]
    branch_row[world] = branch
    arrivals[world, cut] = step
    # The curl's own clock and 2x timeout start here, independently in each world.
    ends[world, cut] = branch
    deadlines[world, cut+1] = branch+curl_steps[world]
    ends[world, cut+1] = branch+curl_steps[world]
    phase[world] = cut+1
    phase_start[world] = step
    progress[world] = float(branch)


class Episode:
    """Machine state that persists across cycles; one cycle reference per world at a time."""

    def __init__(self, config, initial_pose, maximum_cycle_s, statics=()):
        self.config = config
        sim, arm, hyd = [config[k] for k in ["simulation", "excavator", "hydraulics"]]
        self.execution = sim.get("execution", "pd_fixed_time")
        assert self.execution in ("pd_fixed_time", "flow_elastic_time")
        self.elastic = self.execution == "flow_elastic_time"
        self.early_curl_enabled = self.elastic and "early_curl_stick_torque_nm" in config["motion"]
        self.device = initialize(sim["device"])
        self.statics = [*statics, *(site_walls(config) if "soil" in config else [])]
        statics = self.statics
        self.worlds = sim["world_count"]
        ratios = [sim["coupling_dt_s"]/sim["rigid_dt_s"], sim["control_dt_s"]/sim["rigid_dt_s"],
                  sim["coupling_dt_s"]/sim["control_dt_s"]]
        assert all(r >= 1 and np.isclose(r, round(r)) for r in ratios), "coupling, control and rigid steps must nest"
        self.substeps, self.control_stride = round(ratios[0]), round(ratios[1])
        assert self.substeps % 2 == 0, "An even number of rigid steps keeps the state buffers in place for the captured graph"
        self.maximum_controls = round(maximum_cycle_s/sim["control_dt_s"])
        self.maximum_couplings = round(maximum_cycle_s/sim["coupling_dt_s"])
        start = time.perf_counter()
        initial_q = inverse(initial_pose, config)[0]
        with wp.ScopedDevice(self.device):
            self.model = make_machine(config, initial_q, self.device, statics)
            self.state0, self.state1 = self.model.state(), self.model.state()
            self.control_data = self.model.control()
            for state in [self.state0, self.state1]:
                newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, state)
            self.rigid = SolverMuJoCo(self.model, separate_worlds=True, iterations=sim["rigid_iterations"],
                ls_iterations=sim["rigid_ls_iterations"], njmax=sim["rigid_constraint_capacity"],
                nconmax=sim["rigid_contact_capacity"], strict_capacity=True)
            self.wrench = wp.zeros(self.model.body_count, dtype=wp.spatial_vector)
            self.control_index = wp.zeros(1, dtype=int)
            self.coupling_index = wp.zeros(1, dtype=int)
            self.history = wp.zeros((self.maximum_controls, self.worlds, WIDTH), dtype=float)
            shape = (self.maximum_couplings+1, self.model.body_count)
            self.body_poses = wp.zeros(shape, dtype=wp.transform)
            self.body_velocities = wp.zeros(shape, dtype=wp.spatial_vector)
            self.body_wrenches = wp.zeros(shape, dtype=wp.spatial_vector)
            self.qref = wp.zeros((self.maximum_controls+1, self.worlds, 4), dtype=float)
            self.vref = wp.zeros((self.maximum_controls+1, self.worlds, 4), dtype=float)
            self.kp, self.kd, self.torque_limit = [wp.array(arm[k], dtype=float) for k in ["kp", "kd", "torque_limits_nm"]]
            mass, com, _ = mass_properties(config)
            self.mass, self.com = wp.array(mass, dtype=float), wp.array(com, dtype=wp.vec3)
            self.parent_pins = wp.array(hyd["parent_pins_m"], dtype=wp.vec3)
            self.child_pins = wp.array(hyd["child_pins_m"], dtype=wp.vec3)
            cap = np.pi*np.array(hyd["bore_diameter_m"])**2/4
            self.cap = wp.array(cap, dtype=float)
            self.ann = wp.array(cap-np.pi*np.array(hyd["rod_diameter_m"])**2/4, dtype=float)
            reference = np.tile(initial_q, (self.maximum_controls+1, self.worlds, 1))
            self.qref.assign(reference)
            if self.elastic:
                self.make_execution_buffers()
            self.graph = self.mpm = None
            if "soil" in config:
                self.make_soil_buffers()
            self.coupled_step()   # compile and allocate before any capture or timing
            self.restore_initial(initial_q)
            if sim["cuda_graph"] and self.device.is_cuda:
                with wp.ScopedCapture(device=self.device) as capture:
                    self.coupled_step()
                self.graph = capture.graph
                self.restore_initial(initial_q)
        synchronize(self.device)
        self.setup_seconds = time.perf_counter()-start
        self.elapsed_s = 0.

    def make_execution_buffers(self):
        # Capacity follows the reference buffer; no host array is read by a graph.
        worlds, rows = self.worlds, self.maximum_controls+1
        self.progress = wp.zeros(worlds, dtype=float)
        self.clock_rate = wp.zeros(worlds, dtype=float)
        self.phase_index = wp.zeros(worlds, dtype=int)
        self.phase_start = wp.zeros(worlds, dtype=int)
        self.phase_count = wp.ones(worlds, dtype=int)
        self.phase_deadlines = wp.full((worlds, rows), self.maximum_controls, dtype=int)
        self.phase_ends = wp.full((worlds, rows), self.maximum_controls, dtype=int)
        self.phase_arrivals = wp.full((worlds, rows), -1, dtype=int)
        self.phase_expired = wp.zeros((worlds, rows), dtype=int)
        self.execution_done = wp.zeros(worlds, dtype=int)
        self.finish_step = wp.zeros(worlds, dtype=int)
        self.finish_q = wp.zeros((worlds, 4), dtype=float)
        self.finish_qd = wp.zeros((worlds, 4), dtype=float)
        self.execution_history = wp.zeros((self.maximum_controls, worlds, 7), dtype=float)
        self.sampled_q = wp.zeros_like(self.qref)
        self.sampled_v = wp.zeros_like(self.vref)
        self.zero_kp = wp.zeros(4, dtype=float)
        if self.early_curl_enabled:
            self.filtered_stick = wp.zeros(worlds, dtype=float)
            self.filtered_stick_history = wp.zeros((self.maximum_controls, worlds), dtype=float)
            self.early_cut_phase = wp.full(worlds, -1, dtype=int)
            self.curl_steps = wp.zeros(worlds, dtype=int)
            self.branch_lookup = wp.full((rows, worlds), -1, dtype=int)
            self.exit_lookup = wp.full((rows, worlds), -1, dtype=int)
            self.trip_step = wp.full(worlds, -1, dtype=int)
            self.trip_torque = wp.zeros(worlds, dtype=float)
            self.trip_row = wp.zeros(worlds, dtype=float)
            self.exit_row = wp.full(worlds, -1, dtype=int)
            self.branch_row = wp.full(worlds, -1, dtype=int)
            self.unavailable_step = wp.full(worlds, -1, dtype=int)

    def clear_execution(self):
        for array in (self.progress, self.clock_rate, self.phase_index, self.phase_start,
                      self.phase_expired, self.execution_done, self.finish_step, self.execution_history):
            array.zero_()
        self.phase_arrivals.fill_(-1)
        if self.early_curl_enabled:
            for array in (self.filtered_stick, self.filtered_stick_history, self.trip_torque, self.trip_row):
                array.zero_()
            for array in (self.trip_step, self.exit_row, self.branch_row, self.unavailable_step):
                array.fill_(-1)

    def make_soil_buffers(self):
        from .contact import SERIES
        config, sim = self.config, self.config["simulation"]
        assert self.device.is_cuda, "Coupled MPM uses CUDA"
        (self.soil_model, self.mpm, self.soil_state, self.particles_per_world, self.proxy_mass,
         self.proxy_inverse_inertia) = make_soil(config, self.model, self.rigid, self.state0, self.statics, self.device)
        count, steps = self.soil_model.particle_count, self.maximum_couplings+1
        self.initial_particles = wp.clone(self.soil_model.particle_q)
        self.proxy_velocity = wp.zeros_like(self.state0.body_qd)
        self.wrench_accumulated = wp.zeros((self.model.body_count, 6), dtype=wp.float64)
        self.passage_last = wp.zeros(count, dtype=int)
        self.passage_event = wp.zeros((count, 4), dtype=int)
        self.passage_leave = wp.zeros(count, dtype=wp.vec3)
        self.floor_event = wp.zeros(count, dtype=int)
        self.floor_where = wp.zeros((count, 2), dtype=wp.vec3)
        self.passage_series = wp.zeros((steps, self.worlds, len(SERIES)), dtype=float)
        self.passage_depth = wp.zeros((steps, self.worlds), dtype=float)
        self.soil_momentum = wp.zeros((steps, 3), dtype=wp.float64)
        self.collider_impulse = wp.zeros((steps, 6), dtype=wp.float64)
        length, _, height = config["excavator"]["bucket_size_m"]
        boxes = bucket_boxes(config)
        self.box_centers = wp.array([np.asarray(c)-[length, 0, height] for c, _ in boxes], dtype=wp.vec3)
        self.box_halves = wp.array([h for _, h in boxes], dtype=wp.vec3)
        self.snapshot_stride = max(1, round(1/config["visualization"]["particle_fps"]/sim["coupling_dt_s"]))
        frames = steps//self.snapshot_stride+1 if config["visualization"]["record_particles"] else 1
        self.snapshots = wp.zeros((frames, self.particles_per_world), dtype=wp.vec3)
        self.cycle_logs = [self.passage_event, self.passage_leave, self.floor_event, self.floor_where,
                           self.passage_series, self.passage_depth, self.soil_momentum, self.collider_impulse]

    def restore_initial(self, initial_q):
        """Used only while the constructor warms up and captures the step."""
        if self.mpm is not None:
            self.soil_state.particle_q.assign(self.initial_particles)
            self.soil_state.particle_qd.zero_()
            self.mpm.reset(self.soil_state)
            for array in [self.proxy_velocity, self.passage_last, *self.cycle_logs]:
                array.zero_()
        if self.elastic:
            self.clear_execution()
        q = np.tile(initial_q, self.worlds)
        for state in [self.state0, self.state1]:
            state.joint_q.assign(q)
            state.joint_qd.zero_()
            newton.eval_fk(self.model, state.joint_q, state.joint_qd, state)
        self.control_data.joint_f.zero_()
        self.wrench.zero_()
        for array in [self.control_index, self.coupling_index, self.history, self.body_poses,
                      self.body_velocities, self.body_wrenches]:
            array.zero_()

    def record(self):
        wp.launch(record_bodies, dim=self.model.body_count, inputs=[self.coupling_index, self.state0.body_q,
            self.state0.body_qd, self.wrench, self.body_poses, self.body_velocities, self.body_wrenches],
            device=self.device)
        if self.mpm is None:
            return
        from .contact import monitor_floor, monitor_passage, sum_momentum
        arm, sim = self.config["excavator"], self.config["simulation"]
        count, points = self.soil_model.particle_count, self.soil_state.particle_q
        wp.launch(monitor_passage, dim=count, inputs=[self.coupling_index, points, self.soil_model.particle_mass,
            self.state0.body_q, BODIES, BODIES-1, self.particles_per_world, wp.vec3(*arm["bucket_size_m"]),
            arm["wall_thickness_m"], self.box_centers, self.box_halves, .25*arm["wall_thickness_m"],
            self.passage_last, self.passage_event, self.passage_leave, self.passage_series, self.passage_depth],
            device=self.device)
        wp.launch(monitor_floor, dim=count, inputs=[self.coupling_index, points, self.state0.body_q, BODIES, BODIES-1,
            self.particles_per_world, .5*sim["grid_spacing_m"]-self.config["site"]["floor_z_m"], self.floor_event,
            self.floor_where], device=self.device)
        wp.launch(sum_momentum, dim=count, inputs=[self.coupling_index, self.soil_state.particle_qd,
            self.soil_model.particle_mass, self.soil_momentum], device=self.device)
        if self.config["visualization"]["record_particles"]:
            wp.launch(record_particles, dim=self.particles_per_world, inputs=[self.coupling_index,
                self.snapshot_stride, points, self.snapshots], device=self.device)

    def soil_step(self):
        """One MPM step against the current bodies; its collider impulses become the body wrench."""
        from .contact import sum_impulse
        dt, count = self.config["simulation"]["coupling_dt_s"], self.model.body_count
        self.soil_state.body_q = self.state0.body_q
        wp.launch(prepare_proxy_velocity, dim=count, inputs=[dt, self.state0.body_q, self.state0.body_qd, self.wrench,
            self.proxy_mass, self.proxy_inverse_inertia, self.proxy_velocity], device=self.device)
        self.soil_state.body_qd = self.proxy_velocity
        self.wrench_accumulated.zero_()
        self.mpm.step(self.soil_state, self.soil_state, None, None, dt)
        impulses, positions, ids = self.mpm.collect_collider_impulses(self.soil_state)
        wp.launch(sum_impulse, dim=ids.shape[0], inputs=[self.coupling_index, impulses, ids,
            self.mpm.collider_body_index, self.collider_impulse], device=self.device)
        wp.launch(collect_wrench, dim=ids.shape[0], inputs=[dt, impulses, positions, ids, self.mpm.collider_body_index,
            self.state0.body_q, self.model.body_com, self.wrench_accumulated], device=self.device)
        wp.launch(cast_wrench, dim=count, inputs=[self.wrench_accumulated, self.wrench], device=self.device)
        # The body log of this step keeps its pose and velocity and gets the wrench applied over the interval.
        wp.launch(record_bodies, dim=count, inputs=[self.coupling_index, self.state0.body_q, self.state0.body_qd,
            self.wrench, self.body_poses, self.body_velocities, self.body_wrenches], device=self.device)

    def coupled_step(self):
        sim, arm, hyd = [self.config[k] for k in ["simulation", "excavator", "hydraulics"]]
        motor = hyd["swing_motor"]
        self.record()
        if self.mpm is not None:
            self.soil_step()
        for substep in range(self.substeps):
            if substep % self.control_stride == 0:
                qref, vref, kp = self.qref, self.vref, self.kp
                if self.elastic:
                    wp.launch(elastic_reference, dim=self.worlds, inputs=[self.control_index, self.state0.joint_q,
                        self.qref, self.vref, self.progress, self.phase_index, self.phase_deadlines,
                        self.phase_count, self.execution_done, wp.vec2(*arm["link_lengths_m"]),
                        wp.vec2(arm["bucket_size_m"][0], arm["bucket_size_m"][2]), wp.vec2(*arm["boom_pivot_m"]),
                        self.parent_pins, self.child_pins, self.cap, self.ann,
                        motor["displacement_m3_per_rad"]/motor["volumetric_efficiency"],
                        hyd["total_flow_limit_m3_s"], FLOW_POSITION_GAIN, self.clock_rate,
                        self.sampled_q, self.sampled_v, self.execution_history], device=self.device)
                    qref, vref, kp = self.sampled_q, self.sampled_v, self.zero_kp
                wp.launch(control, dim=self.worlds, inputs=[self.control_index, self.state0.joint_q,
                    self.state0.joint_qd, qref, vref, kp, self.kd, self.torque_limit, self.mass,
                    self.com, wp.vec2(*arm["link_lengths_m"]), self.parent_pins, self.child_pins, self.cap, self.ann,
                    wp.vec3(motor["displacement_m3_per_rad"], motor["mechanical_efficiency"], motor["volumetric_efficiency"]),
                    hyd["pressure_limit_pa"], hyd["return_pressure_pa"], hyd["minimum_inlet_pressure_pa"],
                    hyd["valve_margin_pa"], hyd["pump_efficiency"], hyd["idle_power_w"], hyd["total_flow_limit_m3_s"],
                    int(hyd["mode"] == "quasistatic_limited"), int(arm["gravity_compensation"]), self.wrench,
                    self.state0.body_qd, self.control_data.joint_f, self.history], device=self.device)
                wp.launch(increment, dim=1, inputs=[self.control_index], device=self.device)
            self.state0.clear_forces()
            self.state0.body_f.assign(self.wrench)
            self.rigid.step(self.state0, self.state1, self.control_data, None, sim["rigid_dt_s"])
            self.state0, self.state1 = self.state1, self.state0
            if self.elastic and (substep+1) % self.control_stride == 0:
                wp.launch(elastic_advance, dim=self.worlds, inputs=[self.control_index, self.clock_rate,
                    self.progress, self.phase_index, self.phase_start, self.phase_deadlines, self.phase_ends,
                    self.phase_count, self.phase_arrivals, self.phase_expired, self.execution_done,
                    self.finish_step, self.state0.joint_q, self.state0.joint_qd, self.finish_q, self.finish_qd],
                    device=self.device)
                if self.early_curl_enabled:
                    wp.launch(early_curl_update, dim=self.worlds, inputs=[self.control_index, self.history,
                        1.-np.exp(-sim["control_dt_s"]/EARLY_CURL_FILTER_S),
                        self.config["motion"]["early_curl_stick_torque_nm"], self.filtered_stick,
                        self.filtered_stick_history, self.early_cut_phase, self.progress, self.phase_index,
                        self.phase_start, self.branch_lookup, self.exit_lookup, self.curl_steps,
                        self.phase_deadlines, self.phase_ends, self.phase_arrivals, self.execution_done,
                        self.trip_step, self.trip_torque, self.trip_row, self.exit_row, self.branch_row,
                        self.unavailable_step], device=self.device)
        wp.launch(increment, dim=1, inputs=[self.coupling_index], device=self.device)

    def advance(self):
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.coupled_step()

    def clear_logs(self):
        if self.elastic:
            self.clear_execution()
        for array in [self.control_index, self.coupling_index, self.history, self.body_poses,
                      self.body_velocities, self.body_wrenches, *(self.cycle_logs if self.mpm is not None else [])]:
            array.zero_()

    def settle(self, seconds):
        """Let the bed come to rest under the parked machine. Returns the settled particles."""
        sim = self.config["simulation"]
        steps = round(seconds/sim["coupling_dt_s"])
        assert steps*sim["coupling_dt_s"] <= self.maximum_controls*sim["control_dt_s"], "Settling is longer than the log"
        self.clear_logs()
        for _ in range(steps):
            self.advance()
        self.clear_logs()
        self.passage_last.zero_()
        synchronize(self.device)
        self.elapsed_s += steps*sim["coupling_dt_s"]
        return self.particles()

    def particles(self):
        """Current particle positions and velocities per world, and the particle mass."""
        shape = (self.worlds, self.particles_per_world, 3)
        return {"positions": self.soil_state.particle_q.numpy().reshape(shape),
                "velocities": self.soil_state.particle_qd.numpy().reshape(shape),
                "mass": float(self.soil_model.particle_mass.numpy()[0])}

    def remove_particles(self, mask):
        """Take soil particles out of the simulation for good. Returns the removed mass per world in kg.

        `mask` is (worlds, particles_per_world) bool. The MPM solver skips a particle whose ACTIVE
        flag is cleared: it carries no mass to the grid, opens no grid cell and is not moved. The
        solver reads its own two copies of the flags (`_mpm_model`, private to Newton 1.8.0). The
        bit is cleared in place in the model's array and in both copies, because the captured
        graph keeps reading the arrays it was captured with. Removed particles are parked
        `REMOVED_SHIFT_M` higher, at rest, so that no monitor finds them near the bucket again.
        """
        mask = np.asarray(mask, dtype=bool).reshape(self.worlds, self.particles_per_world).copy()
        mask &= self.active_particles()
        copies = self.mpm._mpm_model
        wp.launch(deactivate, dim=mask.size, inputs=[wp.array(mask.ravel().astype(np.int32), dtype=int, device=self.device),
            int(newton.ParticleFlags.ACTIVE), wp.vec3(0., 0., REMOVED_SHIFT_M), self.soil_model.particle_flags,
            copies.particle_flags, copies.material_particle_flags, self.soil_state.particle_q,
            self.soil_state.particle_qd], device=self.device)
        return mask.sum(axis=1)*float(self.soil_model.particle_mass.numpy()[0])

    def active_particles(self):
        """Per world, which particles the MPM solver still simulates, read from its own flags."""
        active = int(newton.ParticleFlags.ACTIVE)
        flags = [array.numpy() & active for array in (self.soil_model.particle_flags, self.mpm._mpm_model.particle_flags,
                                                       self.mpm._mpm_model.material_particle_flags)]
        assert np.array_equal(flags[0], flags[1]) and np.array_equal(flags[0], flags[2]), "The three flag arrays disagree"
        return (flags[0] != 0).reshape(self.worlds, self.particles_per_world)

    def run_cycle(self, references):
        """Advance one cycle. `references` holds one `motion.build` result per world, all the same length."""
        sim = self.config["simulation"]
        assert len(references) == self.worlds
        controls = len(references[0]["times"])-1
        assert all(len(ref["times"]) == controls+1 for ref in references) and controls <= self.maximum_controls
        couplings = controls*sim["control_dt_s"]/sim["coupling_dt_s"]
        assert np.isclose(couplings, round(couplings)), "A cycle must be a whole number of coupling steps"
        couplings = round(couplings)
        branch_plans = self.load_curl_branches(references) if self.early_curl_enabled else None
        for array, key in [(self.qref, "q"), (self.vref, "qd")]:
            if branch_plans is None:
                values = np.stack([ref[key] for ref in references], axis=1)
                tail = values[-1:] if key == "q" else np.zeros_like(values[-1:])
                array.assign(np.concatenate([values, np.repeat(tail, self.maximum_controls-controls, axis=0)]))
            else:
                values = np.zeros(array.shape, dtype=np.float32)
                for world, (ref, plan) in enumerate(zip(references, branch_plans)):
                    packed = np.concatenate([ref[key], *[b["reference"][key] for b in plan["branches"]]])
                    values[:len(packed), world] = packed
                    if key == "q":
                        values[len(packed):, world] = packed[-1]
                array.assign(values)
        self.clear_logs()
        if self.elastic:
            shape = (self.worlds, self.maximum_controls+1)
            deadlines, ends = np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=np.int32)
            for world, ref in enumerate(references):
                count = len(ref["phase_names"])
                deadlines[world, :count] = ref["deadline_steps"]
                ends[world, :count] = [np.flatnonzero(ref["phase"] == p)[-1] for p in range(count)]
            self.phase_deadlines.assign(deadlines)
            self.phase_ends.assign(ends)
            self.phase_count.assign(np.array([len(ref["phase_names"]) for ref in references], dtype=np.int32))
        synchronize(self.device)
        start = time.perf_counter()
        if self.elastic:
            couplings = 0
            while couplings < self.maximum_couplings:
                self.advance()
                couplings += 1
                if self.execution_done.numpy().all():
                    break
            controls = couplings*self.substeps//self.control_stride
        else:
            for _ in range(couplings):
                self.advance()
        self.record()
        synchronize(self.device)
        wall = time.perf_counter()-start
        shape = (couplings+1, self.worlds, BODIES)
        record = {"times": references[0]["times"][:-1], "history": self.history.numpy()[:controls],
                  "body_times": np.arange(couplings+1)*sim["coupling_dt_s"],
                  "body_poses": self.body_poses.numpy()[:couplings+1].reshape(*shape, 7),
                  "body_velocities": self.body_velocities.numpy()[:couplings+1].reshape(*shape, 6),
                  "body_wrenches": self.body_wrenches.numpy()[:couplings+1].reshape(*shape, 6),
                  "reference_pose": np.stack([ref["pose"] for ref in references], axis=1),
                  "final_q": self.state0.joint_q.numpy().reshape(self.worlds, 4),
                  "final_qd": self.state0.joint_qd.numpy().reshape(self.worlds, 4),
                  "start_s": self.elapsed_s, "wall_seconds": wall}
        if self.elastic:
            execution = self.execution_history.numpy()[:controls].copy()
            progress = np.vstack([execution[:, :, 0], self.progress.numpy()[None]])
            record.update(times=np.arange(controls)*sim["control_dt_s"], execution=self.execution,
                execution_history=execution, reference_progress=progress,
                phase_arrival_steps=self.phase_arrivals.numpy().copy(),
                phase_expired=self.phase_expired.numpy().copy(),
                finish_steps=self.finish_step.numpy().copy(), finish_q=self.finish_q.numpy().copy(),
                finish_qd=self.finish_qd.numpy().copy(),
                reference_pose=np.stack([np.column_stack([np.interp(progress[:, w], np.arange(len(ref["times"])),
                    ref["pose"][:, j]) for j in range(4)]) for w, ref in enumerate(references)], axis=1))
            if branch_plans is not None:
                self.record_curl_branches(record, references, branch_plans)
        if self.mpm is not None:
            final = self.particles()
            record.update(particles=final["positions"], particle_velocities=final["velocities"],
                particle_mass=final["mass"], passage_series=self.passage_series.numpy()[:couplings+1],
                passage_depth=self.passage_depth.numpy()[:couplings+1],
                passage_event=self.passage_event.numpy().reshape(self.worlds, -1, 4),
                passage_leave=self.passage_leave.numpy().reshape(self.worlds, -1, 3),
                floor_event=self.floor_event.numpy().reshape(self.worlds, -1),
                floor_where=self.floor_where.numpy().reshape(self.worlds, -1, 2, 3),
                soil_momentum=self.soil_momentum.numpy()[:couplings+1],
                collider_impulse=self.collider_impulse.numpy()[:couplings+1])
            if self.config["visualization"]["record_particles"]:
                record["particle_snapshots"] = self.snapshots.numpy()[:couplings//self.snapshot_stride+1]
                record["particle_snapshot_times"] = np.arange(couplings//self.snapshot_stride+1)*self.snapshot_stride*sim["coupling_dt_s"]
                record["particle_radius"] = float(self.soil_model.particle_radius.numpy()[0])
        self.elapsed_s += controls*sim["control_dt_s"]
        return record

    def load_curl_branches(self, references):
        from .dig import early_curl_branches
        plans = [early_curl_branches(ref, self.config) for ref in references]
        lookup = np.full((self.maximum_controls+1, self.worlds), -1, dtype=np.int32)
        exits = lookup.copy()
        counts, cuts, sizes = [], [], []
        for world, (ref, plan) in enumerate(zip(references, plans)):
            offset = len(ref["times"])
            counts.append(0)
            cuts.append(1 if ref["phase_names"] == ["approach", "cut", "curl"] else -1)
            for branch in plan["branches"]:
                branch["offset"] = offset
                lookup[branch["exit_step"]:, world] = offset
                exits[branch["exit_step"]:, world] = branch["exit_step"]
                counts[-1] = len(branch["reference"]["times"])-1
                offset += counts[-1]+1
            sizes.append(offset)
        self.branch_lookup.assign(lookup)
        self.exit_lookup.assign(exits)
        self.curl_steps.assign(np.asarray(counts, dtype=np.int32))
        self.early_cut_phase.assign(np.asarray(cuts, dtype=np.int32))
        if max(sizes) > self.qref.shape[0]:
            # Only preflight reallocates. Recapture bindings before stepping; the
            # graph's filter, lookup, jump and clock never copy state to the host.
            self.qref = wp.zeros((max(sizes), self.worlds, 4), dtype=float, device=self.device)
            self.vref = wp.zeros_like(self.qref)
            if self.graph is not None:
                with wp.ScopedDevice(self.device), wp.ScopedCapture(device=self.device) as capture:
                    self.coupled_step()
                self.graph = capture.graph
        return plans

    def record_curl_branches(self, record, references, plans):
        from .dig import branched_reference
        used, rows = [], []
        trips, torques, exits = self.trip_step.numpy(), self.trip_torque.numpy(), self.exit_row.numpy()
        trip_rows, unavailable = self.trip_row.numpy(), self.unavailable_step.numpy()
        dt = self.config["simulation"]["control_dt_s"]
        phase = np.zeros(record["reference_progress"].shape, dtype=np.int32)
        for world, (reference, plan) in enumerate(zip(references, plans)):
            branch = next((b for b in plan["branches"] if b["exit_step"] == exits[world]), None)
            selected = branched_reference(reference, branch) if branch is not None else reference
            used.append(selected)
            progress = record["reference_progress"][:, world]
            phase[:, world] = reference["phase"][np.minimum(progress.astype(int), len(reference["phase"])-1)]
            fraction = None
            if "cut" in reference["phase_names"]:
                cut = reference["phase_names"].index("cut")
                first = int(np.flatnonzero(reference["phase"] == cut-1)[-1]) if cut else 0
                last = reference["deadline_steps"][cut]
                path = world_point(reference["pose"][first:last+1], self.config)
                distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
                fraction = (float(np.interp(progress[-1]-first, np.arange(len(distance)), distance)/distance[-1])
                            if distance[-1] > 0 else float(progress[-1] >= last))
            jump = None
            if branch is not None:
                on_branch = progress >= branch["offset"]
                progress[on_branch] += branch["exit_step"]-branch["offset"]
                # Until the jump the lip really followed the nominal cut, even
                # the few samples just ahead of the chosen earlier exit.
                record["reference_pose"][on_branch, world] = np.column_stack([
                    np.interp(progress[on_branch], np.arange(len(selected["times"])), selected["pose"][:, j]) for j in range(4)])
                phase[on_branch, world] = 2
                at_trip = np.array([np.interp(trip_rows[world], np.arange(len(reference["times"])),
                                             reference["pose"][:, j]) for j in range(4)])
                jump = float(np.linalg.norm(world_point(at_trip, self.config)-
                                            world_point(reference["pose"][exits[world]], self.config)))
            rows.append({"early_curl": branch is not None,
                "early_curl_shape": branch["shape"] if branch is not None else None,
                "early_curl_trip_time_s": float(trips[world]*dt) if branch is not None else None,
                "early_curl_filtered_stick_torque_nm": float(torques[world]) if branch is not None else None,
                # The trip observes sample trip_step-1. Sample trip_step is
                # the first branch command and can saturate during the jump.
                "early_curl_peak_stick_before_trip_nm": float(np.abs(joint_field(
                    record["history"][:trips[world], world], "delivered_torque")[:, 2]).max()) if branch is not None else None,
                "early_curl_exit_step": int(exits[world]) if branch is not None else None,
                "early_curl_exit_pose": reference["pose"][exits[world]].tolist() if branch is not None else None,
                "early_curl_trip_clock_s": float(trip_rows[world]*dt) if branch is not None else None,
                "early_curl_jump_m": jump,
                "early_curl_cut_fraction": branch["cut_fraction"] if branch is not None else fraction,
                "early_curl_no_buildable_exit_time_s": float(unavailable[world]*dt) if unavailable[world] >= 0 else None,
                "early_curl_branch_count": len(plan["branches"]), "early_curl_rejected_branches": plan["rejected"],
                "early_curl_duration_s": plan["curl_duration_s"],
                "early_curl_build_seconds": plan["build_seconds"]})
        record.update(cycle_references=used, early_curl=rows, reference_phase=phase,
                      filtered_stick_torque_nm=self.filtered_stick_history.numpy()[:len(record["times"])].copy())


def cycle_metrics(record, reference, config, world=0):
    """Tracking, deadline arrival, actuator limits and estimated pump input of one cycle."""
    sim, limits, hyd = config["simulation"], config["motion"], config["hydraulics"]
    if "cycle_references" in record:
        reference = record["cycle_references"][world]
    dt = sim["control_dt_s"]
    history = record["history"][:, world].astype(float)
    elastic = record.get("execution") == "flow_elastic_time"
    final_q = record["final_q"][world]
    if elastic and record["finish_steps"][world] > 0:
        # Coupling steps cannot stop halfway. Charge the final partial hold too,
        # so energy covers the same physical interval as the state/particle log.
        stride = round(sim["coupling_dt_s"]/dt)
        finish = int(record["finish_steps"][world])
        end = min(((finish+stride-1)//stride)*stride, len(history))
        if end < len(history):
            final_q = joint_field(history[end], "q")
        history = history[:end]
    q = np.vstack([joint_field(history, "q"), final_q])
    actual = forward(q, config)
    target = record["reference_pose"][:len(q), world] if elastic else reference["pose"]
    error = np.linalg.norm(world_point(actual, config)-world_point(target, config), axis=1)
    pitch = np.abs(actual[:, 2]-target[:, 2])
    arrival, durations = [], []
    previous_end, actual_start = 0, 0
    for p, (name, nominal_step) in enumerate(zip(reference["phase_names"], reference["deadline_steps"])):
        step = int(record["phase_arrival_steps"][world, p]) if elastic else nominal_step
        reached = step >= 0
        sample = step if reached else len(history)
        # An expired phase is measured against its endpoint, not its stalled clock.
        position_error = float(np.linalg.norm(world_point(actual[sample], config)-
                                              world_point(reference["pose"][nominal_step], config))) if elastic else float(error[sample])
        pitch_error = float(abs(actual[sample, 2]-reference["pose"][nominal_step, 2])) if elastic else float(pitch[sample])
        arrival.append({"phase": name, "time_s": float(sample*dt), "position_error_m": position_error,
                        "pitch_error_rad": pitch_error,
                        "arrived": bool(reached and position_error <= limits["arrival_tolerance_m"]
                                        and pitch_error <= limits["arrival_pitch_tolerance_rad"])})
        if elastic:
            end = int(reference["phase_end_steps"][p] if "phase_end_steps" in reference else
                      np.flatnonzero(reference["phase"] == p)[-1])
            started = bool(np.all(record["phase_arrival_steps"][world, :p] >= 0) and actual_start <= len(history))
            durations.append({"phase": name, "nominal_duration_s": float((nominal_step-previous_end)*dt),
                "actual_duration_s": float((sample-actual_start)*dt) if started else None,
                "dwell_s": float((end-nominal_step)*dt), "deadline_reached": reached,
                "stretch_limit_missed": bool(record["phase_expired"][world, p]),
                "maximum_cycle_reached": bool(started and not reached and not record["phase_expired"][world, p])})
            arrival[-1].update(deadline_reached=reached, nominal_time_s=float(nominal_step*dt))
            actual_start = sample+end-nominal_step
            previous_end = end
    pump, flow = history[:, SCALARS["pump_power"]], history[:, SCALARS["total_flow"]]
    inlet = joint_field(history, "inlet_flow")
    share = np.divide(inlet, flow[:, None], out=np.zeros_like(inlet), where=flow[:, None] > 0)
    reasons = []
    if not all(row["arrived"] for row in arrival) or (elastic and record["finish_steps"][world] == 0):
        reasons.append("deadline_missed")
    if error.max() > limits["tracking_error_limit_m"]:
        reasons.append("tracking")
    if not elastic and history[:, SCALARS["flow_exceeded"]].any():
        reasons.append("pump_flow")
    if not np.isfinite(history).all():
        reasons.append("nonfinite_state")
    return {**(record["early_curl"][world] if "early_curl" in record else {}),
            **({"execution": record["execution"], "phase_durations": durations,
                "reference_completed": bool(record["reference_progress"][len(history), world] >= len(reference["times"])-1)}
               if elastic else {}),
            "duration_s": float(len(history)*dt), "maximum_tracking_error_m": float(error.max()),
            "tracking_rmse_m": float(np.sqrt(np.mean(error**2))), "maximum_pitch_error_rad": float(pitch.max()),
            "final_position_error_m": float(error[-1]), "arrival": arrival,
            "estimated_pump_energy_j": float(pump.sum()*dt),
            "estimated_pump_energy_by_actuator_j": ((share*pump[:, None]).sum(axis=0)*dt).tolist(),
            "positive_joint_work_j": (np.maximum(joint_field(history, "delivered_torque")*joint_field(history, "qd"), 0).sum(axis=0)*dt).tolist(),
            "peak_total_flow_m3_s": float(flow.max()), "flow_limit_m3_s": hyd["total_flow_limit_m3_s"],
            "flow_exceeded_fraction": float(history[:, SCALARS["flow_exceeded"]].mean()),
            "peak_supply_pressure_pa": float(history[:, SCALARS["supply_pressure"]].max()),
            "peak_joint_speed_rad_s": np.abs(joint_field(history, "qd")).max(axis=0).tolist(),
            "peak_delivered_torque_nm": np.abs(joint_field(history, "delivered_torque")).max(axis=0).tolist(),
            "hydraulic_saturation_fraction": (joint_field(history, "hydraulic_saturation") > 0).mean(axis=0).tolist(),
            "torque_saturation_fraction": (joint_field(history, "torque_saturation") > 0).mean(axis=0).tolist(),
            "energy_kind": "quasi-static estimate, not measured consumption",
            "feasible": not reasons, "failure_reasons": reasons}
