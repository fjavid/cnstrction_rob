# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Impulse-to-COM wrench mapping follows Newton's MPM two-way example.
"""GPU control, hydraulic delivery and physics-cadence logging."""

import warp as wp
from .hydraulics import cylinder_state

# History columns: each joint quantity occupies three consecutive columns.
FIELDS = {"q": 0, "qd": 3, "q_ref": 6, "qd_ref": 9, "requested_torque": 12,
          "delivered_torque": 15, "length": 18, "cylinder_speed": 21,
          "cylinder_force": 24, "cap_pressure": 27, "rod_pressure": 30,
          "inlet_flow": 33, "return_flow": 36, "transmission": 39,
          "hydraulic_saturation": 42, "torque_saturation": 45}
SCALARS = {"supply_pressure": 48, "total_flow": 49, "hydraulic_power": 50,
           "pump_power": 51, "positive_joint_power": 52, "signed_cylinder_power": 53,
           "soil_positive_power": 54}
HISTORY_WIDTH = 55


@wp.kernel
def prepare_proxy_velocity(dt: float, pose: wp.array[wp.transform],
    actual_velocity: wp.array[wp.spatial_vector], previous_wrench: wp.array[wp.spatial_vector],
    effective_mass: wp.array[float], inverse_inertia: wp.array[wp.mat33],
    proxy_velocity: wp.array[wp.spatial_vector]):
    """Remove the previous reaction from the contact proxy, never the actual body.

    This is Newton's lagged proxy rewind, using the same COM mobility blocks
    supplied to MPM. It prevents held particles following fictitious proxy drift.
    """
    body = wp.tid()
    velocity = actual_velocity[body]
    if effective_mass[body] > 0.0:
        wrench = previous_wrench[body]
        rotation = wp.transform_get_rotation(pose[body])
        dv = dt*wp.spatial_top(wrench)/effective_mass[body]
        dw = dt*wp.quat_rotate(rotation, inverse_inertia[body]*
            wp.quat_rotate_inv(rotation, wp.spatial_bottom(wrench)))
        velocity = velocity-wp.spatial_vector(dv, dw)
    proxy_velocity[body] = velocity


@wp.kernel
def reset_proxy_velocity(mask: wp.array[wp.bool], velocity: wp.array[wp.spatial_vector]):
    body = wp.tid()
    if mask[body//3]:
        velocity[body] = wp.spatial_vector()


@wp.kernel
def increment(index: wp.array[int]):
    index[0] += 1


@wp.kernel
def control_and_record(index: wp.array[int], clocks: wp.array[int], q: wp.array[float], qd: wp.array[float],
    qref: wp.array3d[float], vref: wp.array3d[float],
    kp: wp.array[float], kd: wp.array[float], torque_limit: wp.array[float],
    mass: wp.array[float], com: wp.array[wp.vec3], lengths: wp.vec2,
    parent_pin: wp.array[wp.vec3], child_pin: wp.array[wp.vec3], cap: wp.array[float], ann: wp.array[float],
    maximum: float, back: float, makeup: float, margin: float, efficiency: float, idle_power: float,
    independent_pump: int, pressure_limit: int, compensate_gravity: int,
    soil_wrench: wp.array[wp.spatial_vector], body_velocity: wp.array[wp.spatial_vector],
    effort: wp.array[float], history: wp.array3d[float]):
    world = wp.tid()
    step = index[0]
    target_step = wp.min(clocks[world], qref.shape[0]-1)
    angles = wp.vec3(q[3*world], q[3*world+1], q[3*world+2])
    angle1 = angles[0]+angles[1]
    angle2 = angle1+angles[2]
    r0 = wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), angles[0])
    r1 = wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), angle1)
    r2 = wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), angle2)
    elbow_x = lengths[0]*wp.cos(angles[0])
    wrist_x = elbow_x+lengths[1]*wp.cos(angle1)
    c0 = wp.quat_rotate(r0, com[0])[0]
    c1 = elbow_x+wp.quat_rotate(r1, com[1])[0]
    c2 = wrist_x+wp.quat_rotate(r2, com[2])[0]
    # Gravity torque about +Y is +m*g*x; compensation is its negative.
    gravity = wp.vec3(-9.81*(mass[0]*c0+mass[1]*c1+mass[2]*c2),
                     -9.81*(mass[1]*(c1-elbow_x)+mass[2]*(c2-elbow_x)),
                     -9.81*mass[2]*(c2-wrist_x))
    supply = makeup+margin
    total_flow = float(0.0)
    independent_power = float(0.0)
    positive_work = float(0.0)
    signed_work = float(0.0)
    soil_power = float(0.0)
    for j in range(3):
        requested = kp[j]*(qref[target_step, world, j]-angles[j])+kd[j]*(vref[target_step, world, j]-qd[3*world+j])
        if compensate_gravity != 0:
            requested += gravity[j]
        limited = wp.clamp(requested, -torque_limit[j], torque_limit[j])
        rotation = wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), angles[j])
        pin = wp.quat_rotate(rotation, child_pin[j])
        delta = pin-parent_pin[j]
        length = wp.length(delta)
        transmission = wp.dot(delta, wp.cross(wp.vec3(0., 1., 0.), pin))/length
        # Near-toggle states become invalid diagnostics; preserve a finite failed
        # trajectory instead of silently creating infinite actuator effort.
        denominator = wp.where(wp.abs(transmission) > 1.0e-8, transmission, 1.0e-8)
        speed = transmission*qd[3*world+j]
        hydraulic = cylinder_state(limited/denominator, speed, cap[j], ann[j],
                                    maximum, back, makeup, margin, pressure_limit)
        delivered = hydraulic.force*transmission
        effort[3*world+j] = delivered
        for field in range(14):
            value = float(0.0)
            if field == 0: value = angles[j]
            elif field == 1: value = qd[3*world+j]
            elif field == 2: value = qref[target_step, world, j]
            elif field == 3: value = vref[target_step, world, j]
            elif field == 4: value = requested
            elif field == 5: value = delivered
            elif field == 6: value = length
            elif field == 7: value = speed
            elif field == 8: value = hydraulic.force
            elif field == 9: value = hydraulic.cap_pressure
            elif field == 10: value = hydraulic.rod_pressure
            elif field == 11: value = hydraulic.inlet_flow
            elif field == 12: value = hydraulic.return_flow
            elif field == 13: value = transmission
            history[step, world, field*3+j] = value
        history[step, world, 42+j] = wp.where(wp.abs(delivered-limited) > .01, 1., 0.)
        history[step, world, 45+j] = wp.where(wp.abs(requested-limited) > .01, 1., 0.)
        if hydraulic.inlet_flow > 0.0:
            supply = wp.max(supply, hydraulic.inlet_pressure+margin)
        total_flow += hydraulic.inlet_flow
        independent_power += (hydraulic.inlet_pressure+margin)*hydraulic.inlet_flow
        positive_work += wp.max(0., delivered*qd[3*world+j])
        signed_work += hydraulic.force*speed
        soil_power += wp.max(0., -wp.dot(soil_wrench[3*world+j], body_velocity[3*world+j]))
    power = supply*total_flow
    if independent_pump != 0:
        power = independent_power
    history[step, world, 48] = supply
    history[step, world, 49] = total_flow
    history[step, world, 50] = power
    history[step, world, 51] = power/efficiency+idle_power
    history[step, world, 52] = positive_work
    history[step, world, 53] = signed_work
    history[step, world, 54] = soil_power
    clocks[world] += 1


@wp.kernel
def collect_wrench(dt: float, impulses: wp.array[wp.vec3], positions: wp.array[wp.vec3],
                   ids: wp.array[int], bodies: wp.array[int], q: wp.array[wp.transform],
                   com: wp.array[wp.vec3], output: wp.array2d[wp.float64]):
    i = wp.tid()
    collider = ids[i]
    if collider >= 0 and collider < bodies.shape[0]:
        body = bodies[collider]
        if body >= 0:
            force = impulses[i]/dt
            arm = positions[i]-wp.transform_point(q[body], com[body])
            wrench = wp.spatial_vector(force, wp.cross(arm, force))
            # Accumulate in double, then round once per body. Single-precision
            # atomics seeded visible divergence of spilling particles on reset.
            for j in range(6):
                wp.atomic_add(output, body, j, wp.float64(wrench[j]))


@wp.kernel
def cast_wrench(accumulated: wp.array2d[wp.float64], output: wp.array[wp.spatial_vector]):
    i = wp.tid()
    value = wp.spatial_vector()
    for j in range(6):
        value[j] = wp.float32(accumulated[i, j])
    output[i] = value


@wp.kernel
def record_bodies(index: wp.array[int], q: wp.array[wp.transform], qd: wp.array[wp.spatial_vector],
                  wrench: wp.array[wp.spatial_vector], poses: wp.array2d[wp.transform],
                  velocities: wp.array2d[wp.spatial_vector], forces: wp.array2d[wp.spatial_vector]):
    i = wp.tid()
    poses[index[0], i] = q[i]
    velocities[index[0], i] = qd[i]
    forces[index[0], i] = wrench[i]


@wp.kernel
def record_particles(index: wp.array[int], stride: int, q: wp.array[wp.vec3],
                      output: wp.array2d[wp.vec3]):
    i = wp.tid()
    if index[0] % stride == 0:
        output[index[0]//stride, i] = q[i]


@wp.kernel
def reset_particles(mask: wp.array[wp.bool], world: wp.array[int], initial: wp.array[wp.vec3],
                     q: wp.array[wp.vec3], v: wp.array[wp.vec3], force: wp.array[wp.vec3]):
    i = wp.tid()
    if mask[world[i]]:
        q[i] = initial[i]
        v[i] = wp.vec3(0.)
        force[i] = wp.vec3(0.)


@wp.kernel
def reset_world_buffers(mask: wp.array[wp.bool], clock: wp.array[int],
                       effort: wp.array[float], wrench: wp.array[wp.spatial_vector]):
    world = wp.tid()
    if mask[world]:
        clock[world] = 0
        for j in range(3):
            effort[3*world+j] = 0.
            wrench[3*world+j] = wp.spatial_vector(wp.vec3(0.), wp.vec3(0.))


@wp.kernel
def record_cavity(index: wp.array[int], q: wp.array[wp.vec3], mass: wp.array[float],
                  per_world: int, body_q: wp.array[wp.transform], size: wp.vec3,
                  history: wp.array2d[float]):
    i = wp.tid()
    world = i//per_world
    local = wp.transform_point(wp.transform_inverse(body_q[3*world+2]), q[i])
    if (local[0] >= -size[0] and local[0] <= 0. and wp.abs(local[1]) <= .5*size[1]
            and local[2] >= -size[2] and local[2] <= 0.):
        wp.atomic_add(history, index[0], world, mass[i])
