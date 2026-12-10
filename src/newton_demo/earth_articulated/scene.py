# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Newton 1.8.0 material/world setup patterns; original procedural arm geometry.
"""Positive-inertia 3R arm and independent granular soil models."""

import numpy as np
import newton
import warp as wp
from newton.solvers import SolverImplicitMPM, SolverMuJoCo


def bucket_boxes(config):
    """Disjoint wall boxes in lip coordinates; mouth is -X, top is +Z."""
    length, width, height = config["excavator"]["bucket_size_m"]
    t = config["excavator"]["wall_thickness_m"]
    return [([length/2, 0, -t/2], [(length+t)/2, (width+2*t)/2, t/2]),
            ([length+t/2, 0, height/2], [t/2, (width+2*t)/2, height/2]),
            ([length/2, -(width+t)/2, height/2], [length/2, t/2, height/2]),
            ([length/2, (width+t)/2, height/2], [length/2, t/2, height/2])]


def mass_properties(config):
    arm = config["excavator"]
    masses = np.array(arm["link_masses_kg"])
    com, inertia = [], []
    for length, section, mass in zip(arm["link_lengths_m"], arm["link_cross_sections_m"], masses[:2]):
        dims = np.array([length, *section])
        com.append([length/2, 0, 0])
        inertia.append(np.diag(mass/12*(np.sum(dims*dims)-dims*dims)))
    pieces = bucket_boxes(config)
    centers, halves = np.array([p[0] for p in pieces]), np.array([p[1] for p in pieces])
    volume = np.prod(2*halves, axis=1)
    piece_mass = masses[2]*volume/volume.sum()
    center = np.sum(piece_mass[:, None]*centers, axis=0)/masses[2]
    tensor = np.zeros((3, 3))
    for m, c, half in zip(piece_mass, centers, halves):
        dims, offset = 2*half, c-center
        tensor += np.diag(m/12*(np.sum(dims*dims)-dims*dims))
        tensor += m*(np.dot(offset, offset)*np.eye(3)-np.outer(offset, offset))
    length, _, height = arm["bucket_size_m"]
    com.append(center-np.array([length, 0, height]))
    inertia.append(tensor)
    assert np.all(np.linalg.eigvalsh(inertia) > 0)
    return masses, np.asarray(com), np.asarray(inertia)


def make_rigid(config, initial_q, device):
    arm, soil = config["excavator"], config["soil"]
    template = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverMuJoCo.register_custom_attributes(template)
    masses, com, inertia = mass_properties(config)
    bodies, joints = [], []
    shape = newton.ModelBuilder.ShapeConfig(density=0, mu=soil["collider_friction"])
    for i in range(3):
        body = template.add_link(mass=float(masses[i]), com=com[i], inertia=inertia[i],
                                 lock_inertia=True, label=["boom", "stick", "bucket"][i])
        bodies.append(body)
        origin = arm["base_pose_xyz_m"] if i == 0 else [arm["link_lengths_m"][i-1], 0, 0]
        joint = template.add_joint_revolute(-1 if i == 0 else bodies[i-1], body,
            parent_xform=wp.transform(origin, wp.quat_identity()), axis=(0, 1, 0),
            target_ke=0., target_kd=0., damping=0., stiffness=0., friction=0., armature=0.,
            limit_lower=arm["joint_limits_rad"][i][0], limit_upper=arm["joint_limits_rad"][i][1],
            effort_limit=arm["torque_limits_nm"][i],
            actuator_mode=newton.JointTargetMode.NONE, label=["boom", "stick", "bucket"][i])
        joints.append(joint)
        if i < 2:
            length, (width, height) = arm["link_lengths_m"][i], arm["link_cross_sections_m"][i]
            template.add_shape_box(body, xform=wp.transform([length/2, 0, 0], wp.quat_identity()),
                hx=length/2, hy=width/2, hz=height/2, cfg=shape, color=(.95, .66, .08))
        else:
            length, _, height = arm["bucket_size_m"]
            pin = np.array([length, 0, height])
            for center, half in bucket_boxes(config):
                template.add_shape_box(body, xform=wp.transform(np.array(center)-pin, wp.quat_identity()),
                    hx=half[0], hy=half[1], hz=half[2], cfg=shape, color=(.3, .34, .4))
    template.add_articulation(joints)
    template.joint_q[:] = np.asarray(initial_q).tolist()
    # Static chassis is an original visual/collision box outside the bed.
    template.add_shape_box(-1, xform=wp.transform([arm["base_pose_xyz_m"][0]-.20, 0, .20], wp.quat_identity()),
                           hx=.23, hy=.24, hz=.20, cfg=shape, color=(.22, .25, .28))
    template.add_ground_plane(cfg=shape)
    lx, ly, _ = soil["bed_size_m"]
    margin, thick, height = soil["wall_margin_m"], soil["wall_thickness_m"], soil["wall_height_m"]
    bx, by = lx/2+margin, ly/2+margin
    for center, half in [([-(bx+thick/2), 0, height/2], [thick/2, by+thick, height/2]),
                         ([bx+thick/2, 0, height/2], [thick/2, by+thick, height/2]),
                         ([0, -(by+thick/2), height/2], [bx, thick/2, height/2]),
                         ([0, by+thick/2, height/2], [bx, thick/2, height/2])]:
        template.add_shape_box(-1, xform=wp.transform(center, wp.quat_identity()),
                              hx=half[0], hy=half[1], hz=half[2], cfg=shape, color=(.4, .43, .45),
                              opacity=config["visualization"].get("wall_opacity", .18))
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverMuJoCo.register_custom_attributes(builder)
    for _ in range(config["simulation"]["world_count"]):
        builder.add_world(template)
    return builder.finalize(device=device)


def make_soil(config, rigid_model, rigid_solver, initial_state, device):
    sim, soil = config["simulation"], config["soil"]
    template = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverImplicitMPM.register_custom_attributes(template)
    size = np.asarray(soil["bed_size_m"])
    ppc = round(sim["particles_per_cell"]**(1/3))
    resolution = np.ceil(ppc*size/sim["grid_spacing_m"]).astype(int)
    spacing = size/resolution
    axes = [(np.arange(n)+.5)*s for n, s in zip(resolution, spacing)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points -= [size[0]/2, size[1]/2, 0]
    points += np.random.default_rng(sim["seed"]).uniform(-.1, .1, points.shape)*spacing
    mass = float(np.prod(spacing)*soil["density_kg_m3"])
    template.add_particles(points.tolist(), np.zeros_like(points).tolist(), [mass]*len(points),
                           radius=[.5*float(np.prod(spacing))**(1/3)]*len(points))
    # Body IDs/world IDs are mirrored for the public per-world reset API. These
    # inert, shape-free proxies supply bookkeeping only; rigid MuJoCo owns motion.
    for _ in range(3):
        template.add_body(is_kinematic=True)
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverImplicitMPM.register_custom_attributes(builder)
    for _ in range(sim["world_count"]):
        builder.add_world(template)
    model = builder.finalize(device=device)
    for key, value in {"young_modulus": soil["young_modulus_pa"], "poisson_ratio": soil["poisson_ratio"],
        "friction": soil["friction"], "yield_pressure": soil["yield_pressure_pa"],
        "yield_stress": soil["yield_stress_pa"], "tensile_yield_ratio": soil["tensile_yield_ratio"],
        "hardening": soil["hardening"], "dilatancy": soil["dilatancy"]}.items():
        getattr(model.mpm, key).fill_(value)
    solver = SolverImplicitMPM(model, SolverImplicitMPM.Config(
        voxel_size=sim["grid_spacing_m"], separate_worlds=True, grid_type="sparse",
        max_active_cell_count=sim["cells_per_world"]*sim["world_count"],
        max_iterations=sim["mpm_iterations"], tolerance=0., strain_basis="P0", collider_basis="pic27",
        warmstart_mode="particles", critical_fraction=0.), verbose=False, enable_timers=False)
    # Supported proxy-contact inertia, as in the installed coupled MPM example.
    # These reference-pose effective blocks regularize the partitioned contact
    # solve; they are not a full configuration-dependent articulated mobility.
    effective_mass = wp.zeros(rigid_model.body_count, dtype=float, device=device)
    inverse_inertia = wp.zeros(rigid_model.body_count, dtype=wp.mat33, device=device)
    if sim.get("collider_mobility", "articulated_effective") == "articulated_effective":
        effective_inertia = wp.empty_like(inverse_inertia)
        rigid_solver.coupling_eval_effective_mass_block(
            wp.zeros(rigid_model.body_count, dtype=int, device=device),
            wp.array(np.arange(rigid_model.body_count), dtype=int, device=device),
            # Coupling endpoints are offsets FROM the COM, not body origins.
            wp.zeros(rigid_model.body_count, dtype=wp.vec3, device=device),
            effective_mass, effective_inertia)
        inverse_inertia.assign(np.linalg.inv(effective_inertia.numpy()))
    solver.setup_collider(model=rigid_model, body_q=initial_state.body_q,
        body_mass=effective_mass, body_inv_inertia=inverse_inertia)
    state = model.state()
    state.body_q = initial_state.body_q
    state.body_qd = initial_state.body_qd
    return model, solver, state, len(points), effective_mass.numpy().tolist(), effective_mass, inverse_inertia
