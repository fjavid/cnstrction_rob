"""Newton models for the hole study: the four-joint machine and its static surroundings."""

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM, SolverMuJoCo

from newton_demo.earth_articulated.scene import bucket_boxes
from .machine import JOINTS, bevel_lip_vertices, mass_properties

BODIES = 4


def union_mesh(boxes):
    """Watertight surface of a union of axis-aligned boxes, as (vertices, triangles).

    The installed MPM solver concatenates the box meshes of a body into one
    collider mesh. Faces where two boxes touch then lie inside the solid, the
    signed distance has no defined sign along them, and particles travel through
    the solid on those seams. Here the boxes are cut on the grid of all their
    face coordinates and a quad is emitted only between a solid block and an
    empty one, so the same solid has no interior face.
    """
    boxes = [(np.asarray(center, dtype=float), np.asarray(half, dtype=float)) for center, half in boxes]
    cuts = [np.unique(np.round(np.concatenate([[center[axis]-half[axis], center[axis]+half[axis]]
                                               for center, half in boxes]), 9)) for axis in range(3)]
    centers = np.stack(np.meshgrid(*[.5*(cut[1:]+cut[:-1]) for cut in cuts], indexing="ij"), axis=-1)
    solid = np.zeros(centers.shape[:3], dtype=bool)
    for center, half in boxes:
        solid |= np.all(np.abs(centers-center) < half, axis=-1)
    padded = np.pad(solid, 1)
    index, vertices, triangles = {}, [], []

    def vertex(corner):
        if corner not in index:
            index[corner] = len(vertices)
            vertices.append([cuts[axis][corner[axis]] for axis in range(3)])
        return index[corner]

    for block in np.argwhere(solid):
        for axis in range(3):
            second, third = (axis+1) % 3, (axis+2) % 3
            for side in (0, 1):
                neighbour = block+1
                neighbour[axis] += 2*side-1
                if padded[tuple(neighbour)]:
                    continue
                corners = []
                # Counter-clockwise seen from outside on the high side; reversed on the low side.
                for du, dv in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                    corner = block.copy()
                    corner[axis] += side
                    corner[second] += du
                    corner[third] += dv
                    corners.append(vertex(tuple(int(c) for c in corner)))
                if side == 0:
                    corners.reverse()
                triangles += [[corners[0], corners[1], corners[2]], [corners[0], corners[2], corners[3]]]
    return np.array(vertices), np.array(triangles)


def bevel_bucket_mesh(vertices, config):
    """Apply the lip bevel after the box union, accounting for the bucket body origin."""
    if config["excavator"].get("lip_bevel") is None:
        return vertices
    length, _, height = config["excavator"]["bucket_size_m"]
    offset = np.array([length, 0., height])
    bevelled = bevel_lip_vertices(vertices+offset, config)-offset
    # Preserve every other vertex exactly, including its original rounding.
    moved = np.isclose(vertices[:, 0]+length, -config["excavator"]["wall_thickness_m"]/2, rtol=0, atol=1e-9)
    result = vertices.copy()
    result[moved] = bevelled[moved]
    return result


def collider_model(body_boxes, static_boxes, friction, worlds, device, bucket_config=None):
    """Collider surfaces for the MPM solver: one watertight mesh per body and one for the statics.

    `body_boxes` lists, per body of one world, the (center, half_size) boxes in the body frame;
    `static_boxes` are in the world frame. The bodies carry no dynamics. The MPM collider setup
    reads this model for shapes and world ids, and takes poses, centres of mass and contact
    inertia from the rigid model.
    """
    shape = newton.ModelBuilder.ShapeConfig(density=0, mu=friction)
    template = newton.ModelBuilder(gravity=(0, 0, -9.81))
    for body, boxes in enumerate(body_boxes):
        vertices, triangles = union_mesh(boxes)
        if bucket_config is not None and body == BODIES-1:
            vertices = bevel_bucket_mesh(vertices, bucket_config)
        template.add_shape_mesh(template.add_body(is_kinematic=True), mesh=newton.Mesh(vertices, triangles.ravel()), cfg=shape)
    vertices, triangles = union_mesh(static_boxes)
    template.add_shape_mesh(-1, mesh=newton.Mesh(vertices, triangles.ravel()), cfg=shape)
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    for _ in range(worlds):
        builder.add_world(template)
    return builder.finalize(device=device)


def machine_boxes(config):
    """Per body of the four-joint machine, its boxes in the body frame, as `make_machine` adds them."""
    arm = config["excavator"]
    upper = arm["upper_structure"]
    boxes = [[(upper["center_m"], np.asarray(upper["size_m"])/2)]]
    for length, (width, depth) in zip(arm["link_lengths_m"], arm["link_cross_sections_m"]):
        boxes.append([([length/2, 0, 0], [length/2, width/2, depth/2])])
    length, _, depth = arm["bucket_size_m"]
    boxes.append([(np.asarray(center)-[length, 0, depth], half) for center, half in bucket_boxes(config)])
    return boxes


def make_machine(config, initial_q, device, statics=()):
    """One articulation per world: upper structure, boom, stick, bucket.

    Joint drives are disabled; the controller applies joint efforts. `statics`
    is a list of (center, half_size) boxes fixed to the world, such as pit walls.
    """
    arm = config["excavator"]
    template = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverMuJoCo.register_custom_attributes(template)
    masses, com, inertia = mass_properties(config)
    limits = np.deg2rad(arm["joint_limits_deg"])
    shape = newton.ModelBuilder.ShapeConfig(density=0, mu=config.get("soil", {}).get("collider_friction", .4))
    axis_x, axis_y = arm["swing_axis_xy_m"]
    offset, height = arm["boom_pivot_m"]
    origins = [[axis_x, axis_y, 0.], [offset, 0., height], [arm["link_lengths_m"][0], 0., 0.],
               [arm["link_lengths_m"][1], 0., 0.]]
    bodies, joints = [], []
    for i, name in enumerate(JOINTS):
        body = template.add_link(mass=float(masses[i]), com=com[i], inertia=inertia[i], lock_inertia=True, label=name)
        joints.append(template.add_joint_revolute(-1 if i == 0 else bodies[-1], body,
            parent_xform=wp.transform(origins[i], wp.quat_identity()), axis=(0, 0, 1) if i == 0 else (0, 1, 0),
            target_ke=0., target_kd=0., damping=0., stiffness=0., friction=0., armature=0.,
            limit_lower=float(limits[i][0]), limit_upper=float(limits[i][1]), effort_limit=arm["torque_limits_nm"][i],
            actuator_mode=newton.JointTargetMode.NONE, label=name))
        bodies.append(body)
    upper = arm["upper_structure"]
    template.add_shape_box(bodies[0], xform=wp.transform(upper["center_m"], wp.quat_identity()),
        hx=upper["size_m"][0]/2, hy=upper["size_m"][1]/2, hz=upper["size_m"][2]/2, cfg=shape, color=(.95, .66, .08))
    for i in range(2):
        length, (width, depth) = arm["link_lengths_m"][i], arm["link_cross_sections_m"][i]
        template.add_shape_box(bodies[i+1], xform=wp.transform([length/2, 0, 0], wp.quat_identity()),
            hx=length/2, hy=width/2, hz=depth/2, cfg=shape, color=(.95, .66, .08))
    length, _, depth = arm["bucket_size_m"]
    for center, half in bucket_boxes(config):
        template.add_shape_box(bodies[3], xform=wp.transform(np.array(center)-[length, 0, depth], wp.quat_identity()),
            hx=half[0], hy=half[1], hz=half[2], cfg=shape, color=(.3, .34, .4))
    template.add_articulation(joints)
    template.joint_q[:] = np.asarray(initial_q, dtype=float).tolist()
    # Fixed chassis under the upper structure, outside the soil.
    size = arm["chassis_size_m"]
    template.add_shape_box(-1, xform=wp.transform([axis_x-.1, axis_y, size[2]/2], wp.quat_identity()),
                           hx=size[0]/2, hy=size[1]/2, hz=size[2]/2, cfg=shape, color=(.22, .25, .28))
    template.add_ground_plane(height=config["site"]["floor_z_m"], cfg=shape)
    for center, half in statics:
        template.add_shape_box(-1, xform=wp.transform(center, wp.quat_identity()), hx=half[0], hy=half[1], hz=half[2],
                               cfg=shape, color=(.4, .43, .45))
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverMuJoCo.register_custom_attributes(builder)
    for _ in range(config["simulation"]["world_count"]):
        builder.add_world(template)
    return builder.finalize(device=device)


def site_walls(config):
    """The soil container as static (center, half_size) boxes: four walls and a floor slab.

    The soil fills the container wall to wall, so the bed does not slump while
    it settles. The slab top is the site floor.
    """
    site = config["site"]
    (x0, x1), (y0, y1) = site["bounds_xy_m"]
    thick, height, floor = site["wall_thickness_m"], site["wall_height_m"], site["floor_z_m"]
    cx, cy, hx, hy, z = (x0+x1)/2, (y0+y1)/2, (x1-x0)/2, (y1-y0)/2, floor+height/2
    return [([x0-thick/2, cy, z], [thick/2, hy+thick, height/2]), ([x1+thick/2, cy, z], [thick/2, hy+thick, height/2]),
            ([cx, y0-thick/2, z], [hx, thick/2, height/2]), ([cx, y1+thick/2, z], [hx, thick/2, height/2]),
            ([cx, cy, floor-thick/2], [hx+thick, hy+thick, thick/2])]


def soil_points(config):
    """Jittered lattice filling the site box. Returns points, particle mass and per-axis spacing.

    The particle spacing is its own numerical parameter, not a count per grid
    cell, so the same cloud can be solved on different grids.
    """
    sim, site = config["simulation"], config["site"]
    (x0, x1), (y0, y1) = site["bounds_xy_m"]
    low = np.array([x0, y0, site["floor_z_m"]])
    size = np.array([x1-x0, y1-y0, site["bed_height_m"]])
    resolution = np.round(size/sim["particle_spacing_m"]).astype(int)
    spacing = size/resolution
    axes = [low[axis]+(np.arange(resolution[axis])+.5)*spacing[axis] for axis in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points += np.random.default_rng(sim["seed"]).uniform(-.1, .1, points.shape)*spacing
    return points, float(np.prod(spacing)*site["bulk_density_kg_m3"]), spacing


def make_soil(config, rigid_model, rigid_solver, initial_state, statics, device):
    """Implicit MPM soil colliding with the machine and the static boxes, one bed per world.

    Mirrors the preserved 3R soil setup: sparse grid per world, fixed iteration
    count, and reference-pose effective mass and inertia blocks as the contact
    mobility of the moving bodies. Those blocks are an approximation, not the
    configuration-dependent articulated mobility. The collider surfaces are
    watertight unions of the same boxes the rigid model shows; the rigid model's
    ground plane is not a soil collider, the site floor slab is.
    """
    sim, soil = config["simulation"], config["soil"]
    points, mass, spacing = soil_points(config)
    template = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverImplicitMPM.register_custom_attributes(template)
    template.add_particles(points.tolist(), np.zeros_like(points).tolist(), [mass]*len(points),
                           radius=[.5*float(np.prod(spacing))**(1/3)]*len(points))
    # Shape-free bodies mirror the rigid model's body and world ids; MuJoCo owns their motion.
    for _ in range(BODIES):
        template.add_body(is_kinematic=True)
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverImplicitMPM.register_custom_attributes(builder)
    for _ in range(sim["world_count"]):
        builder.add_world(template)
    model = builder.finalize(device=device)
    for key in ["young_modulus", "poisson_ratio", "friction", "yield_pressure", "yield_stress", "tensile_yield_ratio",
                "hardening", "dilatancy"]:
        getattr(model.mpm, key).fill_(soil[key])
    solver = SolverImplicitMPM(model, SolverImplicitMPM.Config(
        voxel_size=sim["grid_spacing_m"], separate_worlds=True, grid_type="sparse",
        max_active_cell_count=sim["cells_per_world"]*sim["world_count"], max_iterations=sim["mpm_iterations"],
        tolerance=0., strain_basis="P0", collider_basis="pic27", warmstart_mode="particles",
        # 0 is the preserved setting: soil that has dilated keeps its strength and never recompacts.
        critical_fraction=soil.get("critical_fraction", 0.)),
        verbose=False, enable_timers=False)
    count = rigid_model.body_count
    effective_mass = wp.zeros(count, dtype=float, device=device)
    effective_inertia = wp.zeros(count, dtype=wp.mat33, device=device)
    # Coupling endpoints are offsets from the COM, so zero offsets give the COM blocks.
    rigid_solver.coupling_eval_effective_mass_block(wp.zeros(count, dtype=int, device=device),
        wp.array(np.arange(count), dtype=int, device=device), wp.zeros(count, dtype=wp.vec3, device=device),
        effective_mass, effective_inertia)
    # The blocks are a reference-pose approximation. The scale is a sensitivity knob for pilots; 1 uses them as they are.
    scale = sim.get("effective_mass_scale", 1.)
    effective_mass = wp.array(scale*effective_mass.numpy(), dtype=float, device=device)
    inverse_inertia = wp.array(np.linalg.inv(scale*effective_inertia.numpy()), dtype=wp.mat33, device=device)
    arm = config["excavator"]
    axis_x, axis_y = arm["swing_axis_xy_m"]
    chassis = ([axis_x-.1, axis_y, arm["chassis_size_m"][2]/2], np.asarray(arm["chassis_size_m"])/2)
    colliders = collider_model(machine_boxes(config), [chassis, *statics], soil["collider_friction"],
                               sim["world_count"], device, bucket_config=config)
    solver.setup_collider(model=colliders, body_q=initial_state.body_q, body_com=rigid_model.body_com,
                          body_mass=effective_mass, body_inv_inertia=inverse_inertia)
    state = model.state()
    state.body_q, state.body_qd = initial_state.body_q, initial_state.body_qd
    return model, solver, state, len(points), effective_mass, inverse_inertia
