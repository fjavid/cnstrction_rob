# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Material/collider setup adapted from Newton v1.8.0 MPM examples.
"""An open plate bucket over a contained, cohesionless granular bed."""

import numpy as np
import newton
import warp as wp
from newton.solvers import SolverImplicitMPM


def bucket_boxes(config):
    """(center, half extents) with faces outside the measured cavity."""
    length, width, height = config["bucket_size"]
    t = config["plate_thickness"]
    return [
        ((-length/2, 0, -t/2), (length/2+t, width/2+t, t/2)),
        ((-length-t/2, 0, height/2), (t/2, width/2+t, height/2)),
        ((-length/2, -width/2-t/2, height/2), (length/2, t/2, height/2)),
        ((-length/2, width/2+t/2, height/2), (length/2, t/2, height/2)),
    ]


def make_scene(config, worlds, device):
    local = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverImplicitMPM.register_custom_attributes(local)
    size = np.asarray(config["bed_size"])
    resolution = np.ceil(2*size/config["voxel_size"]).astype(int)
    spacing = size/resolution
    axes = [(np.arange(n)+0.5)*h for n, h in zip(resolution, spacing)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points -= np.array([size[0]/2, size[1]/2, 0])
    points += np.random.default_rng(config["seed"]).uniform(-0.1, 0.1, points.shape)*spacing
    count = len(points)
    volume = float(np.prod(spacing))
    # Newton treats particles as cubes of side 2r, not spheres.
    local.add_particles(points.tolist(), np.zeros_like(points).tolist(),
                        [volume*config["density"]]*count,
                        radius=[0.5*volume**(1/3)]*count)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=config["collider_friction"], density=0)
    local.add_ground_plane(cfg=shape_cfg)
    for center, half in [((-0.39, 0, 0.15), (0.01, 0.23, 0.15)),
                         ((0.39, 0, 0.15), (0.01, 0.23, 0.15)),
                         ((0, -0.23, 0.15), (0.4, 0.01, 0.15)),
                         ((0, 0.23, 0.15), (0.4, 0.01, 0.15))]:
        local.add_shape_box(-1, xform=wp.transform(center, wp.quat_identity()),
                            hx=half[0], hy=half[1], hz=half[2], cfg=shape_cfg)
    body = local.add_body(xform=wp.transform((-0.1, 0, 0.38), wp.quat_identity()),
                          is_kinematic=True, mass=1, inertia=wp.mat33(np.eye(3)*0.001))
    for center, half in bucket_boxes(config):
        local.add_shape_box(body, xform=wp.transform(center, wp.quat_identity()),
                            hx=half[0], hy=half[1], hz=half[2], cfg=shape_cfg)
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverImplicitMPM.register_custom_attributes(builder)
    for _ in range(worlds):
        builder.add_world(local)
    model = builder.finalize(device=device)
    for key, value in {"friction": config["friction"], "young_modulus": config["young_modulus"],
                       "poisson_ratio": 0.3, "yield_pressure": 1e12, "yield_stress": 0,
                       "tensile_yield_ratio": 0, "hardening": 0, "dilatancy": 0}.items():
        getattr(model.mpm, key).fill_(value)
    options = SolverImplicitMPM.Config(
        voxel_size=config["voxel_size"], separate_worlds=True, grid_type="sparse",
        max_active_cell_count=config["cells_per_world"]*worlds,
        max_iterations=config["max_iterations"], tolerance=config["tolerance"],
        strain_basis="P0", collider_basis=config["collider_basis"],
        warmstart_mode="particles", critical_fraction=0.0,
    )
    solver = SolverImplicitMPM(model, options, verbose=False, enable_timers=False)
    return model, solver, count
