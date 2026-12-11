import numpy as np
import pytest

from newton_demo.earth_articulated.config import load_config
from newton_demo.earth_articulated.kernels import FIELDS, HISTORY_WIDTH
from newton_demo.earth_articulated.kinematics import joint_origins, rotate_y
from newton_demo.earth_articulated.scene import bucket_boxes, mass_properties


def test_passage_monitor_separates_wall_crossing_from_mouth_exit():
    """Four scripted particles around a bucket at the origin, on the CPU."""
    import warp as wp
    from newton_demo.common import initialize
    from newton_demo.earth_hole.contact import SERIES, monitor_passage
    device = initialize("cpu")
    config = load_config()
    length, width, height = config["excavator"]["bucket_size_m"]
    thick = config["excavator"]["wall_thickness_m"]
    middle = [-length/2, 0., -height/2]
    # Each path is sampled in steps shorter than the wall thickness.
    paths = {
        "through_back_wall": np.linspace(middle, [thick+.03, 0., -height/2], 40),
        "out_of_the_mouth_then_behind": np.concatenate([
            np.linspace(middle, [-length-.03, 0., -height/2], 20),
            np.linspace([-length-.03, 0., -height/2], [-length-.03, 0., -height-thick-.05], 20)[1:],
            np.linspace([-length-.03, 0., -height-thick-.05], [thick+.05, 0., -height-thick-.05], 60)[1:]]),
        "up_through_the_bottom": np.linspace([-length/2, 0., -height-thick-.03], middle, 40),
        "resting_mid_side_wall": np.repeat([[-length/2, width/2+thick/2, -height/2]], 40, axis=0)}
    steps = max(len(path) for path in paths.values())
    tracks = np.stack([np.concatenate([path, np.repeat(path[-1:], steps-len(path), axis=0)]) for path in paths.values()])
    masses = np.array([1., 2., 4., 8.])
    boxes = bucket_boxes(config)
    centers = wp.array([np.asarray(c)-[length, 0, height] for c, _ in boxes], dtype=wp.vec3, device=device)
    halves = wp.array([h for _, h in boxes], dtype=wp.vec3, device=device)
    body_q = wp.array([[0., 0., 0., 0., 0., 0., 1.]]*3, dtype=wp.transform, device=device)
    last = wp.zeros(4, dtype=int, device=device)
    event = wp.zeros((4, 4), dtype=int, device=device)
    leave = wp.zeros(4, dtype=wp.vec3, device=device)
    series = wp.zeros((steps, 1, len(SERIES)), dtype=float, device=device)
    depth = wp.zeros((steps, 1), dtype=float, device=device)
    for step in range(steps):
        wp.launch(monitor_passage, dim=4, inputs=[wp.array([step], dtype=int, device=device),
            wp.array(tracks[:, step], dtype=wp.vec3, device=device), wp.array(masses, dtype=float, device=device),
            body_q, 3, 2, 4, wp.vec3(length, width, height), thick, centers, halves, .25*thick,
            last, event, leave, series, depth], device=device)
    totals = dict(zip(SERIES, series.numpy()[:, 0].sum(axis=0)))
    assert totals["closed_wall_outflow"] == pytest.approx(1.)   # only the back-wall particle
    assert totals["closed_wall_inflow"] == pytest.approx(4.)    # only the bottom-plate particle
    assert totals["open_outflow"] == pytest.approx(2.)          # the mouth exit is not a wall crossing
    events = event.numpy()
    assert events[0, 1] == 1 and events[2, 3] == 2              # back face out, bottom face in
    assert not events[1].any() and not events[3].any()
    # The back-wall particle left the cavity at the back plane, at mid height.
    np.testing.assert_allclose(leave.numpy()[0], [0., 0., -height/2], atol=.006)
    assert depth.numpy().max() == pytest.approx(thick/2, abs=1e-6)
    assert series.numpy()[-1, 0, SERIES.index("wall_slab_deep")] == pytest.approx(8.)
    assert series.numpy()[-1, 0, SERIES.index("cavity")] == pytest.approx(4.)


def test_floor_monitor_keeps_the_first_sample_below_the_limit_in_both_frames():
    import warp as wp
    from newton_demo.common import initialize
    from newton_demo.earth_hole.contact import monitor_floor
    device = initialize("cpu")
    body_q = wp.array([[0., 0., 0., 0., 0., 0., 1.]]*2+[[.5, 0., .2, 0., 0., 0., 1.]], dtype=wp.transform, device=device)
    event = wp.zeros(2, dtype=int, device=device)
    where = wp.zeros((2, 2), dtype=wp.vec3, device=device)
    heights = [[.01, .3], [-.01, .3], [-.03, .3], [-.5, .3]]     # one sinking particle, one resting
    for step, (sinking, resting) in enumerate(heights):
        wp.launch(monitor_floor, dim=2, inputs=[wp.array([step], dtype=int, device=device),
            wp.array([[.4, 0., sinking], [0., 0., resting]], dtype=wp.vec3, device=device), body_q, 3, 2, 2, .02,
            event, where], device=device)
    assert event.numpy().tolist() == [3, 0]                       # step 2, stored as step+1
    np.testing.assert_allclose(where.numpy()[0], [[.4, 0., -.03], [-.1, 0., -.23]], atol=1e-6)


def test_momentum_balance_closes_only_with_the_impulse_counted_once_on_the_collider():
    from newton_demo.earth_hole.contact import GRAVITY, momentum_balance
    mass, dt, steps = 180., .0025, 20
    support = np.zeros((steps+1, 6))
    support[:-1, 5] = -mass*GRAVITY*dt      # soil at rest pushes a static floor down
    resting = momentum_balance(np.zeros((steps+1, 3)), support, mass, dt)
    assert max(resting["residual_abs_sum_ns"]) < 1e-9
    falling = np.zeros((steps+1, 3))
    falling[:, 2] = -mass*GRAVITY*dt*np.arange(steps+1)
    assert max(momentum_balance(falling, np.zeros((steps+1, 6)), mass, dt)["residual_abs_sum_ns"]) < 1e-9
    flipped = momentum_balance(np.zeros((steps+1, 3)), -support, mass, dt)
    assert flipped["residual_fraction_of_collider_impulse"][2] == pytest.approx(2.)
    doubled = momentum_balance(np.zeros((steps+1, 3)), 2*support, mass, dt)
    assert doubled["residual_fraction_of_collider_impulse"][2] == pytest.approx(.5)


def test_static_balance_recovers_a_known_load_about_each_joint():
    """One carried 2 kg particle: controller, wrench and weight moments must agree."""
    from newton_demo.earth_hole.contact import GRAVITY, static_balance
    config = load_config()
    sim, arm = config["simulation"], config["excavator"]
    q = np.array([-.6, 1.2, .5])
    origins = joint_origins(q, config)
    angles = np.cumsum(q)
    _, com, _ = mass_properties(config)
    particle = origins[2]+[-.1, .02, .3]
    force = np.array([0., 0., -2.*GRAVITY])
    center = origins[2]+rotate_y(com[2], angles[2])
    wrench = np.zeros((3, 6))
    wrench[2, :3] = force
    wrench[2, 3:] = np.cross(particle-center, force)
    expected = (particle[0]-origins[:, 0])*2.*GRAVITY
    rigid_steps, coupling_steps = round(1./sim["rigid_dt_s"]), round(1./sim["mpm_dt_s"])
    history = np.zeros((rigid_steps, 1, HISTORY_WIDTH))
    history[:, 0, FIELDS["q"]:FIELDS["q"]+3] = q
    history[:, 0, FIELDS["q_ref"]:FIELDS["q_ref"]+3] = q-expected/np.asarray(arm["kp"])
    poses = np.zeros((coupling_steps+1, 1, 3, 7))
    poses[..., :3] = origins
    poses[..., 4], poses[..., 6] = np.sin(angles/2), np.cos(angles/2)
    record = {"history": history, "body_poses": poses,
              "body_wrenches": np.broadcast_to(wrench, (coupling_steps+1, 1, 3, 6)),
              "final_particles": np.array([[particle, [0., 0., .1]]]), "particle_masses": np.array([[2., 5.]])}
    result = static_balance(record, config)
    assert result["carried_mass_kg"] == pytest.approx(2.)
    assert result["soil_vertical_force_n"] == pytest.approx(-result["carried_weight_n"])
    np.testing.assert_allclose(result["weight_moment_nm"], expected, rtol=1e-12)
    np.testing.assert_allclose(result["wrench_moment_nm"], expected, rtol=1e-9)
    np.testing.assert_allclose(result["controller_moment_nm"], -expected, rtol=1e-9)


def test_monitored_gpu_run_matches_preserved_environment_and_closes_momentum():
    """Short coupled dig: the logging must not change physics and impulses must balance."""
    from newton_demo.common import initialize
    from newton_demo.earth_articulated.environment import Environment
    from newton_demo.earth_hole.contact import MonitoredEnvironment, momentum_balance, static_balance
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for Newton implicit MPM")
    config = load_config()
    plain = Environment(config)
    plain.run()
    expected = plain.last_record["final_particles"].copy()
    del plain
    env = MonitoredEnvironment(config)
    env.run()
    record, logged = env.last_record, env.diagnostics_record()
    np.testing.assert_array_equal(record["final_particles"], expected)
    # The monitor's cavity mass repeats the preserved cavity kernel at every step.
    np.testing.assert_allclose(logged["passage_series"][:, :, 0], record["cavity_mass"], rtol=1e-5, atol=1e-6)
    balance = momentum_balance(logged["soil_momentum"], logged["collider_impulse"],
        float(record["particle_masses"].sum(dtype=float)), config["simulation"]["mpm_dt_s"])
    assert max(balance["net_residual_fraction_of_collider_impulse"]) < .01
    static = static_balance(record, config)
    assert static["soil_vertical_force_n"] == pytest.approx(-static["carried_weight_n"], rel=.01)
    np.testing.assert_allclose(static["wrench_moment_nm"], static["weight_moment_nm"], rtol=.02)


def box_surface_checks(vertices, triangles, boxes):
    """Closed-manifold flag, enclosed volume and the area of faces with solid on both sides."""
    edges = {}
    for a, b, c in triangles:
        for edge in [(a, b), (b, c), (c, a)]:
            edges[edge] = edges.get(edge, 0)+1
    closed = all(edges.get((b, a), 0) == count for (a, b), count in edges.items())
    p0, p1, p2 = [vertices[triangles[:, i]] for i in range(3)]
    normal = np.cross(p1-p0, p2-p0)
    area = np.linalg.norm(normal, axis=1)/2
    normal /= 2*area[:, None]
    centre = (p0+p1+p2)/3
    solid = lambda points: np.any([np.all(np.abs(points-np.asarray(c)) < np.asarray(h), axis=-1) for c, h in boxes], axis=0)
    inner = solid(centre+1e-4*normal) & solid(centre-1e-4*normal)
    return closed, float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()/6), float(area[inner].sum())


def test_union_mesh_keeps_the_bucket_solid_and_has_no_face_inside_it():
    """The collider surface used for the repair, against the concatenated boxes the solver builds."""
    from newton_demo.earth_hole.scene import union_mesh
    boxes = bucket_boxes(load_config())
    volume = sum(np.prod(2*np.asarray(half)) for _, half in boxes)   # the four boxes do not overlap
    closed, enclosed, inner = box_surface_checks(*union_mesh(boxes), boxes)
    assert closed and inner == 0.
    assert enclosed == pytest.approx(volume, rel=1e-9)
    parts = [union_mesh([box]) for box in boxes]
    offsets = np.cumsum([0]+[len(vertices) for vertices, _ in parts])
    merged = (np.vstack([vertices for vertices, _ in parts]),
              np.vstack([triangles+offset for (_, triangles), offset in zip(parts, offsets)]))
    # The concatenated boxes keep faces with solid on both sides: the side walls stand on the
    # bottom plate and end against the back wall. Those four seams alone have this area.
    length, _, height = load_config()["excavator"]["bucket_size_m"]
    thick = load_config()["excavator"]["wall_thickness_m"]
    assert box_surface_checks(*merged, boxes)[2] >= 2*length*thick+2*thick*height-1e-12
    # Overlapping boxes also give one surface with the volume of the union.
    closed, enclosed, inner = box_surface_checks(*union_mesh([([0, 0, 0], [1, 1, 1]), ([1, 0, 0], [1, .5, .5])]),
                                                 [([0, 0, 0], [1, 1, 1]), ([1, 0, 0], [1, .5, .5])])
    assert closed and inner == 0. and enclosed == pytest.approx(8+1, rel=1e-9)


def test_watertight_colliders_gpu_run_stops_the_floor_and_wall_leaks():
    """The sampling that loses a particle through the ground with box colliders keeps it with
    watertight surfaces of the same solids, and the soil load stays where it was."""
    from newton_demo.common import initialize
    from newton_demo.earth_articulated.config import merge
    from newton_demo.earth_articulated.trajectory import nominal_controls
    from newton_demo.earth_hole.contact import NUMERICS, run_environment
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for Newton implicit MPM")
    import tempfile
    rows = {}
    for watertight in [False, True]:
        config = merge(load_config(), {"simulation": {**NUMERICS["nominal"], "seed": 1, "world_count": 1,
                                                      "watertight_colliders": watertight}})
        with tempfile.TemporaryDirectory() as folder:
            summary = run_environment(config, [nominal_controls(config)[1:-1].ravel()], folder)
        rows[watertight] = summary["rows"][0], summary["momentum_balance"]
    half_cell = .5*NUMERICS["nominal"]["grid_spacing_m"]
    assert rows[False][0]["maximum_ground_penetration_m"] > half_cell
    row, balance = rows[True]
    assert row["maximum_ground_penetration_m"] < half_cell
    passage = row["passage"]
    assert passage["closed_wall_outflow_mass_kg"]+passage["closed_wall_inflow_mass_kg"] <= .01*passage["maximum_cavity_mass_kg"]
    assert balance["residual_fraction_of_moving_body_impulse"] < .01
    assert row["peak_soil_force_n"] == pytest.approx(rows[False][0]["peak_soil_force_n"], rel=.03)


def test_deepened_bed_keeps_the_joint_reference_and_the_dig_depth():
    """Lowering the floor lifts pivot, soil surface and path together: same joint motion, same cut."""
    from newton_demo.earth_articulated.trajectory import nominal_controls, prepare
    from newton_demo.earth_hole.contact import deepened
    config = load_config()
    parameters = nominal_controls(config)[1:-1].ravel()[None]
    deep, lifted = deepened(config, parameters, .15)
    before, after = prepare(config, parameters[0]), prepare(deep, lifted[0])
    np.testing.assert_allclose(after["q"], before["q"], atol=1e-12)
    np.testing.assert_allclose(after["pose"][:, 1], before["pose"][:, 1]+.15, atol=1e-12)
    assert deep["soil"]["bed_size_m"][2] == pytest.approx(config["soil"]["bed_size_m"][2]+.15)
    assert config["soil"]["bed_size_m"][2] == load_config()["soil"]["bed_size_m"][2]   # the input is not modified
