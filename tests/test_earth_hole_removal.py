"""Cycle without dumping: the shortened reference, and soil particles taken out of the MPM solve."""

import numpy as np
import pytest

from newton_demo.common import ROOT
from newton_demo.earth_hole.config import load_config


def test_cycle_without_dump_starts_where_the_last_one_ended_and_ends_parked():
    from newton_demo.earth_hole import dig, motion
    config = load_config(ROOT/"configs/earth_hole/removal_check.json")
    park = config["motion"]["park_pose"]
    action = {"yaw_rad": .4, "end_radius_m": .81, "run_m": .23, "bottom_z_m": .2}
    phases = dig.cycle_without_dump(config, action, .26, start_yaw=.1)
    reference = motion.build(phases, config)
    assert reference["phase_names"] == ["approach", "cut", "curl"]
    np.testing.assert_allclose(reference["pose"][0], [*park[:3], .1])
    np.testing.assert_allclose(reference["pose"][-1], [*park[:3], .4], atol=1e-9)
    # The cut and the curl are the ones of the full cycle, so the stroke itself is unchanged.
    full = dig.cycle(config, action, .26)
    assert phases[1:] == full[1:3] and reference["times"][-1] == pytest.approx(8.5)


def test_deactivated_particles_leave_the_mpm_solve():
    """Three walled soil columns at rest. World 0 loses its lower half: the upper half must fall. World 1
    loses its upper half: the lower half must stay. World 2 is untouched and must not notice. Switched-off
    particles must stay where they were parked."""
    import newton
    import warp as wp
    from newton.solvers import SolverImplicitMPM
    from newton_demo.common import initialize
    from newton_demo.earth_hole.episode import deactivate
    device = initialize("cpu")
    spacing = .02
    axes = [(np.arange(count)+.5)*spacing for count in (6, 6, 10)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    with wp.ScopedDevice(device):
        template = newton.ModelBuilder(gravity=(0, 0, -9.81))
        SolverImplicitMPM.register_custom_attributes(template)
        template.add_particles(points.tolist(), np.zeros_like(points).tolist(), [1600.*spacing**3]*len(points), radius=[.5*spacing]*len(points))
        builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
        SolverImplicitMPM.register_custom_attributes(builder)
        tray = newton.ModelBuilder(gravity=(0, 0, -9.81))
        shape = newton.ModelBuilder.ShapeConfig(density=0, mu=.4)
        tray_template = newton.ModelBuilder(gravity=(0, 0, -9.81))
        for center, half in [([.06, .06, -.05], [.5, .5, .05]), ([-.05, .06, .15], [.05, .16, .15]), ([.17, .06, .15], [.05, .16, .15]),
                             ([.06, -.05, .15], [.06, .05, .15]), ([.06, .17, .15], [.06, .05, .15])]:
            tray_template.add_shape_box(-1, xform=wp.transform(center, wp.quat_identity()), hx=half[0], hy=half[1], hz=half[2], cfg=shape)
        for _ in range(3):
            builder.add_world(template)
            tray.add_world(tray_template)
        model = builder.finalize(device=device)
        for key, value in dict(young_modulus=1e15, poisson_ratio=.3, friction=.68, yield_pressure=1e12, yield_stress=0.,
                               tensile_yield_ratio=0., hardening=0., dilatancy=0.).items():
            getattr(model.mpm, key).fill_(value)
        solver = SolverImplicitMPM(model, SolverImplicitMPM.Config(voxel_size=.04, separate_worlds=True, grid_type="sparse",
            max_active_cell_count=4096, max_iterations=50, tolerance=0., strain_basis="P0", collider_basis="pic27",
            warmstart_mode="particles", critical_fraction=0.), verbose=False, enable_timers=False)
        solver.setup_collider(model=tray.finalize(device=device))
        state = model.state()
        for _ in range(120):
            solver.step(state, state, None, None, .005)
        settled, count = state.particle_q.numpy().copy(), len(points)
        remove = np.zeros(3*count, dtype=np.int32)
        remove[:count] = settled[:count, 2] < np.median(settled[:count, 2])
        remove[count:2*count] = settled[count:2*count, 2] > np.median(settled[count:2*count, 2])
        copies = solver._mpm_model
        wp.launch(deactivate, dim=3*count, inputs=[wp.array(remove, dtype=int), int(newton.ParticleFlags.ACTIVE), wp.vec3(0., 0., 10.),
                  model.particle_flags, copies.particle_flags, copies.material_particle_flags, state.particle_q, state.particle_qd])
        parked = state.particle_q.numpy().copy()
        for _ in range(40):
            solver.step(state, state, None, None, .005)
        final = state.particle_q.numpy()
    removed, world = remove != 0, np.arange(3*count)//count
    upper, rest = ~removed & (world == 0), ~removed & (world > 0)
    np.testing.assert_allclose(parked[removed], settled[removed]+[0., 0., 10.], atol=1e-5)
    assert np.array_equal(final[removed], parked[removed])
    assert np.isfinite(final).all()
    assert (final[upper, 2]-parked[upper, 2]).mean() < -.03            # nothing holds the upper half up any more
    assert np.linalg.norm(final[rest]-parked[rest], axis=1).max() < 1e-3


def test_removal_check_gpu_run_passes_at_8_particles_per_cell(tmp_path):
    """Two worlds, two strokes each without dumping; the bucket's load is removed after every stroke."""
    from newton_demo.common import initialize
    from newton_demo.earth_hole.removal import check_removal
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for Newton implicit MPM")
    config = load_config(ROOT/"configs/earth_hole/removal_check.json", {"simulation": {"particle_spacing_m": .02}})
    result = check_removal(config, tmp_path)
    assert result["passed"], (result["checks"], result["rows"])
