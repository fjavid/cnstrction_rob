import numpy as np
import warp as wp

from newton_demo.earth_articulated.leakage import (
    analyze_record, monitor_hold, reset_flags, summarize_flags,
)


def _world_points(local, pose):
    vector, scalar = pose[3:6], pose[6]
    cross = np.cross(vector, local)
    return local+2*scalar*cross+2*np.cross(vector, cross)+pose[:3]


def test_closed_wall_passage_and_open_exit_evidence():
    """A crossing must pass the full wall; legitimate open exits stay distinct."""
    size, thickness = np.array([.24, .25, .22]), .025
    local = np.tile([-.1, 0, -.1], (4, 8, 1)).astype(float)
    local[:, 4, 0] = .1  # Never part of the initial held payload.
    local[2, 0, 0] = .04  # Through back.
    local[2, 1, 2] = -.26  # Through bottom.
    local[2, 2, 0] = -.30  # Out the mouth before a later closed-plane crossing.
    local[3, 2, 0] = .04
    local[2, 3, 0] = .012  # Enters wall region but does not cross its outside.
    local[2, 5, 1] = .16  # Through positive-y side.
    local[2, 6, 2] = .1  # Open top exit before later crossing.
    local[3, 6, 2] = -.3
    local[2, 7] = [-.30, .2, -.1]  # Ambiguous open+closed corner: call open.
    angle = 1.1
    pose = np.array([.4, .2, .7, 0, np.sin(angle/2), 0, np.cos(angle/2)])
    points = _world_points(local, pose)
    body = np.tile([0., 0, 0, 0, 0, 0, 1], (4, 1, 3, 1))
    body[:, 0, 2] = pose
    masses = np.arange(1., 9.)
    config = {"simulation": {"settle_s": .1, "mpm_dt_s": .1},
              "trajectory": {"duration_s": 0.},
              "excavator": {"bucket_size_m": size.tolist(), "wall_thickness_m": thickness}}
    record = {"snapshot_times": np.arange(4)*.1, "body_times": np.arange(4)*.1,
              "body_poses": body, "particle_snapshots": points, "particle_masses": masses[None]}
    result = analyze_record(record, config)
    assert result["hold_initial_particle_count"] == 7
    assert result["hold_initial_mass_kg"] == 31
    assert result["hold_closed_wall_crossing_particle_count"] == 3
    assert result["hold_closed_wall_crossing_mass_kg"] == 9
    assert result["hold_open_exit_particle_count"] == 3
    assert [row["particle_id"] for row in result["events"]] == [0, 1, 5]
    assert [row["outer_faces"] for row in result["events"]] == ["back", "bottom", "positive_y_side"]
    assert all(row["first_observed_time_s"] == .2 for row in result["events"])

    index = wp.zeros(1, dtype=int, device="cpu")
    q = wp.empty(8, dtype=wp.vec3, device="cpu")
    body_q = wp.array(body[0, 0], dtype=wp.transform, device="cpu")
    flags = wp.zeros((8, 3), dtype=int, device="cpu")
    for step in range(4):
        index.assign([step])
        q.assign(points[step])
        wp.launch(monitor_hold, dim=8,
            inputs=[index, 1, q, body_q, 8, wp.vec3(*size), thickness, flags], device="cpu")
    actual = flags.numpy()
    np.testing.assert_array_equal(np.flatnonzero(actual[:, 2]), [0, 1, 5])
    summary = summarize_flags(actual, masses, 8)[0]
    for key, value in summary.items():
        assert result[key] == value


def test_world_clocks_and_selective_leakage_reset():
    """Independent hold clocks and selective resets preserve the neighbor."""
    size = wp.vec3(.24, .25, .22)
    body = np.tile([0., 0, 0, 0, 0, 0, 1], (6, 1))
    body[5, :3] = [2., 1., 0.]
    body_q = wp.array(body, dtype=wp.transform, device="cpu")
    clocks = wp.array([1, 0], dtype=int, device="cpu")
    points = wp.array([[-.1, 0, -.1], [1.9, 1., -.1]], dtype=wp.vec3, device="cpu")
    flags = wp.zeros((2, 3), dtype=int, device="cpu")

    def monitor(clock, positions):
        clocks.assign(clock)
        points.assign(positions)
        wp.launch(monitor_hold, dim=2,
            inputs=[clocks, 1, points, body_q, 1, size, .025, flags], device="cpu")

    monitor([1, 0], [[-.1, 0, -.1], [1.9, 1., -.1]])
    np.testing.assert_array_equal(flags.numpy(), [[1, 0, 0], [0, 0, 0]])
    monitor([2, 1], [[.04, 0, -.1], [1.9, 1., -.1]])
    np.testing.assert_array_equal(flags.numpy(), [[1, 0, 1], [1, 0, 0]])
    mask = wp.array([True, False, False], dtype=wp.bool, device="cpu")
    wp.launch(reset_flags, dim=2, inputs=[mask, 1, flags], device="cpu")
    np.testing.assert_array_equal(flags.numpy(), [[0, 0, 0], [1, 0, 0]])
    monitor([0, 2], [[-.1, 0, -.1], [2.04, 1., -.1]])
    np.testing.assert_array_equal(flags.numpy(), [[0, 0, 0], [1, 0, 1]])
    monitor([1, 3], [[-.1, 0, -.1], [1.9, 1., -.1]])
    np.testing.assert_array_equal(flags.numpy(), [[1, 0, 0], [1, 0, 1]])
