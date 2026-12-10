import json

import numpy as np
import pytest

from newton_demo.earth_articulated.kinematics import rotate_y
from newton_demo.earth_articulated.metrics import cavity_mask
from newton_demo.earth_articulated.reconciliation import classify_bucket, reconcile


def test_disjoint_terminal_mass_and_wall_depth():
    config = {"excavator": {"bucket_size_m": [.4, .4, .3], "wall_thickness_m": .04},
              "soil": {"bed_size_m": [1., 1., .25], "wall_height_m": .5},
              "simulation": {"grid_spacing_m": .08, "maximum_bucket_wall_penetration_m": .01}}
    local = np.array([[-.2, 0, -.15], [-.1, 0, -.1], [.003, 0, -.15],
                      [-.2, 0, -.312], [-.5, 0, -.15], [-.1, .5, -.1],
                      [-.1, 0, -.7], [-.1, 0, -.45], [0., 0, -.1],
                      [-.2, -.204, -.15], [-.2, .206, -.15]])
    pose = np.array([0., 0, .8, 0, 0, 0, 1])
    points = local+pose[:3]
    masses = np.arange(1., 12.)
    initial = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0], dtype=bool)
    result = reconcile(points, masses, pose, initial, config)
    json.dumps(result, allow_nan=False)
    total = result["all_particles"]
    assert total["total_mass_kg"] == 66
    assert total["cavity"] == {"particle_count": 3, "mass_kg": 12.}
    assert total["wall"] == {"particle_count": 4, "mass_kg": 28.}
    assert total["other"] == {"particle_count": 4, "mass_kg": 26.}
    assert total["categories"]["initial_payload_wall"]["mass_kg"] == 13
    assert total["categories"]["initial_payload_other"]["mass_kg"] == 13
    assert total["categories"]["noninitial_wall"]["mass_kg"] == 15
    assert total["categories"]["noninitial_other"]["mass_kg"] == 13
    assert result["above_bed"]["total_mass_kg"] == 59
    assert result["above_walls"]["total_mass_kg"] == 47
    assert result["above_walls"]["other"]["mass_kg"] == 11
    assert result["initial_payload_final"]["total_mass_kg"] == 27
    assert result["initial_payload_final"]["cavity"]["mass_kg"] == 1
    assert result["initial_payload_final"]["wall"]["mass_kg"] == 13
    for name in ["all_particles", "above_bed", "above_walls", "initial_payload_final"]:
        row = result[name]
        assert sum(part["particle_count"] for part in row["categories"].values()) == row["total_particle_count"]
        assert row["particle_count_residual"] == 0
        assert row["mass_residual_kg"] == pytest.approx(0, abs=1e-12)
    penetration = result["wall_penetration"]
    assert penetration["maximum_depth_m"] == pytest.approx(.012)
    assert penetration["maximum_depth_to_thickness_ratio"] == pytest.approx(.3)
    expected_rms = np.sqrt((3*.003**2+4*.012**2+10*.004**2+11*.006**2)/28)
    assert penetration["mass_weighted_rms_depth_m"] == pytest.approx(expected_rms)
    assert penetration["particle_count_deeper_than_tolerance"] == 1
    assert penetration["mass_deeper_than_tolerance_kg"] == 4

    # Rotation must preserve known slab depths away from boundary roundoff.
    selected = np.array([0, 2, 3, 9, 10])
    angle = .7
    rotated_pose = np.array([1., 2., 3., 0, np.sin(angle/2), 0, np.cos(angle/2)])
    rotated_points = rotate_y(local[selected], angle)+rotated_pose[:3]
    inside, wall, depth = classify_bucket(rotated_points, rotated_pose, config)
    np.testing.assert_array_equal(inside, [True, False, False, False, False])
    np.testing.assert_array_equal(wall, ~inside)
    np.testing.assert_allclose(depth, [0, .003, .012, .004, .006], atol=1e-14)

    # Float32 faces must use precisely the existing terminal-cavity convention.
    pose32 = rotated_pose.astype(np.float32)
    points32 = (rotate_y(local, angle)+rotated_pose[:3]).astype(np.float32)
    inside32, _, _ = classify_bucket(points32, pose32, config)
    np.testing.assert_array_equal(inside32, cavity_mask(points32, pose32, config))


def test_inner_skin_excludes_outer_faces_and_uses_euclidean_corner_distance():
    config = {"excavator": {"bucket_size_m": [.4, .4, .3], "wall_thickness_m": .04},
              "soil": {"bed_size_m": [1., 1., .25], "wall_height_m": .5},
              "simulation": {"grid_spacing_m": .08, "maximum_bucket_wall_penetration_m": .01}}
    local = np.array([[-.2, 0, -.15], [.003, 0, -.15], [.039, 0, -.15],
                      [.008, .208, -.15], [.006, .206, -.15], [-.5, 0, -.15],
                      [-.2, 0, -.303], [-.2, 0, -.312], [0., 0, -.1],
                      [-.403, 0, -.303]])
    pose = np.array([0., 0, .8, 0, 0, 0, 1])
    masses = np.arange(1., 11.)
    result = reconcile(local+pose[:3], masses, pose, np.ones(10, dtype=bool), config)
    total = result["all_particles"]
    assert total["cavity"] == {"particle_count": 2, "mass_kg": 10.}
    assert total["inner_skin"] == {"particle_count": 4, "mass_kg": 24.}
    assert total["outer_or_deeper_wall"] == {"particle_count": 3, "mass_kg": 15.}
    assert total["other"] == {"particle_count": 1, "mass_kg": 6.}
    assert total["cavity_plus_inner_skin_diagnostic"] == {"particle_count": 6, "mass_kg": 34.}
    assert result["wall_penetration"]["inner_skin_mass_fraction_of_wall"] == pytest.approx(24/39)
    for name in ["all_particles", "above_bed", "above_walls", "initial_payload_final"]:
        row = result[name]
        pieces = [row[key] for key in ["cavity", "inner_skin", "outer_or_deeper_wall", "other"]]
        assert sum(part["particle_count"] for part in pieces) == row["total_particle_count"]
        assert sum(part["mass_kg"] for part in pieces) == pytest.approx(row["total_mass_kg"])
        assert row["skin_partition_particle_count_residual"] == 0
        assert row["skin_partition_mass_residual_kg"] == pytest.approx(0, abs=1e-12)
    # An outer-face center can have small slab depth and still be far from the
    # cavity. The (8,8) mm corner is outside the 10 mm Euclidean skin radius,
    # whereas the (6,6) mm corner is inside it. Test both after rotation too.
    selected = np.array([1, 2, 3, 4])
    angle = .7
    rotated_pose = np.array([1., 2., 3., 0, np.sin(angle/2), 0, np.cos(angle/2)])
    rotated_points = rotate_y(local[selected], angle)+rotated_pose[:3]
    rotated = reconcile(rotated_points, masses[selected], rotated_pose, np.ones(4, dtype=bool), config)
    assert rotated["all_particles"]["inner_skin"] == {"particle_count": 2, "mass_kg": 7.}
    assert rotated["all_particles"]["outer_or_deeper_wall"] == {"particle_count": 2, "mass_kg": 7.}
    assert rotated["all_particles"]["cavity"]["particle_count"] == 0
