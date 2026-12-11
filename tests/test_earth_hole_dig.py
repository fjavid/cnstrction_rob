"""Dig strokes: the bottom plate must stay inside what the lip has cut, and the cycle must be a valid reference."""

import json

import numpy as np

from newton_demo.common import ROOT
from newton_demo.earth_hole import dig, motion
from newton_demo.earth_hole.config import load_config


def test_plate_intrusion_is_zero_for_a_sliding_plate_and_the_heel_depth_for_a_curled_one():
    config = load_config(ROOT/"configs/earth_hole/single_cycle.json")
    length, thick = config["excavator"]["bucket_size_m"][0], config["excavator"]["wall_thickness_m"]
    r = np.linspace(1.4, .8, 600)
    level = np.column_stack([r, np.full_like(r, .2), np.zeros_like(r)])      # plate slides in its own plane, 0.1 m deep
    late = r < 1.4-2*(length+thick)                                          # the whole plate is over ground the lip has cut
    assert dig.plate_intrusion(level, config, .3)[late].max() < 1e-3
    curled = level.copy()
    curled[:, 2] = .5                                                         # heel lower than the lip
    expected = np.sin(.5)*(length+1.5*thick)                                 # rear bottom corner below the leading edge's cut
    assert abs(dig.plate_intrusion(curled, config, .3)[late].max()-expected) < 3e-3
    # In the air nothing is cut and nothing intrudes.
    assert dig.plate_intrusion(curled+[0., .5, 0.], config, .3).max() == 0


def test_stroke_cycle_is_a_clean_reference_from_park_to_park():
    config = load_config(ROOT/"configs/earth_hole/single_cycle.json")
    site = config["site"]
    surface = site["floor_z_m"]+site["bed_height_m"]
    action = {"yaw_rad": .1, "end_radius_m": .79, "run_m": .16, "bottom_z_m": surface-.05}
    phases = dig.cycle(config, action, surface)
    json.dumps(phases)                                                       # plain numbers, so a run can save it
    reference = motion.build(phases, config)
    assert reference["phase_names"] == ["approach", "cut", "curl", "swing", "dump", "return"]
    park = config["motion"]["park_pose"]
    np.testing.assert_allclose(reference["pose"][[0, -1]], [park, park], atol=1e-9)
    stroke = np.isin(reference["phase"], [1, 2])
    assert np.allclose(reference["pose"][stroke, 3], .1)                     # the stroke stays in one arm plane
    assert dig.plate_intrusion(reference["pose"][stroke], config, surface).max() < .003
    cut_end = reference["pose"][reference["deadline_steps"][1]]
    np.testing.assert_allclose(cut_end[:2], [.79, surface-.05], atol=1e-9)   # the level run ends where the action says
    # The lip leaves the soil by moving up and away from the soil in front of it, not further into it.
    curl = reference["pose"][reference["phase"] == 2]
    below = curl[curl[:, 1] < surface]
    assert below[:, 0].min() > .79-.01
    # The wrist stops over the centre of the spoil zone for the dump.
    dump = reference["pose"][reference["deadline_steps"][3]]
    assert abs(dump[3]-np.arctan2(.85, .9)) < 1e-9


def test_heuristic_digs_the_far_end_first_then_the_near_end_and_reads_loose_soil_as_work():
    from newton_demo.earth_hole import heuristic
    from newton_demo.earth_hole.metrics import evaluate_hole
    from newton_demo.earth_hole.synthetic import bed_particles, hole_mask, pile_positions
    config = load_config(ROOT/"configs/earth_hole/single_cycle.json")
    spacing = .02
    initial, masses = bed_particles(config, spacing)
    surface = config["site"]["floor_z_m"]+config["site"]["bed_height_m"]
    axis = np.asarray(config["excavator"]["swing_axis_xy_m"])
    centre = np.asarray(config["target"]["footprint"]["center_xy_m"])
    hole, fields = evaluate_hole(initial, initial, masses, config)
    target = hole["target"]
    candidates = heuristic.next_actions(fields, target, config)
    action, top, profile = candidates[0]
    middle = np.hypot(*(centre-axis))
    assert abs(action["yaw_rad"]-np.arctan2(*(centre-axis)[::-1])) < .03 and abs(top-surface) < .02
    assert action["end_radius_m"]+action["run_m"] > middle+.1           # the run starts at the far rim of the hole
    assert action["run_m"] > .2                                          # and runs on long enough to end with a level plate
    assert target["bottom_z_m"] < action["bottom_z_m"]-.02 < surface     # the lip rides above the target bottom
    reference = motion.build(dig.cycle(config, action, top), config)
    stroke = np.isin(reference["phase"], [1, 2])
    assert dig.plate_intrusion(reference["pose"][stroke], config, profile).max() < dig.PLATE_INTRUSION_LIMIT_M
    # The other candidates are the same stroke shifted along the radius.
    assert sorted(round(other[0]["end_radius_m"]-action["end_radius_m"], 3) for other in candidates) == [-.06, -.03, 0., .03, .06]

    def dug(mask, pile_centre):
        final = initial.copy()
        final[mask] = pile_positions(pile_centre, int(mask.sum()), spacing, surface)
        return evaluate_hole(initial, final, masses, config)

    spoil = config["target"]["spoil"]["center_xy_m"]
    in_hole = hole_mask(initial, target, run_per_rise=.5)
    far_half = in_hole & (np.hypot(*(initial[:, :2]-axis).T) > middle)
    _, half_fields = dug(far_half, spoil)
    second = heuristic.next_actions(half_fields, target, config)[0][0]
    assert second["end_radius_m"]+second["run_m"] < middle+.03          # the dug far half is not chosen again
    # The near half is dug by a run that ends far enough inside the allowed top footprint for the soil it pushes.
    near_edge = middle-target["footprint"]["size_m"][0]/2-target["top_margin_m"]
    assert second["end_radius_m"] >= near_edge+heuristic.PUSH_MARGIN_M-1e-9
    # A finished hole with part of its soil heaped across the edge of the allowed top footprint fails on the
    # protected ground. The heuristic digs only the bottom footprint, so it has nothing left to do.
    heap_centre = [float(centre[0])-.33, float(centre[1])]
    heaped, heap_fields = dug(in_hole, heap_centre)
    assert "ground_raised_on_protected_ground" in heaped["failure_reasons"]
    assert heuristic.next_actions(heap_fields, target, config) == []
    done, done_fields = dug(in_hole, spoil)
    assert done["geometry_disposal_success"], done["failure_reasons"]
    assert heuristic.next_actions(done_fields, target, config) == []
    # The same hole with every third removed particle left in place: soil at a third of the bed density,
    # much of it below the occupancy threshold of the measured surface. The metric reads more missing soil
    # than the surface shows, and the heuristic digs it.
    loose = in_hole.copy()
    loose[np.flatnonzero(in_hole)[::3]] = False
    left, left_fields = dug(loose, spoil)
    assert "remaining_required_material" in left["failure_reasons"]
    assert left["missing_volume_occupied_m3"] > 1.5*left["missing_volume_below_surface_m3"]
    assert heuristic.next_actions(left_fields, target, config)


def test_heuristic_episode_gpu_continues_the_soil_from_cycle_to_cycle_without_extra_time(tmp_path):
    """Two heuristic cycles at 8 particles per cell: each starts from the soil the last one left."""
    import pytest
    from newton_demo.common import initialize
    from newton_demo.earth_hole.metrics import evaluate_hole
    from newton_demo.earth_hole.simulate import simulate_heuristic
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for Newton implicit MPM")
    config = load_config(ROOT/"configs/earth_hole/pilot.json")
    config["simulation"]["particle_spacing_m"] = .02
    config["episode"]["maximum_cycles"] = 2
    result = simulate_heuristic(config, tmp_path)
    assert result["stop_reason"] == "cycle_budget" and result["cycles_run"] == 2
    first, second = result["cycles"]
    assert first["valid_physics"] and first["feasible"] and second["valid_physics"] and second["feasible"]
    # The second stroke was chosen from the terrain the first left, so it is not the same stroke.
    assert first["action"] != second["action"]
    # Every cycle takes the fixed duration of its phases and dwells: no hidden extension.
    durations = [row["motion"]["duration_s"] for row in result["cycles"]]
    assert np.allclose(durations, durations[0]) and result["simulated_cycle_seconds"] == pytest.approx(sum(durations))
    assert result["estimated_pump_energy_j"] == pytest.approx(sum(row["motion"]["estimated_pump_energy_j"] for row in result["cycles"]))
    # Nothing is reset between cycles: the second cycle starts where the first ended.
    with np.load(tmp_path/"cycle_01/trajectory.npz") as one, np.load(tmp_path/"cycle_02/trajectory.npz") as two:
        start = two["particle_snapshot_origin"]+float(two["particle_snapshot_step_m"])*two["particle_snapshot_steps"][0].astype(np.int32)
        np.testing.assert_allclose(start, one["particles"][0], atol=1e-4)
        np.testing.assert_array_equal(one["initial_particles"], two["initial_particles"])
        np.testing.assert_allclose(two["history"][0, 0, :4], one["final_q"][0], atol=1e-3)
    # More of the required soil is gone after the second cycle, and the final metrics come from the saved final state.
    assert second["hole"]["missing_volume_m3"] < first["hole"]["missing_volume_m3"]
    with np.load(tmp_path/"final_state.npz") as final:
        masses = np.full(len(final["particles"]), float(final["particle_mass"]))
        again, _ = evaluate_hole(final["initial_particles"], final["particles"], masses, config, in_bucket=final["in_bucket"])
    assert again["missing_volume_m3"] == pytest.approx(result["final_hole"]["missing_volume_m3"])
    assert again["failure_reasons"] == result["final_hole"]["failure_reasons"]
    assert abs(result["final_hole"]["ledger_residual_kg"]) < 1e-6
