"""Soil episode of the four-joint machine: collider surfaces, particle cloud and one coupled cycle."""

import numpy as np
import pytest

from newton_demo.common import ROOT
from newton_demo.earth_hole.config import load_config


def soil_config(**simulation):
    config = load_config(ROOT/"configs/earth_hole/single_cycle.json")
    config["simulation"].update(simulation)
    return config


def test_soil_collider_surfaces_are_the_boxes_of_the_rigid_model():
    """The soil reads a second model. Its bodies must be the rigid model's bodies, box for box."""
    import newton
    import warp as wp
    from newton_demo.common import initialize
    from newton_demo.earth_hole.scene import collider_model, machine_boxes, make_machine, site_walls, union_mesh
    config = soil_config(world_count=2)
    device = initialize("cpu")
    statics = site_walls(config)
    with wp.ScopedDevice(device):
        rigid = make_machine(config, config["motion"]["park_pose"], device, statics)
        colliders = collider_model(machine_boxes(config), statics, .4, 2, device)
    assert colliders.body_count == rigid.body_count == 8
    np.testing.assert_array_equal(colliders.body_world.numpy(), rigid.body_world.numpy())
    bodies, kinds = rigid.shape_body.numpy(), rigid.shape_type.numpy()
    poses, scales = rigid.shape_transform.numpy(), rigid.shape_scale.numpy()
    for body, boxes in enumerate(machine_boxes(config)):
        shapes = np.flatnonzero((bodies == body) & (kinds == int(newton.GeoType.BOX)))
        assert len(shapes) == len(boxes)
        for shape, (center, half) in zip(shapes, boxes):
            np.testing.assert_allclose(poses[shape, :3], center, atol=1e-6)
            np.testing.assert_allclose(scales[shape], half, atol=1e-6)
        # One closed surface per body, enclosing exactly the volume of its (non-overlapping) boxes.
        vertices, triangles = union_mesh(boxes)
        p0, p1, p2 = [vertices[triangles[:, i]] for i in range(3)]
        volume = np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()/6
        assert volume == pytest.approx(sum(np.prod(2*np.asarray(half)) for _, half in boxes), rel=1e-9)
    # The collider model holds one mesh per body and one static mesh per world.
    assert colliders.shape_count == 2*(4+1)
    assert np.all(colliders.shape_type.numpy() == int(newton.GeoType.MESH))


def test_soil_fills_the_site_wall_to_wall_on_a_closed_tray():
    from newton_demo.earth_hole.scene import site_walls, soil_points, union_mesh
    config = soil_config()
    site = config["site"]
    (x0, x1), (y0, y1) = site["bounds_xy_m"]
    points, mass, spacing = soil_points(config)
    volume = (x1-x0)*(y1-y0)*site["bed_height_m"]
    assert len(points)*mass == pytest.approx(site["bulk_density_kg_m3"]*volume, rel=1e-9)
    low, high = points.min(axis=0), points.max(axis=0)
    # No gap wider than one particle spacing between the cloud and the tray faces.
    assert np.all(low-[x0, y0, site["floor_z_m"]] >= 0) and np.all(low-[x0, y0, site["floor_z_m"]] <= spacing)
    assert np.all([x1, y1, site["floor_z_m"]+site["bed_height_m"]]-high >= 0)
    assert np.all([x1, y1, site["floor_z_m"]+site["bed_height_m"]]-high <= spacing)
    # The tray is one closed solid: its surface encloses walls plus slab, and no soil point is inside it.
    boxes = site_walls(config)
    vertices, triangles = union_mesh(boxes)
    p0, p1, p2 = [vertices[triangles[:, i]] for i in range(3)]
    thick, height = site["wall_thickness_m"], site["wall_height_m"]
    outer = (x1-x0+2*thick)*(y1-y0+2*thick)
    expected = outer*thick+(outer-(x1-x0)*(y1-y0))*height
    assert np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()/6 == pytest.approx(expected, rel=1e-9)
    inside = np.any([np.all(np.abs(points-np.asarray(c)) < np.asarray(h), axis=1) for c, h in boxes], axis=0)
    assert not inside.any()


def test_soil_cycle_gpu_run_carries_soil_to_the_spoil_zone_without_resetting_it(tmp_path):
    """One scoop, swing, dump and return at 8 particles per cell: the load is dug, carried and released."""
    from newton_demo.common import initialize
    from newton_demo.earth_hole.simulate import simulate_soil
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for Newton implicit MPM")
    config = soil_config(particle_spacing_m=.02)
    result = simulate_soil(config, tmp_path)
    row, = result["cycles"]
    hole, checks, motion_metrics = row["hole"], row["soil_checks"], row["motion"]
    assert row["valid_physics"] and row["feasible"], (checks["invalid_reasons"], motion_metrics["failure_reasons"])
    assert all(entry["arrived"] for entry in motion_metrics["arrival"])
    assert checks["closed_wall_passage_mass_kg"] == 0 and checks["below_floor_mass_kg"] == 0 and checks["settled"]
    # The soil that reached the spoil zone was dug out of the excavation: nothing was created, lost or left in the bucket.
    assert hole["spoil_net_gain_kg"] > 1. and hole["required_origin_delivered_to_spoil_kg"] > .5
    assert hole["excavation_net_loss_kg"] >= hole["spoil_net_gain_kg"]
    assert hole["bucket_mass_kg"] == 0 and hole["escaped_mass_kg"] == 0 and hole["airborne_mass_kg"] == 0
    assert abs(hole["ledger_residual_kg"]) < 1e-6
    with np.load(tmp_path/"scoop/trajectory.npz") as data:
        assert data["particles"].shape[1] == len(data["initial_particles"]) == result["particles_per_world"]
        steps = data["particle_snapshot_steps"].astype(np.int32)
        final = data["particle_snapshot_origin"]+float(data["particle_snapshot_step_m"])*steps[-1]
        np.testing.assert_allclose(final, data["particles"][0], atol=1e-4)
        # Each snapshot carries the time of the body pose it was taken with.
        times = data["particle_snapshot_times"]
        stride = round(times[1]/config["simulation"]["coupling_dt_s"])
        assert len(times) == len(steps) and np.allclose(times, data["body_times"][::stride][:len(times)])
        # No particle jumps: the largest move between two snapshots (1/15 s) is a fall from the dump height.
        jump = float(data["particle_snapshot_step_m"])*np.abs(np.diff(steps, axis=0)).max()
        assert jump < .3


def test_replay_draws_a_carried_load_and_the_ground_under_it():
    from newton_demo.earth_hole.recording import surface_shell
    spacing = .01
    axis = np.arange(0., .2, spacing)
    x, y, z = np.meshgrid(axis, axis, np.arange(0., .1, spacing), indexing="ij")
    ground = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    small = np.arange(0., .04, spacing)
    a, b, c = np.meshgrid(small+.08, small+.08, small+.3, indexing="ij")
    load = np.column_stack([a.ravel(), b.ravel(), c.ravel()])       # 0.2 m above the ground
    points = np.vstack([ground, load])
    keep = np.zeros(len(points), dtype=bool)
    keep[surface_shell(points, spacing)] = True
    assert keep[len(ground):].all()
    top = np.isclose(ground[:, 2], .09)
    assert keep[:len(ground)][top].all()
    # Deep ground is culled, and the ground under the load is culled no deeper than elsewhere.
    assert not keep[:len(ground)][ground[:, 2] < .05].any()


def test_record_episode_joins_every_saved_cycle_in_order(tmp_path, monkeypatch):
    """Cycle videos are joined by stream copy; the joined file must decode to the sum of the parts' frames."""
    import json
    import subprocess
    import imageio_ffmpeg
    from newton_demo.earth_hole import recording
    for name in ("cycle_02", "cycle_01", "cycle_03"):
        (tmp_path/name).mkdir()
        (tmp_path/name/"trajectory.npz").write_bytes(b"")
    (tmp_path/"cycle_04").mkdir()                                      # no trajectory: skipped
    rendered = []

    def replay(cycle, output, record, camera):
        output.mkdir(parents=True)
        frames = 3+int(cycle.name[-1])
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"testsrc=size=64x48:rate=15:duration={frames/15}", "-pix_fmt", "yuv420p",
                        str(output/"newton_machine.mp4")], check=True)
        rendered.append(cycle.name)
        part = {"frames": frames}
        (output/"recording.json").write_text(json.dumps(part))
        return part

    monkeypatch.setattr(recording, "replay", replay)
    result = recording.record_episode(tmp_path)
    assert result["cycles"] == rendered == ["cycle_01", "cycle_02", "cycle_03"]
    assert result["frames"] == result["decoded_frames"] == 4+5+6
    again = recording.record_episode(tmp_path)                          # a finished part is read, not rendered again
    assert rendered == ["cycle_01", "cycle_02", "cycle_03"] and again["video_sha256"] == result["video_sha256"]


def test_artifact_check_finds_missing_paths_short_videos_and_unreproduced_episodes(tmp_path):
    """Every cited path must exist, every cited video must decode to the frames its record names, and a
    re-execution's video must come from a re-execution that reproduced its episode."""
    import json
    import subprocess
    import imageio_ffmpeg
    from newton_demo.earth_hole.artifacts import check_artifacts
    run = tmp_path/"results/earth_hole/a"
    for clip in (run/"video", tmp_path/"results/earth_hole/b"):
        clip.mkdir(parents=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc=size=64x48:rate=15:duration=0.4", "-pix_fmt", "yuv420p", str(clip/"episode.mp4")], check=True)
    (run/"video/episode_recording.json").write_text(json.dumps({"frames": 6}))
    reexecution = {"override": None, "final_hole_absolute_difference": {"missing_volume_m3": 2e-19, "spoil_net_gain_kg": 0.}}
    (run/"reexecution.json").write_text(json.dumps(reexecution))
    (run/"x.png").write_bytes(b"")
    document = tmp_path/"report.md"
    document.write_text("`results/earth_hole/a/{x,y}.png`, `results/earth_hole/a/*.npz`, `results/earth_hole/a/video/*.mp4`, "
                        "`results/earth_hole/<method>/z.png`")
    result = check_artifacts(document, tmp_path/"out", root=tmp_path)
    assert result["missing_patterns"] == ["results/earth_hole/a/*.npz", "results/earth_hole/a/y.png"] and not result["passed"]
    assert result["videos"] == [{"video": "results/earth_hole/a/video/episode.mp4", "frames_recorded": 6, "frames_decoded": 6,
                                 "whole": True, "reexecution_largest_difference": 2e-19, "reproduces_episode": True}]
    document.write_text("`results/earth_hole/a/x.png` and `results/earth_hole/a/video/episode.mp4`")
    assert check_artifacts(document, tmp_path/"out", root=tmp_path)["passed"]
    (run/"video/episode_recording.json").write_text(json.dumps({"frames": 7}))      # a shortened video
    reexecution["final_hole_absolute_difference"]["missing_volume_m3"] = 1e-6       # and a re-execution that diverged
    (run/"reexecution.json").write_text(json.dumps(reexecution))
    result = check_artifacts(document, tmp_path/"out", root=tmp_path)
    assert result["checks"] == {"cited_paths_exist": True, "cited_videos_decode_whole": False,
                                "recorded_videos_reproduce_episodes": False}
    document.write_text("`results/earth_hole/b/episode.mp4`")                     # no record of its frames
    assert check_artifacts(document, tmp_path/"out", root=tmp_path)["videos"][0]["whole"] is False
