from collections import Counter
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from newton_demo.common import ROOT
from newton_demo.earth_articulated.scene import bucket_boxes
from newton_demo.earth_hole import dig, machine, motion
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.lip_pilot import (
    LIPS, STROKES, adoption_decision, lip_pilot, reference_cut_geometry, stroke_config, wedge_samples,
)
from newton_demo.earth_hole.metrics import make_grid
from newton_demo.earth_hole.recording import target_overlays
from newton_demo.earth_hole.scene import bevel_bucket_mesh, collider_model, machine_boxes, union_mesh

CONFIG = ROOT/"configs/earth_hole_v2/lip_pilot.json"


def variants():
    configs = {name: load_config(CONFIG) for name in LIPS}
    for name, bevel in LIPS.items():
        if bevel is not None:
            configs[name]["excavator"]["lip_bevel"] = dict(bevel)
    return configs


def volume(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum()/6


@pytest.mark.parametrize("name", ["chamfer", "wedge"])
def test_bevel_mesh_is_closed_oriented_and_has_the_analytic_volume_change(name):
    configs = variants()
    blunt, bevel = configs["blunt"], configs[name]
    original, faces = union_mesh(machine_boxes(blunt)[3])
    np.testing.assert_array_equal(bevel_bucket_mesh(original, blunt), original)
    changed = bevel_bucket_mesh(original, bevel)
    edges = Counter((int(a), int(b)) for face in faces for a, b in zip(face, np.roll(face, -1)))
    assert len(changed) == 52 and len(faces) == 100 and len(edges)//2 == 150
    assert all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
    normals = np.cross(changed[faces[:, 1]]-changed[faces[:, 0]], changed[faces[:, 2]]-changed[faces[:, 0]])
    assert (np.linalg.norm(normals, axis=1) > 0).all()
    length, width, height = blunt["excavator"]["bucket_size_m"]
    thick = blunt["excavator"]["wall_thickness_m"]
    extension, edge = LIPS[name]["length_m"], LIPS[name]["edge_height_m"]
    # Replace the old rectangular overhang with a trapezoid of the same width.
    analytic = (width+2*thick)*((extension+thick/2)*(thick+edge)/2-thick*thick/2)
    assert volume(original, faces) > 0
    assert volume(changed, faces)-volume(original, faces) == pytest.approx(analytic, abs=1e-12)
    assert (analytic < 0) == (name == "chamfer")
    front = np.isclose(original[:, 0]+length, -thick/2)
    np.testing.assert_array_equal(changed[~front], original[~front])
    np.testing.assert_allclose(changed[front, 0]+length, -thick/2-extension)
    top = front & np.isclose(original[:, 2]+height, 0.)
    np.testing.assert_allclose(changed[top, 2]+height, -thick+edge)
    np.testing.assert_allclose(changed[front & ~top, 2]+height, -thick)
    assert bucket_boxes(blunt) == bucket_boxes(bevel)
    for a, b in zip(machine.mass_properties(blunt), machine.mass_properties(bevel)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", ["chamfer", "wedge"])
def test_mpm_collider_model_changes_only_the_enabled_bucket_mesh(name):
    configs = variants()
    blunt, bevel = configs["blunt"], configs[name]
    boxes = machine_boxes(blunt)
    statics = [([0., 0., -.1], [1., 1., .1])]
    legacy, off, on = [collider_model(boxes, statics, .4, 1, "cpu", bucket_config=cfg)
                       for cfg in (None, blunt, bevel)]
    for body, (old, plain, changed) in enumerate(zip(legacy.shape_source, off.shape_source, on.shape_source)):
        np.testing.assert_array_equal(plain.vertices, old.vertices)
        np.testing.assert_array_equal(plain.indices, old.indices)
        np.testing.assert_array_equal(changed.indices, old.indices)
        if body == 3:
            vertices, _ = union_mesh(boxes[3])
            np.testing.assert_array_equal(changed.vertices, bevel_bucket_mesh(vertices, bevel).astype(np.float32))
        else:
            np.testing.assert_array_equal(changed.vertices, old.vertices)


def test_chamfer_keeps_blunt_outline_and_wedge_extends_floor_clearance():
    configs = variants()
    blunt, chamfer, wedge = configs.values()
    np.testing.assert_array_equal(machine.bucket_corners(blunt), machine.bucket_corners(chamfer))
    corners = machine.bucket_corners(wedge)
    tip = -.025/2-LIPS["wedge"]["length_m"]
    assert corners[:, 0].min() == pytest.approx(tip)
    pose = [1.04, .32, -.5, 0.]
    from newton_demo.earth_articulated.kinematics import rotate_y
    tip_world = rotate_y([tip, 0., -.025], pose[2])+[pose[0]-.8, 0., pose[1]]
    assert machine.bucket_world_corners(pose, wedge)[..., 2].min() == pytest.approx(tip_world[2])
    low0, low1 = [machine.bucket_world_corners(pose, cfg)[..., 2].min() for cfg in (blunt, wedge)]
    assert low1 < low0
    hold = [{"name": "hold", "duration_s": .5, "points": [pose, pose]}]
    for cfg in configs.values():
        cfg["site"]["floor_z_m"] = (low0+low1)/2-cfg["motion"]["minimum_floor_clearance_m"]
    motion.build(hold, blunt)
    motion.build(hold, chamfer)
    with pytest.raises(AssertionError, match="floor"):
        motion.build(hold, wedge)


def test_every_lip_and_stroke_has_identical_references_above_the_cylinder_bottom():
    configs = variants()
    surface = .2546
    assert STROKES[0] == (0., .075)
    assert set(STROKES) == {(yaw, depth) for yaw in (0., .3) for depth in (.03, .045, .06, .075)}
    for yaw, depth in STROKES:
        action = {"yaw_rad": yaw, "end_radius_m": .81, "run_m": .23, "bottom_z_m": surface-depth}
        phases = [dig.cycle_without_dump(cfg, action, surface) for cfg in configs.values()]
        assert phases[0] == phases[1] == phases[2]
        refs = [motion.build(phase, cfg) for phase, cfg in zip(phases, configs.values())]
        geometries = []
        for ref, cfg in zip(refs, configs.values()):
            for key in ("times", "pose", "q", "qd", "velocity", "acceleration"):
                np.testing.assert_array_equal(refs[0][key], ref[key])
            bottom = surface-cfg["target"]["depth_m"]
            assert bottom > make_grid(cfg)["lo"][2]
            assert np.all(machine.bucket_world_corners(ref["pose"], cfg)[..., 2] > bottom)
            geometry = reference_cut_geometry(ref, cfg, surface)
            assert geometry["deepest_outline_reach_below_surface_m"] < cfg["target"]["depth_m"]
            # At the end of the level run the lowest outline point is the front bottom.
            end = ref["pose"][ref["deadline_steps"][1]]
            extension = cfg["excavator"].get("lip_bevel", {}).get("length_m", 0.)
            expected_radius = end[0]+(-.0125-extension)*np.cos(end[2])-.025*np.sin(end[2])
            assert geometry["lowest_outline_radius_at_level_end_m"] == pytest.approx(expected_radius)
            geometries.append(geometry)
        assert geometries[0] == geometries[1]
        assert geometries[2]["deepest_outline_reach_below_surface_m"] > geometries[0]["deepest_outline_reach_below_surface_m"]
        assert geometries[2]["lowest_outline_radius_at_level_end_m"] < geometries[0]["lowest_outline_radius_at_level_end_m"]


def table(rim=10., load=10.):
    return [dict(rim_soil_mass_kg=rim, bucket_load_kg=load, feasible=True, valid_physics=True) for _ in STROKES]


def run_table(rim=10., load=10., mass=0., peak=10., control_mass=0.):
    return {"rows": table(rim, load), "solid": {"gated_crossing_mass_kg": mass, "peak_cavity_mass_kg": peak},
            "bevel_region_controls": {"chamfer": {"gated_crossing_mass_kg": control_mass, "peak_cavity_mass_kg": peak}}}


@pytest.mark.parametrize("rim,load,valid,gate,adopt", [
    (7., 9.1, True, True, True), (7.1, 10., True, True, False),
    (6., 9., True, True, False), (6., 10., False, True, False), (6., 10., True, False, False),
])
def test_chamfer_adoption_rule_and_wedge_is_left_to_the_user(rim, load, valid, gate, adopt):
    blunt, chamfer, wedge = run_table(), run_table(rim, load, 0. if gate else .2), run_table(5., 12., .2)
    chamfer["rows"][-1]["valid_physics"] = valid
    result = adoption_decision(blunt, chamfer, wedge)
    assert result["adopt_bevel"] is adopt
    assert result["adopted_lip"] == ("chamfer" if adopt else "blunt")
    assert result["wedge_meets_ratios"] and result["wedge_needs_user_decision"]
    assert not result["wedge_solid_crossing_passed"]
    assert result["means"]["chamfer"]["mean_rim_share_of_displaced_soil"] == pytest.approx(rim/(rim+load))
    blunt["rows"][-1]["feasible"] = False
    assert not adoption_decision(blunt, chamfer, wedge)["adopt_bevel"]


def test_adoption_requires_complete_chamfer_table_and_means_average_stroke_shares():
    blunt, chamfer, wedge = run_table(), run_table(6., 10.), run_table(8., 12.)
    assert not adoption_decision(blunt, {**chamfer, "rows": chamfer["rows"][:-1]}, wedge)["adopt_bevel"]
    chamfer["rows"][0].update(rim_soil_mass_kg=1., bucket_load_kg=1.)
    result = adoption_decision(blunt, chamfer, wedge)
    assert result["means"]["chamfer"]["mean_rim_share_of_displaced_soil"] == pytest.approx((.5+7*6/16)/8)
    assert not result["wedge_meets_ratios"]
    assert result["adopted_lip"] == "blunt"  # mean load is below 90% of blunt


@pytest.mark.parametrize("mass,control,tip_mass,tip_control,passed", [
    (.4, .4, 4., 1., True), (.2, .4, .5, 1., True), (.61, .4, 0., 0., False),
    (None, .4, 4., 1., False), (.4, None, 4., 1., False),
    (.4, .4, None, 1., True), (.4, .4, 4., None, True),
])
def test_chamfer_crossing_gates_excess_and_requires_both_readings(mass, control, tip_mass, tip_control, passed):
    blunt = run_table(peak=10., control_mass=control)
    chamfer, wedge = run_table(6., 10., mass, peak=20.), run_table(5., 12., .2)
    if tip_mass is not None:
        chamfer["solid"]["tip_pass_mass_kg"] = tip_mass
    if tip_control is not None:
        blunt["bevel_region_controls"]["chamfer"]["tip_pass_mass_kg"] = tip_control
    wedge["solid"]["tip_pass_mass_kg"] = 3.
    if mass is None:
        del chamfer["solid"]["gated_crossing_mass_kg"]
    if control is None:
        del blunt["bevel_region_controls"]["chamfer"]["gated_crossing_mass_kg"]
    result = adoption_decision(blunt, chamfer, wedge)
    assert result["adoption_checks"]["solid_crossing_world_0"] is passed
    assert result["adopt_bevel"] is passed
    crossing = result["comparisons"]["chamfer"]["solid_crossing"]
    assert crossing["absolute_mass_kg"] == mass and crossing["blunt_control_mass_kg"] == control
    assert crossing["limit_mass_kg"] == .2 and crossing["limit_fraction_of_peak_cavity_mass"] == .01
    if mass is not None and control is not None:
        assert crossing["absolute_fraction_of_peak_cavity_mass"] == mass/20.
        assert crossing["blunt_control_fraction_of_peak_cavity_mass"] == control/10.
        assert crossing["excess_mass_kg"] == pytest.approx(mass-control)
        assert crossing["excess_fraction_of_peak_cavity_mass"] == pytest.approx((mass-control)/20.)
    # All chamfer tip-pass fractions use the chamfer peak, including the blunt control.
    tip_excess = tip_mass-tip_control if tip_mass is not None and tip_control is not None else None
    for key, value in (("tip_pass", tip_mass), ("blunt_control_tip_pass", tip_control), ("tip_pass_excess", tip_excess)):
        assert crossing[f"{key}_mass_kg"] == value
        assert crossing[f"{key}_fraction_of_peak_cavity_mass"] == (value/20. if value is not None else None)
    wedge_crossing = result["comparisons"]["wedge"]["solid_crossing"]
    assert wedge_crossing["tip_pass_mass_kg"] == 3.
    assert wedge_crossing["tip_pass_fraction_of_peak_cavity_mass"] == .3
    assert "tip_pass_excess_mass_kg" not in wedge_crossing
    for reading in (crossing, wedge_crossing):
        assert reading["tip_pass_note"] == "Tip passes carry no limit and do not affect adoption."
        assert not any("tip_pass" in key and ("limit" in key or "pass_flag" in key or "passed" in key) for key in reading)
    # Even 3 kg of tip-pass excess leaves adoption unchanged at a 0.2 kg gated limit.
    assert result["adopt_bevel"] is passed
    # A large wedge control cannot cancel the wedge's absolute crossing.
    blunt["bevel_region_controls"]["wedge"] = {"gated_crossing_mass_kg": 10.}
    assert not adoption_decision(blunt, chamfer, wedge)["wedge_solid_crossing_passed"]
    assert result["wedge_needs_user_decision"]


def test_complete_tables_pass_independently_of_adoption_and_cpu_cannot_adopt(monkeypatch, tmp_path):
    from newton_demo.earth_hole import lip_pilot as pilot_module
    config = load_config(CONFIG)
    runs = {"blunt": run_table(), "chamfer": run_table(6., 10., .2), "wedge": run_table(8., 10., .2)}
    calls = []

    def run(config, output, name, reference_surfaces):
        calls.append(name)
        assert config["excavator"].get("lip_bevel") == LIPS[name]
        assert reference_surfaces == (None if name == "blunt" else [.2546]*8)
        return {**deepcopy(runs[name]), "device": config["simulation"]["device"],
                "reference_surface_z_m": [.2546]*8}

    monkeypatch.setattr(pilot_module, "run_lip", run)
    result = lip_pilot(config, tmp_path)
    assert calls == ["blunt", "chamfer", "wedge"]
    assert result["passed"] and not result["adopt_bevel"] and not result["wedge_meets_ratios"]
    runs["wedge"]["rows"][-1]["valid_physics"] = False
    assert not lip_pilot(config, tmp_path)["passed"]
    runs["wedge"]["rows"][-1]["valid_physics"] = True
    runs["chamfer"]["solid"]["gated_crossing_mass_kg"] = 0.
    config["simulation"]["device"] = "cpu"
    result = lip_pilot(config, tmp_path)
    assert not result["passed"] and not result["adopt_bevel"] and result["adopted_lip"] == "blunt"
    assert all(result["adoption_checks"].values()) and result["code_path_test_only"]


def test_rotated_cylinder_has_target_diameter_and_deeper_rim_window():
    config = load_config(CONFIG)
    target = load_config(CONFIG.with_name("target.json"))
    assert config["target"]["footprint"]["size_m"] == target["target"]["footprint"]["size_m"]
    assert config["target"]["depth_m"] == .20
    assert target["target"]["depth_m"] == .10
    assert config["tolerances"]["cylinder_fill_fraction"] == target["tolerances"]["cylinder_fill_fraction"]
    axis = np.asarray(config["excavator"]["swing_axis_xy_m"])
    for yaw, _ in STROKES:
        shifted = stroke_config(config, yaw)
        centre = np.asarray(shifted["target"]["footprint"]["center_xy_m"])
        np.testing.assert_allclose(centre-axis, .9*np.array([np.cos(yaw), np.sin(yaw)]), atol=1e-12)
        assert .81 <= np.linalg.norm(centre-axis) <= .81+.23
    assert config["target"]["footprint"]["center_xy_m"] == [.1, 0.]


def test_replay_target_overlays_on_small_bed_at_first_study_surface():
    config = load_config(CONFIG)
    spacing, surface = .02, .2546
    centre = np.array(config["target"]["footprint"]["center_xy_m"])
    xy = (np.arange(20)+.5)*spacing-.2
    z = (np.arange(13)+.5)*spacing + surface-.26
    bed = np.stack(np.meshgrid(centre[0]+xy, centre[1]+xy, z, indexing="ij"), axis=-1).reshape(-1, 3)
    mass = spacing**3*config["site"]["bulk_density_kg_m3"]
    overlays = target_overlays(config, bed, mass)
    assert [item[0] for item in overlays] == ["/target_bottom", "/target_allowed_top", "/target_spoil_zone"]
    np.testing.assert_allclose(overlays[0][1][:, 2], surface-.20+.004, atol=1e-10)


@pytest.mark.parametrize("name", ["chamfer", "wedge"])
def test_sampled_crossing_distinguishes_resting_tip_passes_and_solid_crossings(name):
    config = variants()[name]
    length, _, height = config["excavator"]["bucket_size_m"]
    tip = -.0125-LIPS[name]["length_m"]
    slope = (.025-.005)/(-tip)

    def point(distance, side):
        x = tip+distance
        top = -.020+slope*distance
        return [x, 0., {"above": top+.005, "inside": top-.001, "below": -.030}[side]]

    near, rear = .0005, .008
    above, inside, below = [point(near, side) for side in ("above", "inside", "below")]
    top, shallow, bottom = [point(rear, side) for side in ("above", "inside", "below")]
    # Particles: shallow tip slide, resting on top, deep interior with near-tip
    # endpoints, direct crossing behind tip, sampled exit round tip, reverse
    # crossing behind tip, one endpoint behind tip, and depth between the old
    # 2.5 mm threshold and the new 6.25 mm threshold.
    deep = [-.0005, 0., -.016]
    mid = [tip+rear, 0., (-.020+slope*rear-.025)/2]
    paths = [
        [above, inside, below, below],
        [top, shallow, shallow, top],
        [above, deep, below, below],
        [top, top, bottom, top],
        [top, [tip-.01, 0., -.010], bottom, bottom],
        [bottom, shallow, top, top],
        [top, inside, below, below],
        [above, mid, below, below],
    ]
    local = np.array(paths).transpose(1, 0, 2)
    pose = np.r_[[.2, .3, .7], Rotation.from_euler("zy", [.3, -.5]).as_quat()]
    points = machine.transform_points(pose, local-[length, 0., height]).astype(np.float32)

    def record(snapshots):
        poses = np.zeros((40, 2, 4, 7))
        poses[..., :3] = [5., 6., 7.]
        poses[..., 6] = 1.
        poses[:, 0, 3] = pose
        return {"particle_snapshots": snapshots, "particle_snapshot_times": np.arange(len(snapshots))*.065,
                "body_poses": poses, "particle_mass": .1}

    track = {}
    result = wedge_samples(record(points), config, track)
    assert result["gated_crossing_mass_kg"] == pytest.approx(.3)
    assert result["tip_pass_mass_kg"] == pytest.approx(.3)
    assert result["deepest_particle_centre_inside_solid_mm"] > 6.25
    np.testing.assert_array_equal(track["crossed"], [False, False, True, True, False, True, False, False])
    np.testing.assert_array_equal(track["tip_passed"], [True, False, False, False, False, False, True, True])
    split_track = {}
    first = wedge_samples(record(points[:2]), config, split_track)
    assert first["gated_crossing_mass_kg"] == 0
    second = wedge_samples(record(points[2:]), config, split_track)
    assert second["gated_crossing_mass_kg"] == pytest.approx(.3)  # across a record boundary
    assert second["tip_pass_mass_kg"] == pytest.approx(.3)
    np.testing.assert_array_equal(split_track["crossed"], track["crossed"])
    removed = np.array([False, False, True, False, False, False, False, False])
    excluded = wedge_samples(record(points), config, removed=removed)
    assert excluded["gated_crossing_mass_kg"] == pytest.approx(.2)
    assert result["sample_interval_s"] == .065 and result["sample_count"] == 4


def test_chamfer_side_face_margin_applies_to_both_endpoints_and_sloped_top():
    config = variants()["chamfer"]
    length, width, height = config["excavator"]["bucket_size_m"]
    side = width/2+config["excavator"]["wall_thickness_m"]
    # x is 8 mm behind the tip. z=-3 mm is above the chamfer top (-7.2 mm),
    # but below the blunt top. Reading the blunt top would miss these crossings.
    margins = [(.007, .007), (.006, .007), (.007, .006), (.007, .007), (.006, .007)]
    paths = [[[-.0045, sign*(side-a), -.003], [-.0045, sign*(side-b), -.030]]
             for sign, (a, b) in zip([1., 1., 1., -1., -1.], margins)]
    points = np.array(paths).transpose(1, 0, 2)-[length, 0., height]
    poses = np.tile([0., 0., 0., 0., 0., 0., 1.], (14, 1, 4, 1))
    track = {}
    result = wedge_samples({"particle_snapshots": points, "particle_snapshot_times": [0., .065],
                            "body_poses": poses, "particle_mass": .1}, config, track)
    assert result["maximum_mass_inside_solid_kg"] == 0.
    np.testing.assert_array_equal(track["crossed"], [True, False, False, True, False])
    assert result["gated_crossing_mass_kg"] == pytest.approx(.2)


def test_completed_lip_table_survives_exception_in_later_lip(monkeypatch, tmp_path):
    from newton_demo.earth_hole import lip_pilot as pilot_module
    blunt = {"rows": table(), "device": "cpu", "reference_surface_z_m": [.2546]*8}

    def run(config, output, name, reference_surfaces):
        if name == "blunt":
            return blunt
        assert json.loads((tmp_path/"lip_pilot_blunt.json").read_text()) == blunt
        raise RuntimeError("later lip failed")

    monkeypatch.setattr(pilot_module, "run_lip", run)
    with pytest.raises(RuntimeError, match="later lip failed"):
        lip_pilot(load_config(CONFIG), tmp_path)
    assert json.loads((tmp_path/"lip_pilot_blunt.json").read_text()) == blunt


def test_lip_pilot_gpu_run_passes_at_8_particles_per_cell(tmp_path):
    from newton_demo.common import initialize
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for Newton implicit MPM")
    config = load_config(CONFIG, {"simulation": {"particle_spacing_m": .02}})
    result = lip_pilot(config, tmp_path)
    assert result["passed"], (result["checks"], {name: run["rows"] for name, run in result["runs"].items()})
    assert list(result["runs"]) == ["blunt", "chamfer", "wedge"]
    reference = None
    for name, run in result["runs"].items():
        assert len(run["rows"]) == 8
        assert len(list((tmp_path/name).glob("cycle_*/trajectory.npz"))) == 4
        with np.load(tmp_path/name/"settled_bed.npz") as data:
            assert data["initial_particles"].shape == (8, run["particles_per_world"], 3)
        with np.load(tmp_path/name/"cycle_01_dig/trajectory.npz") as data:
            if reference is None:
                reference = data["reference_pose"].copy()
            np.testing.assert_array_equal(data["reference_pose"], reference)
        assert run["rows"][0]["lip_depth_m"] == .075
        assert run["rows"][0]["rim_window_depth_m"] == .20
        assert "rim_window_fill_fraction" in run["rows"][0]
        assert json.loads((tmp_path/f"lip_pilot_{name}.json").read_text()) == run
        if name == "blunt":
            assert set(run["bevel_region_controls"]) == {"chamfer", "wedge"}
            assert all(len(control["steps"]) == 4 for control in run["bevel_region_controls"].values())
            for control in run["bevel_region_controls"].values():
                assert "passed" not in control and "maximum_gated_crossing_mass_kg" not in control
        if name != "blunt":
            solid = run["solid"]
            assert solid["sample_count"] > 100 and solid["world"] == 0
            crossing = result["comparisons"][name]["solid_crossing"]
            assert crossing["limit_mass_kg"] == pytest.approx(.01*solid["peak_cavity_mass_kg"])
            assert crossing["absolute_mass_kg"] == solid["gated_crossing_mass_kg"]
    assert result["adopted_lip"] == ("chamfer" if result["adopt_bevel"] else "blunt")
    assert result["wedge_needs_user_decision"]
