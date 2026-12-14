"""Native Newton recordings of saved runs of the four-joint machine.

A replay sets the saved body poses and soil particles frame by frame. It runs
no physics and does not resample states between saved coupling steps.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import warp as wp

from newton_demo.common import initialize, write_json
from newton_demo.earth_articulated.deliver import decoded_frames
from .machine import inverse, world_point
from .scene import make_machine


def surface_shell(points, spacing, deep=10, gap=2.):
    """Indices of the soil particles that can be seen from outside the soil.

    The cloud is cut into columns two spacings wide, which hold four particles per layer in a
    settled bed. Within a column, a vertical gap wider than `gap` spacings splits it into stacks;
    every stack above the lowest one (soil in the bucket or falling) is drawn. The limit of the
    ground stack is the height of its tenth particle from the top (2.5 layers), so a few loose
    particles above dug ground do not hide it. A ground particle is kept when it lies at or above
    the lowest limit among its own column and the eight around it, so the faces of a hole stay
    closed. Deeper ground particles are hidden by these and are not drawn.
    """
    index = np.floor((points[:, :2]-points[:, :2].min(axis=0))/(2*spacing)).astype(int)+1
    shape = index.max(axis=0)+2
    column = index[:, 0]*shape[1]+index[:, 1]
    order = np.lexsort((points[:, 2], column))                      # each column bottom to top
    z, sorted_column = points[order, 2], column[order]
    starts = np.r_[True, sorted_column[1:] != sorted_column[:-1]]
    split = ~starts & (np.diff(z, prepend=z[0]) > gap*spacing)
    ground = np.cumsum(starts | split)                               # one id per stack
    ground = ground == np.maximum.accumulate(np.where(starts, ground, 0))   # still in the first stack of the column
    keep = np.zeros(len(points), dtype=bool)
    keep[order[~ground]] = True                                       # stacks above a gap
    # Rank ground particles from the top of their ground stack and take the tenth.
    g_order, g_column, g_z = order[ground], sorted_column[ground], z[ground]
    last = np.r_[g_column[1:] != g_column[:-1], True]
    top_position = np.flatnonzero(last)                              # index of each column's top ground particle
    first_position = np.r_[0, top_position[:-1]+1]
    limit_position = np.maximum(top_position-(deep-1), first_position)
    limit = np.full(shape[0]*shape[1], np.inf)                       # empty columns never lower a neighbour's limit
    limit[g_column[top_position]] = g_z[limit_position]
    limit = limit.reshape(shape)
    low = np.min([np.roll(limit, (i, j), axis=(0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
    g_index = index[g_order]
    keep[g_order[g_z >= low[g_index[:, 0], g_index[:, 1]]]] = True
    return np.flatnonzero(keep)


def outline(footprint, offset=0., count=128):
    """Closed boundary of {footprint_distance == offset} in xy: bisection along rays from the centre."""
    from .target import footprint_distance
    centre = np.asarray(footprint["center_xy_m"], dtype=float)
    angles = np.linspace(0, 2*np.pi, count+1)
    rays = np.stack([np.cos(angles), np.sin(angles)], 1)
    low, high = np.zeros(len(rays)), np.full(len(rays), 2.)
    for _ in range(40):
        middle = (low+high)/2
        inside = footprint_distance(centre+rays*middle[:, None], footprint) < offset
        low, high = np.where(inside, middle, low), np.where(inside, high, middle)
    return centre+rays*low[:, None]


def target_overlays(config, initial=None, particle_mass=None):
    """Target outlines for a replay: (name, points, colour). Drawn as lines, never as soil. With the settled
    bed's particles the target sits where the metric puts it (depth below the measured surface)."""
    from .target import make_target
    if config["target"]["spoil"] is None:
        surface = config["site"]["floor_z_m"]+config["site"]["bed_height_m"]
        if initial is not None:
            from .metrics import cylinder_fill
            surface = cylinder_fill(initial, initial, np.full(len(initial), float(particle_mass)), config)[0]["target"]["surface_z_m"]
        bottom = surface-config["target"]["depth_m"]
        assert bottom >= config["site"]["floor_z_m"]
        xy = outline(config["target"]["footprint"])
        return [(name, np.c_[xy, np.full(len(xy), z+.004)], color) for name, z, color in
                [("/target_bottom", bottom, (.2, .85, .3)), ("/target_top", surface, (.95, .85, .15))]]
    if initial is None:
        target = make_target(config, config["site"]["floor_z_m"]+config["site"]["bed_height_m"])
    else:
        from .metrics import evaluate_hole
        masses = np.full(len(initial), float(particle_mass))
        target = evaluate_hole(initial, initial, masses, config)[0]["target"]
    lift = .004
    with_z = lambda xy, z: np.c_[xy, np.full(len(xy), z)]
    return [("/target_bottom", with_z(outline(target["footprint"]), target["bottom_z_m"]+lift), (.2, .85, .3)),
            ("/target_allowed_top", with_z(outline(target["footprint"], target["top_margin_m"]), target["surface_z_m"]+lift), (.95, .85, .15)),
            ("/target_spoil_zone", with_z(outline(target["spoil"]), target["surface_z_m"]+lift), (.7, .4, .95))]


def replay(run, output=None, record=True, camera=None):
    """Render `trajectory.npz` of a run with Newton ViewerGL and encode an MP4."""
    run = Path(run)
    output = Path(output or run/"recording")
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((run/"config.json").read_text())
    with np.load(run/"trajectory.npz") as archive:
        data = {name: archive[name] for name in archive.files}
    config["simulation"].update(world_count=1, device="cpu")
    settings = config["visualization"]
    if camera:
        settings = {**settings, **camera}
    dt = config["simulation"]["coupling_dt_s"]
    # Soil runs are drawn at the cadence their particle snapshots were saved at.
    stride = max(1, round(1/settings["particle_fps" if "particle_snapshot_steps" in data else "fps"]/dt))
    fps = 1/(stride*dt)
    import pyglet
    headless = not bool(os.environ.get("DISPLAY"))
    if headless:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        pyglet.options["headless"] = True
        # EGL device numbers differ between machines; EARTH_HOLE_EGL_DEVICE picks one without editing saved configs.
        pyglet.options["headless_device"] = int(os.environ.get("EARTH_HOLE_EGL_DEVICE", settings["egl_device"]))
    from newton.viewer import ViewerGL
    from PIL import Image, ImageDraw, ImageFont
    import imageio_ffmpeg
    device = initialize("cpu")
    statics = [tuple(box) for box in data["statics"]] if "statics" in data else ()
    with wp.ScopedDevice(device):
        model = make_machine(config, inverse(config["motion"]["park_pose"], config)[0], device, statics)
        state = model.state()
        viewer = ViewerGL(width=settings["width"], height=settings["height"], headless=headless,
                          enable_cuda_interop=ViewerGL.CudaInterop.NONE)
        renderer = viewer.renderer.gl.gl_info.get_renderer()
        viewer.set_model(model)
        viewer.show_particles = True
        viewer.set_camera(pos=wp.vec3(*settings["camera_position"]), pitch=-15., yaw=140.)
        viewer.camera.look_at(wp.vec3(*settings["camera_target"]))
        reference = world_point(data["reference_pose"][:, 0], config)
        reference = reference[::max(1, len(reference)//400)]
        lip = data["lip_path"][:, 0]
        overlays = [] if "soil" not in config else target_overlays(config, data.get("initial_particles"), data.get("particle_mass"))
        font = ImageFont.load_default(size=18)
        encoder, frames = None, 0

        def lines(name, points, color, width):
            viewer.log_lines(name, wp.array(points[:-1], dtype=wp.vec3, device=device),
                wp.array(points[1:], dtype=wp.vec3, device=device),
                colors=wp.array(np.tile(color, (len(points)-1, 1)), dtype=wp.vec3, device=device), width=width)

        for index in range(0, len(data["body_times"]), stride):
            time = float(data["body_times"][index])
            state.body_q.assign(data["body_poses"][index, 0])
            viewer.begin_frame(time)
            viewer.log_state(state)
            if "particle_snapshot_steps" in data:
                cloud = data["particle_snapshot_origin"]+float(data["particle_snapshot_step_m"])*data["particle_snapshot_steps"][index//stride]
                points = wp.array(cloud[surface_shell(cloud, config["simulation"]["particle_spacing_m"])], dtype=wp.vec3, device=device)
                viewer.log_points("/soil", points, radii=float(data["particle_radius"]),
                    colors=wp.full(len(points), wp.vec3(.63, .43, .21), dtype=wp.vec3, device=device))
            lines("/desired_path", reference, (.1, .9, .95), .005)
            for name, points, color in overlays:
                lines(name, points, color, .004)
            if index > 0:
                lines("/actual_path", lip[:index+1], (1., .3, .08), .007)
            viewer.end_frame()
            if record:
                image = Image.fromarray(viewer.get_frame().numpy()).convert("RGB")
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, settings["width"], 84 if overlays else 58), fill=(18, 23, 30))
                phase = data["phase_names"][data["phase"][min(round(time/config["simulation"]["control_dt_s"]), len(data["phase"])-1)]]
                key = "" if overlays else " | cyan: reference lip path, orange: actual"
                draw.text((12, 8), f"Newton ViewerGL replay of saved states{key} | {data['label']}", font=font, fill="white")
                if overlays:
                    draw.text((12, 56), "lines: cyan reference lip path, orange actual | target outlines: green bottom, yellow allowed top, "
                              "violet spoil zone", font=font, fill=(200, 200, 200))
                draw.text((12, 32), f"t={time:5.2f} s | phase: {phase} | estimated pump energy so far "
                          f"{data['cumulative_pump_energy_j'][min(index, len(data['cumulative_pump_energy_j'])-1)]:.0f} J",
                          font=font, fill=(220, 220, 220))
                if encoder is None:
                    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
                               "-s", f"{settings['width']}x{settings['height']}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
                               "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", str(output/"newton_machine.mp4")]
                    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
                encoder.stdin.write(np.asarray(image).tobytes())
                if frames % max(1, round(2*fps)) == 0:
                    image.save(output/f"frame_{frames:04d}.png")
            frames += 1
        viewer.close()
    result = {"viewer": "Newton ViewerGL", "renderer": renderer, "frames": frames, "fps": fps, "headless": headless,
              "trajectory": str((run/"trajectory.npz").resolve()),
              "trajectory_sha256": hashlib.sha256((run/"trajectory.npz").read_bytes()).hexdigest(),
              "note": "Saved body poses and particles replayed; no new physics and no resampling of states."
                      + (" Particle snapshots were saved rounded to 0.1 mm. Ground particles with ten or more ground particles above them, in their own column two spacings wide and in every column around it, are hidden by others and not drawn; soil above a gap of two spacings (in the bucket or falling) is always drawn." if "particle_snapshot_steps" in data else ""),
              "energy_kind": "quasi-static estimate, not measured consumption"}
    if encoder is not None:
        encoder.stdin.close()
        assert encoder.wait() == 0, "FFmpeg failed to encode the frames"
        decoded = decoded_frames(imageio_ffmpeg.get_ffmpeg_exe(), output/"newton_machine.mp4")
        assert decoded == frames, f"Decoded {decoded} of {frames} frames"
        result.update(video=str(output/"newton_machine.mp4"), decoded_frames=decoded,
                      video_sha256=hashlib.sha256((output/"newton_machine.mp4").read_bytes()).hexdigest())
    write_json(output/"recording.json", result)
    return result


def record_episode(folder, output=None, camera=None):
    """Render every saved cycle of an episode in order and join them into one MP4 (stream copy)."""
    import imageio_ffmpeg
    folder = Path(folder)
    output = Path(output or folder/"recording")
    output.mkdir(parents=True, exist_ok=True)
    cycles = sorted(path for path in folder.glob("cycle_*") if (path/"trajectory.npz").exists())
    assert cycles, f"No saved cycles in {folder}"
    parts = [json.loads((output/cycle.name/"recording.json").read_text()) if (output/cycle.name/"recording.json").exists()
             else replay(cycle, output/cycle.name, True, camera) for cycle in cycles]
    listing = output/"parts.txt"
    listing.write_text("".join(f"file '{(output/cycle.name/'newton_machine.mp4').resolve()}'\n" for cycle in cycles))
    video = output/"episode.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(video)], check=True)
    decoded = decoded_frames(imageio_ffmpeg.get_ffmpeg_exe(), video)
    frames = sum(part["frames"] for part in parts)
    assert decoded == frames, f"Decoded {decoded} of {frames} frames"
    result = {"cycles": [cycle.name for cycle in cycles], "frames": frames, "decoded_frames": decoded, "video": str(video),
              "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(), "parts": parts}
    write_json(output/"episode_recording.json", result)
    return result
