"""Native Newton live/replay viewers with explicit MPM particles and overlays."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import warp as wp

from newton_demo.common import initialize, write_json
from .kinematics import forward, joint_origins, rotate_y
from .scene import make_rigid
from .trajectory import prepare, controls, evaluate
from .kernels import FIELDS, SCALARS


class NativeViewer:
    def __init__(self, model, config, output, mode="gl", record=False, parameters=None, headless=None):
        self.config, self.output, self.model = config, Path(output), model
        assert config["simulation"]["world_count"] == 1, "Render one world; batch runs can replay world zero afterward"
        self.parameters = parameters
        self.mode, self.frames = mode, 0
        self.output.mkdir(parents=True, exist_ok=True)
        settings = config["visualization"]
        stride = max(1, round(1/settings["fps"]/config["simulation"]["mpm_dt_s"]))
        self.fps = 1/(stride*config["simulation"]["mpm_dt_s"])
        self.headless = not bool(os.environ.get("DISPLAY")) if headless is None else headless
        self.record = record and mode == "gl"
        self.actual_path = []
        self.encoder = None
        self.renderer = None
        if mode == "gl":
            import pyglet
            if self.headless:
                os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
                pyglet.options["headless"] = True
                pyglet.options["headless_device"] = settings["egl_device"]
            from newton.viewer import ViewerGL
            self.viewer = ViewerGL(width=settings["width"], height=settings["height"],
                headless=self.headless, enable_cuda_interop=ViewerGL.CudaInterop.NONE)
            self.renderer = self.viewer.renderer.gl.gl_info.get_renderer()
            self.viewer.renderer.line_width = settings.get("line_width_pixels", 2.)
        elif mode == "usd":
            from newton.viewer import ViewerUSD
            self.viewer = ViewerUSD(str(self.output/"newton_scene.usd"), fps=self.fps, num_frames=None)
        elif mode == "file":
            from newton.viewer import ViewerFile
            self.viewer = ViewerFile(str(self.output/"newton_rigid.bin"), auto_save=False)
        else:
            from newton.viewer import ViewerNull
            self.viewer = ViewerNull()
        self.viewer.set_model(model)
        self.viewer.show_particles = True
        if mode == "gl":
            self.viewer.set_camera(pos=wp.vec3(*settings["camera_position"]), pitch=-15., yaw=140.)
            self.viewer.camera.look_at(wp.vec3(*settings["camera_target"]))
        ref = prepare(config, parameters)
        self.reference = np.column_stack([ref["pose"][:, 0], np.zeros(len(ref["pose"])), ref["pose"][:, 1]])
        self.control_points = controls(parameters, config) if config["trajectory"]["type"] == "spline" else None
        self.energy = 0.
        self.last_live_index = 0

    def lines(self, name, starts, ends, color, width=.006):
        starts = np.atleast_2d(starts)
        self.viewer.log_lines(name, wp.array(np.atleast_2d(starts), dtype=wp.vec3, device=self.model.device),
            wp.array(np.atleast_2d(ends), dtype=wp.vec3, device=self.model.device),
            colors=wp.array(np.tile(color, (len(starts), 1)), dtype=wp.vec3, device=self.model.device), width=width)

    def cylinder_segment(self, name, start, end, color, radius):
        if self.mode != "gl":
            self.lines(name, start, end, color, radius)
            return
        direction = np.asarray(end)-start
        rotation = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(*direction))
        transform = wp.transform((np.asarray(start)+end)/2, rotation)
        device = self.model.device
        self.viewer.log_capsules(name, "", wp.array([transform], dtype=wp.transform, device=device),
            wp.array([[radius, radius, np.linalg.norm(direction)/2]], dtype=wp.vec3, device=device),
            wp.array([color], dtype=wp.vec3, device=device), None)

    def frame(self, state, particles, radii, q, time, values, soil_force=None):
        settings = self.config["visualization"]
        tool = forward(q, self.config)
        tip = np.array([tool[0], 0., tool[1]])
        self.actual_path.append(tip)
        self.viewer.begin_frame(float(time))
        self.viewer.log_state(state)
        if settings["show_particles"] and particles is not None:
            self.viewer.log_points("/soil", particles, radii=radii,
                colors=wp.full(len(particles), wp.vec3(.63, .43, .21), dtype=wp.vec3, device=self.model.device))
        if settings["show_reference_path"]:
            path = self.reference[::max(1, len(self.reference)//300)]
            self.lines("/desired_path", path[:-1], path[1:], (.1, .9, .95), .005)
            if self.control_points is not None:
                points = np.column_stack([self.control_points[:, 0], np.zeros(len(self.control_points)), self.control_points[:, 1]])
                self.viewer.log_points("/spline_controls", wp.array(points, dtype=wp.vec3, device=self.model.device),
                                       radii=.014, colors=wp.full(len(points), wp.vec3(.1, .9, .95), dtype=wp.vec3, device=self.model.device))
        if settings["show_actual_path"] and len(self.actual_path) > 1:
            path = np.array(self.actual_path)
            self.lines("/actual_path", path[:-1], path[1:], (1., .3, .08), .007)
        self.lines("/mouth_normal", tip, tip+rotate_y([-.16, 0, 0], tool[2]), (1., .1, .1), .009)
        self.lines("/tool_up", tip, tip+rotate_y([0, 0, .12], tool[2]), (.1, .9, .2), .007)
        if settings["show_cylinder_geometry"]:
            hyd = self.config["hydraulics"]
            origins = joint_origins(q, self.config)
            parents = origins+rotate_y(hyd["parent_pins_m"], np.r_[0., np.cumsum(q)[:-1]])
            children = origins+rotate_y(hyd["child_pins_m"], np.cumsum(q))
            for j in range(3):
                direction = children[j]-parents[j]
                unit = direction/np.linalg.norm(direction)
                barrel_end = parents[j]+.8*hyd["stroke_bounds_m"][j][0]*unit
                self.cylinder_segment(f"/cylinder{j}/barrel", parents[j], barrel_end, (.18, .2, .22), hyd["bore_diameter_m"][j]/2)
                self.cylinder_segment(f"/cylinder{j}/rod", barrel_end, children[j], (.8, .85, .88), hyd["rod_diameter_m"][j]/2)
        if settings["show_force_vectors"] and soil_force is not None:
            self.lines("/soil_force_scaled", tip, tip+np.asarray(soil_force)*settings.get("force_vector_scale_m_per_n", .0003),
                       (.9, .1, .9), .007)
        for label, value in values.items():
            if hasattr(self.viewer, "log_scalar"):
                self.viewer.log_scalar(label, float(value))
        self.viewer.end_frame()
        if self.mode == "gl" and self.record:
            from PIL import Image, ImageDraw, ImageFont
            image = Image.fromarray(self.viewer.get_frame().numpy()).convert("RGB")
            draw = ImageDraw.Draw(image)
            font = ImageFont.load_default(size=18)
            draw.rectangle((0, 0, settings["width"], 82), fill=(18, 23, 30))
            scene_label = "articulated motion + MPM" if particles is not None else "unloaded articulated motion"
            if values.get("run_feasible") == 0:
                scene_label = "INFEASIBLE diagnostic run"
            def shown(name, precision):
                return format(values[name], precision) if name in values else "n/a"
            draw.text((12, 8), f"Newton ViewerGL | {scene_label} | cyan: target, orange: actual", font=font, fill="white")
            draw.text((12, 32), f"t={time:.2f}s | cavity={shown('cavity_mass_kg','.2f')} kg | estimated pump energy={shown('estimated_pump_energy_j','.1f')} J", font=font, fill=(220, 220, 220))
            draw.text((12, 56), f"force={shown('soil_force_n','.0f')} N | pressure={shown('pressure_mpa','.2f')} MPa | tracking={shown('tracking_error_m','.3f')} m", font=font, fill=(220, 220, 220))
            if self.encoder is None:
                import imageio_ffmpeg
                cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                       "-vcodec", "rawvideo", "-s", f"{settings['width']}x{settings['height']}", "-pix_fmt", "rgb24",
                       "-r", str(self.fps), "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                       "-crf", "21", str(self.output/"newton_excavation.mp4")]
                self.encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.encoder.stdin.write(np.asarray(image).tobytes())
            if self.frames % max(1, round(self.fps)) == 0:
                image.save(self.output/f"frame_{self.frames:04d}.png")
        self.frames += 1

    def draw(self, simulation, time):
        """Live rendering explicitly copies metrics only in viewer mode."""
        index = round(time/self.config["simulation"]["rigid_dt_s"])
        history = simulation.history.numpy()[:index, 0]
        q = simulation.state0.joint_q.numpy()[:3]
        reference = evaluate([time], self.config, self.parameters)[0][0]
        actual = forward(q, self.config)
        force = simulation.wrench.numpy().reshape(-1, 3, 6)[0, :, :3].sum(axis=0)
        values = {"estimated_pump_energy_j": history[:, SCALARS["pump_power"]].sum()*self.config["simulation"]["rigid_dt_s"],
                  "soil_force_n": np.linalg.norm(force), "pressure_mpa": history[-1, 27:33].max()/1e6,
                  "tracking_error_m": np.linalg.norm(actual[:2]-reference[:2])}
        points = simulation.soil_state.particle_q if simulation.soil_state is not None else None
        radii = simulation.soil_model.particle_radius if simulation.soil_model is not None else None
        if points is not None:
            from .metrics import cavity_mask
            inside = cavity_mask(points.numpy(), simulation.state0.body_q.numpy()[2], self.config)
            values["cavity_mass_kg"] = simulation.soil_model.particle_mass.numpy()[inside].sum()
        self.frame(simulation.state0, points, radii, q, time, values, force)

    def close(self):
        self.viewer.close()
        if self.encoder is not None:
            self.encoder.stdin.close()
            assert self.encoder.wait() == 0, "FFmpeg failed to encode Newton frames"
        write_json(self.output/"recording.json", {"viewer": f"Newton {self.mode}", "renderer": self.renderer,
            "frames": self.frames, "fps": self.fps, "requested_fps": self.config["visualization"]["fps"],
            "headless": self.headless,
            "particles_explicitly_logged": self.mode in ("gl", "usd"),
            "particles_recorded_by_viewer": self.mode == "usd" or self.record,
            "file_mode_note": "ViewerFile stores rigid state only; trajectory.npz explicitly stores soil snapshots and timestamps for this replay command.",
            "energy_kind": "quasi-static estimate, not measured consumption"})


def replay(run, mode="gl", record=True, output=None, side=False, egl_device=None):
    run = Path(run)
    config = json.loads((run/"config.json").read_text())
    # Load each compressed array once; repeated lazy NPZ indexing decompresses
    # the entire particle animation for every displayed frame.
    with np.load(run/"trajectory.npz") as archive:
        data = {name: archive[name] for name in archive.files}
    metrics = json.loads((run/"metrics.json").read_text())["metrics"][0]
    config = copy.deepcopy(config)
    config["simulation"]["world_count"] = 1
    config["simulation"]["device"] = "cpu"
    if egl_device is not None:
        config["visualization"]["egl_device"] = egl_device
    if side:
        config["visualization"].update(camera_position=[.1, -3.5, .8], camera_target=[-.15, 0, .65])
    device = initialize("cpu")
    output = Path(output or run/("side_view" if side else "recording"))
    with wp.ScopedDevice(device):
        model = make_rigid(config, data["history"][0, 0, :3], device)
        state = model.state()
        viewer = NativeViewer(model, config, output, mode, record, data["parameters"][0])
        particles = wp.empty(data["particle_snapshots"].shape[1], dtype=wp.vec3, device=device)
        radii = wp.array(data["particle_radii"], dtype=float, device=device) if "particle_radii" in data else None
        dt = config["simulation"]["rigid_dt_s"]
        cumulative = np.r_[0., np.cumsum(data["history"][:, 0, SCALARS["pump_power"]])*dt]
        for frame, time in enumerate(data["snapshot_times"]):
            ci = round(time/config["simulation"]["mpm_dt_s"])
            ri = min(round(time/dt), len(data["history"])-1)
            state.body_q.assign(data["body_poses"][ci, 0])
            state.body_qd.assign(data["body_velocities"][ci, 0])
            q = data["final_q"][0] if np.isclose(time, data["body_times"][-1]) else data["history"][ri, 0, :3]
            state.joint_q.assign(q)
            particles.assign(data["particle_snapshots"][frame])
            force = data["body_wrenches"][ci, 0, :, :3].sum(axis=0)
            actual = forward(q, config)
            values = {"cavity_mass_kg": data["cavity_mass"][ci, 0],
                "run_feasible": float(metrics["feasible"]),
                "estimated_pump_energy_j": cumulative[min(round(time/dt), len(cumulative)-1)],
                "soil_force_n": np.linalg.norm(force),
                "pressure_mpa": data["history"][ri, 0, 27:33].max()/1e6,
                "tracking_error_m": np.linalg.norm(actual[:2]-data["reference_poses"][round(time/dt), 0, :2])}
            viewer.frame(state, particles if len(particles) else None, radii, q, time, values, force)
        viewer.close()
    write_json(output/"source.json", {"trajectory": str((run/"trajectory.npz").resolve()),
        "sha256": hashlib.sha256((run/"trajectory.npz").read_bytes()).hexdigest(),
        "world": 0, "note": "Actual saved dynamic poses/particles replayed; no new physics or resampling of body/soil states."})
