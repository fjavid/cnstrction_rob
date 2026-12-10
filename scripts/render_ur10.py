"""Replay recorded UR10 joint motion through Newton ViewerGL and save a GIF."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyglet


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "results/final/ur10_cuda/timestep_substeps10_repeat0")
    parser.add_argument("--output", type=Path, default=root / "results/visualizations/ur10_newton.gif")
    parser.add_argument("--egl-device", type=int, default=0, help="EGL device index; this server uses 1 for software rendering")
    args = parser.parse_args()

    # Select the headless context before importing anything that initializes GL.
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    pyglet.options["headless"] = True
    pyglet.options["headless_device"] = args.egl_device
    import newton
    from newton.viewer import ViewerGL
    import warp as wp
    from newton_demo import common
    from newton_demo.ur10 import Simulation

    metrics = json.loads((args.input / "metrics.json").read_text())
    assert metrics["task"] == "ur10" and metrics["status"] == "ok"
    trajectory_path = args.input / "trajectory.npz"
    with np.load(trajectory_path) as trajectory:
        positions = trajectory["positions"][:, 0].copy()
        velocities = trajectory["velocities"][:, 0].copy()
        times = trajectory["time"].copy()
    assert positions.shape == velocities.shape == (len(times), 6)
    assert np.isfinite(positions).all() and np.isfinite(velocities).all()

    config = {**metrics["config"], "world_count": 1, "device": "cpu", "viewer": False, "graph": "off"}
    fps, width, height = 25, 800, 600
    assert config["control_hz"] % fps == 0
    stride = config["control_hz"] // fps
    np.testing.assert_allclose(np.diff(times), 1.0 / config["control_hz"], atol=1e-8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = common.initialize("cpu")
    frames = []
    font = ImageFont.load_default(size=18)
    with wp.ScopedDevice(device):
        viewer = ViewerGL(width=width, height=height, headless=True,
                          enable_cuda_interop=ViewerGL.CudaInterop.NONE)
        simulation = Simulation(config, device, viewer)
        renderer = viewer.renderer.gl.gl_info.get_renderer()
        viewer.set_camera(pos=wp.vec3(2.5, -3.0, 2.4), pitch=-15.0, yaw=140.0)
        viewer.camera.look_at(wp.vec3(0.15, 0.0, 1.3))
        for index in range(0, len(times), stride):
            state = simulation.state_0
            state.joint_q.assign(positions[index])
            state.joint_qd.assign(velocities[index])
            newton.eval_fk(simulation.model, state.joint_q, state.joint_qd, state)
            simulation.sim_time = float(times[index])
            simulation.render()
            frame = Image.fromarray(viewer.get_frame().numpy())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, width, 58), fill=(20, 27, 37))
            draw.text((14, 8), "UR10 | Newton ViewerGL | recorded simulation", font=font, fill="white")
            draw.text((14, 32), f"Six sinusoidal joint targets | simulation time {times[index]:.2f} s",
                      font=font, fill=(190, 210, 225))
            if not frames:
                frame.save(args.output.with_suffix(".png"))
            frames.append(frame.quantize(colors=256))
        viewer.close()

    frames[0].save(args.output, format="GIF", save_all=True, append_images=frames[1:],
                   duration=1000 // fps, loop=0, disposal=2, optimize=False)
    common.write_json(args.output.with_suffix(".json"), {
        "viewer": "Newton ViewerGL", "renderer": renderer,
        "source_trajectory": str(trajectory_path.resolve()),
        "source_sha256": hashlib.sha256(trajectory_path.read_bytes()).hexdigest(),
        "world_index": 0, "frames": len(frames), "fps": fps,
        "playback_seconds": len(frames) / fps, "playback_speed": 1.0,
        "first_sample_time_s": float(times[0]),
        "last_sample_time_s": float(times[::stride][-1]),
        "width": width, "height": height,
        "description": "Recorded joint positions replayed by forward kinematics; no new physics or control changes.",
    })
    print(f"Saved {len(frames)} frames using {renderer}: {args.output}")


if __name__ == "__main__":
    main()
