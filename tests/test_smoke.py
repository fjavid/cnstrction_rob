import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from newton_demo import common
from newton_demo.cable import measure, transform_points
from newton_demo.validation import simulate_pendulum


def test_pendulum_converges():
    device = common.initialize("cpu")
    errors = []
    for dt in (0.02, 0.01, 0.005):
        _, numerical, analytical = simulate_pendulum(dt, 1.0, device)
        assert np.isfinite(numerical).all()
        errors.append(np.sqrt(np.mean((numerical - analytical) ** 2)))
    assert errors[2] < errors[1] < errors[0] < 0.001
    assert 1.7 < errors[0] / errors[1] < 2.3


def test_ur10_cpu_cli(tmp_path):
    result = subprocess.run([
        sys.executable, "-m", "newton_demo.ur10", "--device", "cpu",
        "--duration", "0.04", "--output", str(tmp_path),
    ], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["finite"] and metrics["status"] == "ok"
    assert metrics["provenance"]["command"][1:3] == ["-m", "newton_demo.ur10"]
    assert 0 <= metrics["tracking_rmse_rad"] < 1
    trajectory = np.load(tmp_path / "trajectory.npz")
    assert trajectory["positions"].shape == (2, 1, 6)
    assert np.isfinite(trajectory["velocities"]).all()


def test_transform_points_xyzw():
    pose = np.array([1, 2, 3, 0, 0, np.sqrt(0.5), np.sqrt(0.5)])
    np.testing.assert_allclose(transform_points(pose, [1, 0, 0]), [1, 3, 3], atol=1e-7)


def test_cable_success_requires_placement_and_release():
    config = json.loads((common.ROOT / "configs/cable.json").read_text())
    frames, segments = 120, 19
    poses = np.zeros((frames, segments + 1, 7))
    poses[..., 6] = 1.0
    poses[:, 1:, 4] = np.sqrt(0.5)
    poses[:, 1:, 6] = np.sqrt(0.5)
    poses[:, 1:, 0] = 0.4 + np.arange(-9, 10) * 0.02
    poses[:, 1:, 1] = 0.25
    poses[:, 1:, 2] = 0.256
    poses[:10, 1:, 2] += 0.1
    scene = SimpleNamespace(
        payload_body_count_per_world=segments, payload_bodies=list(range(1, 20)),
        payload_mid_body_offset=9, place_target_xy=(0.4, 0.25), surface_z=0.251,
        key_times=np.array([7.0]), initial_y_offset=0.0,
        model=SimpleNamespace(body_label=["fr3_hand"] + [f"cable_{i}" for i in range(segments)]),
    )
    velocities = np.zeros((frames, segments + 1, 6))
    targets = np.tile([0, 0, 0.107], (frames, 1, 1))
    times = np.linspace(6.1, 8.1, frames)
    fingers = np.array([[0.04, 0.04]])
    result, _ = measure(poses, velocities, targets, scene, config, times, fingers)
    assert result["success"]
    assert result["maximum_relative_segment_stretch"] < 1e-12
    poses[:, 1:, 1] += 0.05
    result, _ = measure(poses, velocities, targets, scene, config, times, fingers)
    assert not result["success"]
    np.testing.assert_allclose(result["final_cable_position_error_m"], 0.05)
    poses[:, 1:, 1] -= 0.05
    result, _ = measure(poses, velocities, targets, scene, config, times - 2, fingers)
    assert not result["success"]
    poses[:, 1:, 2] += 0.1
    result, _ = measure(poses, velocities, targets, scene, config, times, fingers)
    assert not result["success"] and not result["on_surface_by_world"][0]
    poses[:, 1:, 2] -= 0.1
    result, _ = measure(poses, velocities, targets, scene, config, times, np.zeros((1, 2)))
    assert not result["success"] and not result["gripper_open_by_world"][0]


def test_cpu_graph_request_is_explicitly_skipped(tmp_path):
    result = subprocess.run([
        sys.executable, "-m", "newton_demo.ur10", "--device", "cpu",
        "--graph", "on", "--output", str(tmp_path),
    ], text=True, capture_output=True)
    assert result.returncode == 2
    assert json.loads((tmp_path / "metrics.json").read_text())["status"] == "skipped"


@pytest.mark.parametrize("task,position_key,target_key", [
    ("ur10", "positions", "applied_targets"),
    ("cable", "body_poses", "applied_tool_targets"),
])
def test_cuda_graph_matches_eager_with_odd_substeps(tmp_path, task, position_key, target_key):
    if not wp.is_cuda_available():
        pytest.skip("CUDA is unavailable")
    positions = []
    targets = []
    for graph in ("off", "on"):
        output = tmp_path / graph
        process = subprocess.run([
            sys.executable, "-m", f"newton_demo.{task}", "--device", "cuda:0",
            "--duration", "0.1", "--substeps", "5", "--graph", graph,
            "--output", str(output),
        ], text=True, capture_output=True)
        assert process.returncode == 0, process.stdout + process.stderr
        trajectory = np.load(output / "trajectory.npz")
        positions.append(trajectory[position_key])
        targets.append(trajectory[target_key])
    np.testing.assert_allclose(positions[0], positions[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(targets[0], targets[1], rtol=1e-6, atol=1e-6)
