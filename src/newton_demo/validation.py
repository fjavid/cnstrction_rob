"""Validate a Newton physical pendulum against its small-angle solution."""

import argparse
from pathlib import Path

import numpy as np
import newton
import newton.solvers
import warp as wp

from . import common


def simulate_pendulum(dt, duration, device, angle=0.02):
    length, mass, radius, gravity = 1.0, 1.0, 0.02, 9.81
    inertia = 0.4 * mass * radius ** 2
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity))
    body = builder.add_link(
        mass=mass, com=wp.vec3(0.0, 0.0, -length),
        inertia=wp.mat33(inertia, 0.0, 0.0, 0.0, inertia, 0.0, 0.0, 0.0, inertia),
        lock_inertia=True,
    )
    builder.add_shape_sphere(
        body, xform=wp.transform(wp.vec3(0.0, 0.0, -length)), radius=radius,
    )
    joint = builder.add_joint_revolute(
        parent=-1, child=body, axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.5)),
        target_ke=0.0, target_kd=0.0, damping=0.0, armature=0.0,
    )
    builder.add_articulation([joint], label="validation_pendulum")
    builder.joint_q[0] = angle
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverFeatherstone(model)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    steps = round(duration / dt)
    if steps < 1 or not np.isclose(steps * dt, duration):
        raise ValueError("Each dt must divide duration exactly")
    positions = [angle]
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
        positions.append(float(state_0.joint_q.numpy()[0]))
    times = np.arange(steps + 1) * dt
    frequency = np.sqrt(mass * gravity * length / (mass * length ** 2 + inertia))
    analytical = angle * np.cos(frequency * times)
    return times, np.asarray(positions), analytical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--steps", type=float, nargs="+", default=[0.02, 0.01, 0.005, 0.0025])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = common.initialize(args.device)
    if device is None:
        parser.error(f"Device {args.device} is unavailable")
    output = common.output_directory(args, "validation")
    rows, traces = [], {}
    with wp.ScopedDevice(device):
        for dt in args.steps:
            if dt <= 0 or not np.isfinite(dt):
                parser.error("Time steps must be positive and finite")
            times, numerical, analytical = simulate_pendulum(dt, args.duration, device)
            error = numerical - analytical
            rows.append({
                "dt_s": dt, "rmse_rad": float(np.sqrt(np.mean(error ** 2))),
                "max_error_rad": float(np.max(np.abs(error))),
                "finite": bool(np.isfinite(numerical).all()),
            })
            traces[f"dt_{dt}"] = np.column_stack((times, numerical, analytical))
    common.write_csv(output / "validation.csv", rows)
    np.savez_compressed(output / "trajectory.npz", **traces)
    passed = all(row["finite"] for row in rows) and rows[-1]["rmse_rad"] < 0.001
    common.write_json(output / "metrics.json", {
        "task": "validation", "status": "ok" if passed else "failed", "results": rows,
        "config": {"device": args.device, "duration": args.duration, "steps": args.steps},
        "solver": "Newton Featherstone", "initial_angle_rad": 0.02,
        "analytical_model": "omega = sqrt(m*g*L/(m*L^2+I_com)); I_com = 2*m*r^2/5",
        "provenance": common.provenance(),
    })
    print(f"Pendulum validation {'passed' if passed else 'failed'}: {output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
