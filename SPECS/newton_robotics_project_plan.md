# Newton robotics simulation — two-day implementation plan

## Goal
Build a reproducible standalone Newton repository for NVIDIA Robotics Simulation Solutions Architect interview preparation. Task A: UR10 rigid-body control and scaling. Task B: Franka deformable cable pick-and-place, contact diagnosis and solver coupling. Develop on macOS CPU; run GPU benchmarks on Linux with NVIDIA CUDA. No RL training or Isaac Sim required.

## Setup and architecture
Use Python 3.12, `newton[examples]`, NumPy, Matplotlib and pytest. Install a working Newton release, record exact Newton/Warp/solver versions and pin dependencies. On Linux check driver compatibility against Newton's installation guide. Use upstream examples from the same release, preserve license notices, and document modifications. Inspect actual APIs rather than inventing signatures.

```text
newton-robotics/
  README.md
  pyproject.toml
  configs/{ur10,cable}.json
  src/newton_demo/{common,validation,ur10,cable,benchmark,plot}.py
  tests/test_smoke.py
  results/                 # CSV, metadata, plots
  report.md
```

Expose `--device cpu|cuda:0`, `--viewer`, `--seed`, `--duration`, `--world-count` where applicable, and configuration overrides. Default to CPU and one world. Check device and solver capabilities explicitly; do not silently substitute physics. Provide headless execution and optional supported visualization. Record unsupported combinations as skipped, not successful.

## Day 1 — Task A: UR10 rigid-body simulation
1. Run `python -m newton.examples --list`, then `basic_pendulum` and `robot_ur10` with `--device cpu`. Inspect ModelBuilder, Model, State, Control, collision handling, solver stepping and Warp kernels. Implement a small pendulum validation against the small-angle analytical solution; report error versus time step.
2. Extend the official UR10 example. Preserve its asset import and solver setup. Add a deterministic sinusoidal joint reference, configurable control gains (where supported), time step/substeps, and world replication. Use Warp for target generation. Log joint positions/targets, joint tracking RMSE, and nonfinite states. Keep physical duration and control update rate fixed across comparisons.
3. On Mac run 1 and 4 worlds and small time-step sweeps. On Linux GPU benchmark 1, 16, 64, 256 and 1024 worlds as memory permits. Compare CUDA graph capture on/off where supported, headless only. Warm up JIT and graph capture outside timing; synchronize GPU at timing boundaries, repeat three times. Avoid per-step host copies in timed runs. Record world-steps/s, simulated seconds per wall second, latency, peak GPU memory if measurable, tracking error and failures. Compare CPU/GPU only when solver/model/settings are comparable; label CPU reference paths separately.
4. Plot throughput vs world count and tracking RMSE vs physics step. Inspect one GPU run using Nsight Systems if available. Explain bottlenecks and accuracy/performance tradeoffs based on measurements.

## Day 2 — Task B: Franka cable manipulation
1. Run upstream `franka_cable_ik_pick_place` on the available device. Inspect the actual rigid-body solver, VBD cable model, inverse kinematics, control, proxy coupling and force exchange. Document whether coupling is one-way or bidirectional. If the example needs CUDA or unsupported CPU features, run it remotely; do not claim CPU equivalence. A CPU-only cable/rod test can serve as a limited fallback, not a replacement for the coupled task.
2. Extend the example with configurable time step/substeps, friction, cable stretching/bending stiffness, solver iterations and control gains, using only parameters exposed by the installed backend. Keep trajectory, geometry, seed and physical duration fixed. Preserve the example's default configuration as baseline.
3. Run one-at-a-time experiments: baseline and 0.5x/2x physics time step; low/baseline/high friction; low/baseline/high cable stiffness; low/baseline/high solver iterations. Start with the time-step and friction sweeps; add others if time permits. Keep controller update rate unchanged. Repeat selected cases with three seeds or initial perturbations. Avoid changing multiple parameters simultaneously.
4. Measure pick-and-place success (define target tolerance and release/settling criterion), final cable position error, maximum relative segment stretch, end-effector tracking error, runtime, and contact penetration only if reliable geometry/contact data are exposed. Report unavailable metrics explicitly. Save a trajectory or visualization of a successful and a failed case. If no failure emerges, report sensitivity without manufacturing failures.
5. Diagnose one observed failure or degradation. Isolate controller tracking, friction/slip, contact discretization, convergence or cable material parameters. Change one setting, rerun and quantify improvement. Document limitations of the coupling and lack of physical ground truth.

## Proposed interface (implement these commands)
```bash
python -m newton_demo.validation --device cpu
python -m newton_demo.ur10 --device cpu --world-count 1
python -m newton_demo.cable --device cpu
python -m newton_demo.benchmark --task ur10 --device cuda:0
python -m newton_demo.benchmark --task cable --device cuda:0
python -m newton_demo.plot --input results/
pytest -q
```
These are repository entry points to implement, not existing Newton CLI commands.

## Acceptance criteria and deliverables
- README with Mac/Linux setup, exact versions, commands and CPU/GPU limitations.
- CPU smoke tests where supported; deterministic initial conditions; finite-state and metric sanity checks. Clear errors for unavailable GPU features.
- CSV/JSON results with configurations, hardware, timings and status; plots for scaling, accuracy and cable sensitivity. Never fabricate measurements.
- A short customer-facing report: problem, reproduction, root-cause evidence, recommended fix, performance tradeoffs, unresolved limitations and escalation path.
- A five-minute interview demo showing a working simulation, one diagnostic experiment and the benchmark findings.

## Scope and priorities
Complete standalone baseline simulations and one diagnostic sweep before adding profiling, extensive sweeps or Isaac Lab. If GPU access is unavailable, deliver CPU results and ready-to-run GPU scripts, marking GPU results pending. Implementation and Linux CPU/CUDA experiment results are now recorded in [report.md](../report.md), with the presentation in [demo.md](../demo.md). macOS and interactive viewer execution remain untested.

## Official references
- https://newton-physics.github.io/newton/latest/guide/installation.html
- https://github.com/newton-physics/newton
- https://github.com/newton-physics/newton/blob/main/newton/examples/robot/example_robot_ur10.py
- https://github.com/newton-physics/newton/blob/main/newton/examples/multiphysics/example_franka_cable_ik_pick_place.py
- https://newton-physics.github.io/newton/latest/solvers/index.html
- https://nvidia.github.io/warp/latest/index.html
