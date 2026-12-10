# NewtonEarth — MPM excavation and differentiable trajectory optimization

## Goal and scope
Implement a standalone construction robotics experiment inside the existing NVIDIA Newton test repository. Target: Linux on Google Cloud, one NVIDIA A100, 1–2 days of development. Simulate a rigid excavator bucket digging granular soil using Newton's implicit MPM solver, benchmark independent parallel worlds, and optimize digging trajectories through a differentiable learned surrogate. Validate all optimized trajectories in Newton. No RL, full excavator, hydraulic model, Isaac Sim, or custom MPM solver required.

**Important:** gradients are through the surrogate, not Newton's implicit MPM solver. This is open-loop trajectory optimization, not MPC. Closed-loop MPC is an optional extension only after the core experiment works.

## 0. Instructions to Codex
- Inspect the existing repository, environment, installed Newton/Warp versions and conventions. Preserve the existing UR10 and cable tasks; add NewtonEarth as a separate module. Do not overwrite unrelated code or upgrade dependencies without documenting why.
- Run `nvidia-smi`, check Warp CUDA availability, and list Newton examples. Pin compatible versions and use upstream examples from the corresponding tag/commit. Preserve upstream license notices.
- Read actual source and API signatures before coding. The paths and CLI below are proposed interfaces, not existing APIs. Keep a short `PROGRESS.md` with completed checks, failures and next steps. Execute each stage before moving on. Never fabricate results.

## 1. Physics baseline (Day 1 morning)
Run the official granular and two-way MPM coupling examples, using supported headless arguments. Reuse their material setup, particle initialization, collider setup and impulse extraction.

Build a small 3D soil bed (initial target 0.6 x 0.3 x 0.2 m) and a rigid open bucket (width ~0.15 m). Use a floor and side boundaries, gravity, cohesionless granular material, and a bucket built from thin closed collision components or a verified mesh with a genuinely open cavity. Avoid a convex hull that fills the cavity. Start with voxel size 0.025–0.05 m and ~8 particles/cell, then adjust after smoke tests. Settle the soil before digging; save or reproducibly recreate the complete initial state including MPM history. Use actual solver material parameters, not an unverified friction-angle conversion.

Prescribe bucket pose and velocity along a smooth penetrate–drag–curl–lift–settle trajectory. Start with 3 normalized parameters (depth, cutting angle, drag distance); add speed and final curl angle once stable. Use fixed physical phase durations for the three-variable version; if speed is added, define consistent phase durations and account for differing simulated time in benchmarks. Set bounded, geometrically feasible ranges in config; avoid wall collisions and initial penetration. Ensure motion and reported velocity agree. Start with one kinematic bucket and one world; no articulated robot required.

Extract per-rollout metrics:
- Retained soil mass M after lift/settling: mass-weighted particles within the moving bucket cavity (local-frame geometry), not all displaced soil. Validate with a hand-constructed particle test and visual inspection.
- Peak soil reaction force F and positive mechanical work W against soil resistance, including torque if available. Use supported MPM collider impulses, correct sign/frame, lever arm and actual coupling interval. Do not label this hydraulic energy. If force data cannot be extracted reliably, omit those objective terms explicitly and record the blocker.
- Final soil height map, particle mass balance, escaped material, nonfinite states, runtime and solver status where exposed.

Use a fixed nominal soil and one baseline trajectory first. Save an animation or snapshots and force/time curves. Optional: a dynamic bucket with force-limited control and two-way coupling using upstream example, only if core milestones complete. Do not describe prescribed motion as bidirectional dynamics.

## 2. Parallel Newton environments (Day 1 afternoon)
Implement batched independent rollouts using `SolverImplicitMPM.Config.separate_worlds=True` if supported by installed version. Ensure particles are contiguous by world and colliders are local per world (only truly shared static floor may be global). Reset all particle states, solver history and collider caches; test repeated rollouts. Compare identical single-world and batched outputs within documented numerical tolerances. Perturb one world and verify other worlds are unchanged.

Benchmark world counts 1, 2, 4, 8, 16, 32, 64 as memory allows; stop on capacity or memory limits. Compare sequential and batched execution for identical workloads, excluding initialization/JIT from steady-state timing but reporting setup cost separately. Synchronize GPU around timers, repeat 3 times, record trajectories/s, world-steps/s, peak GPU memory, and speedup N*T(1)/T(N). Avoid per-step host copies in timed runs. CUDA graphs are optional and must satisfy installed solver's capacity and capture requirements; check sparse grid overflow/status after replay. If independent worlds fail, fall back to sequential Newton and report the limitation; do not mislabel it as batched.

Run one small voxel-size and time-step sensitivity study on the baseline trajectory. Fine-grid output is a numerical reference, not physical ground truth.

## 3. Dataset and differentiable surrogate (Day 2 morning)
Use seeded Latin hypercube or uniform sampling of feasible trajectory parameters. Start with 32 pilot rollouts, then 128–256 if runtime permits. Initially use fixed soil; optional extension adds density/friction/material parameters xi. Save parameters, physical outputs, solver settings, validity flags, seed and timing to CSV/NPZ. Exclude numerical failures from regression, report their rate and do not treat them as physically optimal. Keep independent train/validation/test splits grouped by trajectory (and soil seed when applicable); fit normalizers on training data only.

Train a small PyTorch MLP (2–3 layers, width 64, smooth activation such as SiLU) mapping normalized theta (and optionally xi) to normalized [M, W, F]. Use MSE, Adam and early stopping. Save model and normalization constants. Report held-out MAE/RMSE per metric and predicted versus Newton plots. If data are insufficient, reduce parameter dimension or collect more data; never claim accurate predictions based on training loss alone.

Define dimensionless objective J = wM*M/Mref - wW*W/Wref - wF*F/Fref, with positive fixed reference scales and configurable weights. Use pilot baseline or explicit physical scales, document choices and avoid zero denominators. Optional force limit handled with a smooth penalty in the surrogate and verified as a hard constraint in Newton.

## 4. Inverse problem: gradient-based optimization (Day 2 afternoon)
Freeze model weights. Optimize trajectory parameters with PyTorch autograd + Adam, using bounded parameterization or projection. Use 8–16 multistarts from feasible samples, modest iteration budget, and keep candidates within training domain. Verify surrogate gradients against central finite differences of the surrogate (not Newton); report discrepancy. Evaluate the best few candidates in actual Newton. Compare predicted and observed objectives and reject infeasible candidates. If surrogate exploits errors, add validated candidates to the training set, retrain once and rerun (optional active learning).

Compare three methods with the same parameter bounds, objective, initial soil and evaluation protocol:
1. Random search or CEM using Newton directly (CEM preferred if batching works).
2. Central finite-difference gradients of Newton with projected gradient updates; count all 2*d perturbation rollouts per iteration. Use a sensible perturbation sweep because contact responses may be nonsmooth. Optional if time is tight.
3. Differentiable surrogate + gradient optimization + Newton validation.

Report best *Newton-validated* objective, mass, force, work, number of Newton rollouts, and wall-clock time. Count dataset generation/training/validation in surrogate end-to-end cost; separately show amortized optimization time for a reused model. Use matched simulation budgets or plot objective vs cumulative physics calls and wall time. No assumption that AD beats CEM for 3–5 variables. Optional robustness test: re-evaluate best trajectories on held-out soil conditions; do not claim robust optimization unless uncertainty was included in objective.

## 5. Optional closed-loop MPC extension (not required for interview)
The outcome surrogate above predicts terminal metrics and cannot be used directly as a state-transition model. To implement actual MPC, collect short control segments and state transitions from Newton. Represent state by bucket pose/velocity, coarse terrain height bins, retained mass and recent force; this is a partial observation of soil (stress and internal history are latent). Train a differentiable transition model s_next=f(s,u,xi) plus force/work predictions, with multi-step rollout loss and held-out trajectory testing. Optimize a short sequence of bounded blade/bucket actions over a receding horizon using autograd, execute only the first action in Newton, observe updated state and repeat. Compare against the open-loop plan under a soil disturbance. Treat this as experimental; no requirement to deliver MPC in two days.

## 6. Proposed repository integration
Adapt to existing layout rather than imposing a new project root:

```text
src/<existing_package>/newton_earth/
  scene.py          # soil, bucket, Newton solver/collider setup
  trajectory.py     # bounded trajectory and pose/velocity evaluation
  rollout.py        # single/batched simulation, resets, metrics
  dataset.py        # sampling and dataset generation
  surrogate.py      # MLP training, inference, gradient checks
  optimize.py       # CEM, finite differences, surrogate inverse problem
  benchmark.py      # scaling and numerical sensitivity
  plots.py
configs/newton_earth.yaml
tests/test_newton_earth.py
results/newton_earth/     # generated artifacts; do not commit large datasets
```

Implement equivalent CLI commands (replace `<pkg>` with the actual package):

```bash
python -m <pkg>.newton_earth.rollout --device cuda:0 --world-count 1
python -m <pkg>.newton_earth.benchmark --device cuda:0
python -m <pkg>.newton_earth.dataset --samples 128 --seed 42
python -m <pkg>.newton_earth.surrogate --train
python -m <pkg>.newton_earth.optimize --method cem
python -m <pkg>.newton_earth.optimize --method surrogate
python -m <pkg>.newton_earth.plots
pytest -q
```

Support quick smoke mode, headless execution, seed, config path, device, output directory, and world count as appropriate. Keep dependencies minimal and reuse existing utilities.

## 7. Acceptance criteria / interview deliverables
- Working Newton bucket–soil rollout with meaningful mass measurement and force/work if supported; short animation or snapshots.
- Tests for trajectory bounds, bucket-local mass metric, reset reproducibility, finite values, world isolation, and surrogate gradient verification.
- GPU scaling plot, numerical sensitivity plot, held-out surrogate prediction plot, and optimization comparison with actual Newton validation. If a stage fails, report real partial results, logs and reproduction steps.
- README/report with pinned versions, exact commands, assumptions, limitations, measured results and a 2–3 minute demo walkthrough. Explain MPM, collider coupling, world isolation, GPU bottlenecks, surrogate differentiation and how MPC would differ.
- Prioritize working physics > reliable metrics > parallel worlds > surrogate optimization > optional extensions. Do not implement a new MPM solver or spend time on a GUI.

## References to inspect
- https://github.com/newton-physics/newton
- https://github.com/newton-physics/newton/blob/main/newton/examples/mpm/example_mpm_granular.py
- https://github.com/newton-physics/newton/blob/main/newton/examples/mpm/example_mpm_twoway_coupling.py
- https://newton-physics.github.io/newton/latest/api/_generated/newton.solvers.SolverImplicitMPM.html
- https://newton-physics.github.io/newton/latest/concepts/worlds.html
- https://newton-physics.github.io/newton/latest/solvers/index.html
- https://nvidia.github.io/warp/latest/index.html

This is a proposed implementation specification, not a tested implementation. Exact APIs, performance and physical fidelity must be verified on the target A100 environment.
