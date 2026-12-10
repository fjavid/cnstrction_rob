# Task: NewtonEarth

## Source spec
`SPECS/newton_earth_plan.md` (the requested `earch` filename was a typo).

## Overall goal
An executable bucket–soil MPM experiment, independent GPU worlds, measured
physical outputs, and a learned differentiable trajectory optimizer validated
back in Newton. Active contract: MVP.

## Global constraints
Preserve UR10, cable, pendulum, and their recorded results. Use the existing
virtual environment; do not upgrade Newton/Warp. Gradients are through a
terminal-output surrogate, not implicit MPM. Prescribed bucket motion is not
two-way rigid-body dynamics or MPC. No staging or commits.

## Batches

### 1. Installed API checks and physical baseline
Status: complete. Baseline, force/weight check, animation and fresh review executed.
Run tagged installed granular and two-way examples. Implement separate scene,
smooth bounded trajectory, reproducible settling, cavity mass and impulse-based
wrench/work. Validate geometry, velocity, mass balance and finite states. Save
baseline snapshots/animation and force history before continuing.

### 2. Independent GPU rollouts and numerical checks
Status: complete. Scaling1–64, measured sequential prefixes and sensitivity run;
20ms rejected for floor leakage; nominal fine-grid isolation passed.
Use supported `separate_worlds`; verify complete reset, single/batched agreement
and perturbation isolation. Benchmark 1–64 worlds (three repeats; stop at actual
capacity limits), report setup separately, and run grid/time-step sensitivity.

### 3. Dataset and surrogate
Status: complete.128/128valid; held-out evaluation, gradients and fresh review passed.
Collect 32 pilot then 128–256 trajectories as runtime allows. Train a small
SiLU MLP with trajectory-grouped train/validation/test split and training-only
normalization. Save split, checkpoint, held-out errors and parity plots.

### 4. Newton-validated optimization
Status: complete. CEM, Newton finite differences and surrogate AD executed with
matched145-rollout budgets, plus four common refined validation runs.
Freeze surrogate; check autograd against central differences; optimize from
multiple starts. Validate candidates in Newton. Compare CEM/random search with
honest accounting of all physics calls and training time. Newton finite
differences optional; MPC and dynamic bucket are out of core scope.

### 5. Review, regression, and interview deliverables
Status: complete. Four fresh reviews with fixes;14tests passed in150.66s.
Report, demo, plots/GIFs, raw results and reproduction runner are ready.
Fresh independent reviews with fixes, up to four cycles before escalating
unresolved blockers. Run old and new tests. Publish measured report, exact
commands, plots, short demo, and limitations. Update PROGRESS after each stage.

## Review history
1. Physics/API/geometry/metrics: stale terrain artifact fixed and rechecked.
   Claude CLI attempt failed with exit143; an independent Codex agent reviewed
   as fallback. No remaining blockers.
2. GPU batching/reset/timing/memory: no blockers; layout sensitivity documented.
3. Dataset/labels/splits/surrogate/gradients: no blockers; independent raw-label
   and gradient recomputation passed.
4. Optimization/costs/refined comparisons/report: obsolete baseline objective
   scale in the report fixed, no remaining blockers. Raw final metrics and all
   finite-difference updates independently recomputed.

Reports: `results/newton_earth/reviews/round1_fallback.md`, `round2.md`,
`round3.md`, and `round4.md`.

## Final acceptance criteria
All core stages executed, outputs reproducible, metrics physically defined,
world isolation tested, surrogate gradients checked, optimized results verified
in Newton, and any unresolved limits explicitly documented.
