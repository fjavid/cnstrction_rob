# Newton robotics and excavation experiments

Research code for robot control, deformable manipulation and excavator–soil
simulation using [Newton](https://github.com/newton-physics/newton) and NVIDIA
Warp. The construction study couples an articulated excavator to 3D granular MPM,
estimates hydraulic energy, and optimizes trajectories through a learned surrogate.

## What works today

| Experiment | Implementation | Purpose |
| --- | --- | --- |
| Single pendulum | Newton Featherstone | Check timestep convergence against a small-angle analytical reference. |
| UR10 | MuJoCo/Warp, six-joint PD tracking | Measure tracking, timestep sensitivity and replicated-world GPU throughput. |
| Franka and cable | MuJoCo/Warp arm coupled to VBD cable | Study grasping, placement and deformable-material sensitivity. |
| Bucket-only NewtonEarth | Prescribed bucket motion and implicit MPM | Compare CEM, finite differences and learned-surrogate trajectory optimization. |
| Articulated NewtonEarth | Procedural boom/stick/bucket, hydraulic limits, two-way MPM | Study loaded tracking, retained soil, estimated energy and trajectory optimization. |
| GPU throughput | Isolated timing, telemetry and profiling scripts | Measure batching, launch overhead and resource use on an A100. |

The current excavator has **three joints and planar arm motion**, interacting with
3D soil. Its dimensions, masses and hydraulic parameters are prototype assumptions.
PD plus gravity compensation drives the joints; the present implementation is
offline trajectory optimization, not MPC. Gradients pass through a separate
PyTorch surrogate, **not through Newton's implicit MPM solver**.

The hole-excavation extension (`src/newton_demo/earth_hole/`) adds base yaw,
repeated digging and dumping on persistent soil, a specified round hole with a
spoil zone, a learned cycle model, and heuristic, Newton CEM and learned-model
planners run open loop and as receding-horizon controllers. No method finishes
the hole within every tolerance, in a pilot and a frozen three-scene study; soil
left outside the spoil zone is the binding failure. Direct Newton CEM-MPC leaves
the lowest final score on every scene. Results and limits are in [earth_hole_report.md](earth_hole_report.md),
commands in `RUNBOOK.md` and the plan in `SPECS/newton_earth_hole_plan.md`.

## Environment and installation

The tested environment is Linux x86-64, Python 3.12.3 and an NVIDIA A100 40 GB.
The pinned physics stack is Newton 1.8.0, Warp 1.20.0, MuJoCo 3.17.0 and MuJoCo
Warp 3.17.0. The tested NVIDIA driver is 580.178.04; use a driver compatible with
the pinned Warp CUDA runtime (R580 or newer for CUDA 13).

Run from the repository root and install everything inside `.venv/`:

```bash
git clone https://github.com/fjavid/cnstrction_rob.git
cd cnstrction_rob
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pip check
```

`requirements.txt` includes the complete pinned dependency snapshot in
`requirements-lock.txt`, including tests, recording and throughput tools. The
surrogate uses the CPU PyTorch build; Newton/Warp physics still runs on the GPU.
The CuPy CUDA 12 package is used only for the separate hardware-capacity reference
benchmarks. Profiling additionally requires NVIDIA Nsight Systems on the host;
it is not installed by pip.

For only the original robotics tasks and tests, use
`.venv/bin/python -m pip install -e '.[test]'` instead of the full snapshot.
Optional `earth`, `articulated` and `throughput` extras are described in
`pyproject.toml`; the full requirements file is the reproducibility path for this
Linux study. Other platforms have not been validated here. Keep the editable
installation: runtime configurations are loaded relative to this checkout.
The older `requirements-earth.txt`, `requirements-articulated.txt` and
`requirements-throughput.txt` files are partial add-on layers for an existing
base environment; they are retained for the original reproduction commands.

MPM excavation requires CUDA. The analytical pendulum and selected robotics
checks can run on CPU. First use compiles kernels and may download the pinned
upstream robot assets. Asset and kernel caches stay in `.venv/cache/`.

## Quick start

Run a small CPU validation:

```bash
.venv/bin/python -m newton_demo.validation --device cpu
.venv/bin/python -m newton_demo.ur10 --device cpu --duration 0.2 --output results/quickstart/ur10
```

Run and plot an actual articulated excavation on CUDA:

```bash
.venv/bin/python -m newton_demo.earth_articulated.cli simulate --config configs/earth_articulated/nominal.json --output results/quickstart/excavation
.venv/bin/python -m newton_demo.earth_articulated.cli plot --run results/quickstart/excavation
```

Record its saved motion with Newton's native viewer:

```bash
.venv/bin/python -m newton_demo.earth_articulated.cli replay --run results/quickstart/excavation --viewer gl --record
```

The MP4 is written to
`results/quickstart/excavation/recording/newton_excavation.mp4`. The cloud host uses
headless software EGL for rendering while physics runs on the A100. Its EGL device
index is 1; select the appropriate `--egl-device` on another host. Headless physics
uses the null viewer by default and does not require a working GL display.

Other preserved tasks:

```bash
.venv/bin/python -m newton_demo.cable --device cuda:0 --graph on
.venv/bin/python -m newton_demo.newton_earth.rollout --device cuda:0 --world-count 1
.venv/bin/python -m newton_demo.benchmark --task ur10 --device cuda:0
```

Use fresh output directories for new experiments. Run GPU jobs sequentially when
measuring throughput. See `RUNBOOK.md` for collection, surrogate training, CEM,
finite-difference comparisons, refinement and video export commands; see
`earth_throughput_report.md` for the extended throughput reproduction protocol.

## Validation and interpretation

```bash
# Quick CPU checks, including the UR10 command-line smoke run
.venv/bin/python -m pytest tests/test_smoke.py -k 'not cuda_graph' -q

# Articulated physics, geometry, hydraulics and surrogate checks
.venv/bin/python -m pytest tests/test_earth_articulated.py tests/test_articulated_leakage.py tests/test_articulated_reconciliation.py -q

# All regression checks; CUDA tests require the GPU environment
.venv/bin/python -m pytest -q
```

Simulation completion, numerical validity and task feasibility are distinct.
Inspect `valid_physics`, `feasible` and `failure_reasons` in articulated run metrics.
The existing optimized excavation paths **do not all pass the finer numerical
reference**: each of the four selected paths violates at least one constraint.
Individual-particle repeatability across world indices also misses its original
gate even where aggregate isolation checks pass. These are documented limitations,
not calibrated physical results. Hydraulic energy is an estimate, not measured
machine consumption.

The completed throughput study found its best tested batch at 40 worlds,
0.6962 rollouts/s, with a lower plateau at 48–256 worlds. This applies to that
recorded workload and machine, not to every Newton simulation. The report explains
timing scope, hardware reference tests and profiler limitations.

## Repository contents and results

```text
src/newton_demo/       Simulation, control, analysis and visualization
configs/              Reproducible SI-unit experiment settings
tests/                Analytical, accounting and CPU/GPU regression checks
scripts/              Experiment runners, profiling and artifact validation
SPECS/                Research specifications, including planned work
TASKS/                Incremental implementation plans
docs/                 Physical equations and model assumptions
assets/               Asset provenance; no downloaded robot models
licenses/             Preserved upstream licenses and attribution
```

Start with `ARCHITECTURE.md`, `RUNBOOK.md`, and these study documents:

- `report.md`: pendulum, UR10 and cable study.
- `newton_earth_report.md`: prescribed-bucket study.
- `earth_articulated_report.md`: corrected articulated study and its limitations.
- `docs/earth_articulated_physics.md`: dynamics, coupling and hydraulic equations.
- `earth_throughput_report.md`: A100 measurements and reproduction commands.
- `PROGRESS.md`: implementation history and unresolved issues.

**Generated artifacts are not included in Git.** Datasets, model checkpoints,
figures, raw measurements, videos, profiler traces and execution logs live under
ignored `results/` or other output directories. Paths in the reports refer to the
original local artifacts; reproduce them with the documented commands. Commands
that summarize or validate saved studies require those generated artifacts first.
The source checkout alone does not contain the original experiment evidence.

Corrected articulated results use `results/earth_articulated_corrected/`.
`results/earth_articulated/` and `earth_articulated_report_pre_rewind.md` describe
the superseded pre-correction study and must not be used as accepted evidence.
Local agent installations and instruction files are also excluded from Git.

## Attribution and licensing

Upstream-derived files retain Newton's Apache-2.0 notices and license text in
`licenses/`. `THIRD_PARTY_NOTICES.md` identifies adaptations and external assets;
`assets/ASSET_SOURCES.md` records why the excavator uses original procedural
geometry. Downloaded inspection copies, third-party meshes and proprietary
excavator assets are not distributed here. No repository-wide license has been
declared for the original project code.
