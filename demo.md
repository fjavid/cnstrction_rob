# Five-minute Newton robotics demo

Use `report.md` for the measurements and `results/final/plots/` for the figures.
The saved animations work on this headless machine. The live viewer requires a display.

## 0:00–0:40 — The problem and the implementation

Explain the two tasks. UR10 exercises rigid-body control and parallel simulation.
Franka exercises cable contact, inverse kinematics, and coupling between MuJoCo
Warp and VBD. Both use Newton and NVIDIA Warp, with pinned releases and saved
configurations. Model construction, control, simulation, measurement, and plotting
are separate small modules.

## 0:40–1:20 — Check numerical behavior

Show `results/final/plots/pendulum_convergence.png`.
The Featherstone pendulum error decreases approximately in proportion to the
physics step. Explain that this validates the pendulum setup and integration
measurement. UR10 uses the MuJoCo Warp backend.

Show `results/final/plots/ur10_accuracy.png`.
UR10 control stays at 50 Hz during the time-step sweep. Its measured tracking
error changes little over this range. Error bars show variation over seeded
reference phases.

## 1:20–2:10 — Show scaling and explain the timing

Show `results/final/plots/ur10_scaling.png` and the throughput table in `report.md`.
Compare eager execution and CUDA graph replay at the same world count. Then
increase the number of worlds. Distinguish total world throughput from the
latency of a control frame across the whole batch.

Explain that compilation, capture, first graph launches, and warm-up are outside
measurement. GPU synchronization brackets timing, and trajectories stay on the
device until measurement finishes. Nsight summaries are in `results/final/profile/`.

## 2:10–4:15 — Diagnose the release failure

Play `results/final/plots/cable_failure.gif`, then `cable_success.gif`.
The first is the original-parameter baseline. The second changes friction to 0.2.
Show how the baseline gets close to the target before release, then moves away
during retraction. Compare the end-effector tracking and cable midpoint traces.

Show `cable_sensitivity.png` and `cable_perturbations.png` and quote the measured
success counts from `report.md`. Explain the placement, actual finger opening,
resting-height, clearance, and settling criteria. The comparison changes global
contact friction while holding the trajectory, control rate, geometry, and other
material parameters fixed.

For a live demonstration on a machine with a display,

```bash
.venv/bin/python -m newton_demo.cable --device cuda:0 --graph on --friction 0.2 --viewer
```

For a short headless UR10 run,

```bash
.venv/bin/python -m newton_demo.ur10 --device cuda:0 --graph on --world-count 64 --duration 1
```

## 4:15–5:00 — Explain what the customer can reproduce

Point to the exact commands in `report.md`, the JSON configurations, and the CSV
results. Explain the bidirectional lagged proxy coupling and the limited contact
measurements. The friction result applies to this simulated scene. Physical
friction, cable material properties, and real-robot transfer need measured ground
truth. End with the recommended simulation setting and the follow-up evidence
needed by a solver maintainer.
