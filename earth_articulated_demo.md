# Articulated NewtonEarth: five-minute walkthrough

This is a working research pipeline with measured limitations. The dynamic
excavator, hydraulic estimates, surrogate optimization and native viewer are
implemented. Nominal-preset optimization improves the configured objective,
but none of the four selected optimized paths passes every limit at the finer
numerical preset. Use the [full report](earth_articulated_report.md) for evidence.

## 1. Watch actual coupled dynamics

Open the [baseline side view](results/earth_articulated_corrected/baseline/side_view/newton_excavation.mp4),
[baseline versus K6 surrogate](results/earth_articulated_corrected/baseline_vs_surrogate.mp4)
or [exploratory K8 recording](results/earth_articulated_corrected/optimized_k8/recording/newton_excavation.mp4).

The opaque bucket walls hide the payload from these cameras during the lifted
hold. Retention is checked from the saved particle coordinates in the
[baseline reconciliation](results/earth_articulated_corrected/baseline/mass_reconciliation.png)
and [surrogate reconciliation](results/earth_articulated_corrected/optimized_surrogate/mass_reconciliation.png)
figures; the videos alone do not establish containment. The HUD `cavity=` value
is occupancy at the displayed time, including while digging, not necessarily
terminal retained mass. The surrogate shows about 3.85 kg at 9.0 s, while its
verified end-of-hold value is 3.791 kg at 9.4 s.

The original procedural machine has boom, stick and bucket joints. A cubic
spline specifies cutting-lip x/z/pitch. Continuous IK, joint PD and gravity
compensation request torque; geometric cylinders limit delivered effort.
MuJoCo/Warp integrates actual motion, and Newton MPM returns soil forces and
torques. This is feedback tracking of an offline trajectory, not MPC or imposed
joint motion. Public assets were inspected; licensing/import issues motivated
the procedural model. Its parameters are assumptions, not commercial calibration.

Show [actual versus desired paths](results/earth_articulated_corrected/baseline/path_tracking.png).
Nominal maximum tracking error is 38.26 mm. Disabling soil feedback changes the
actual joints; that diagnostic also fails containment checks.

## 2. Define payload and estimated energy

The nominal cycle retains 2.117 kg strictly inside the cavity after a 2.8 s hold,
with 1,215 J estimated pump input. Another 0.788 kg lies near the inner wall
contact surfaces. The primary spec excludes those centers from payload; the
[separate accounting](results/earth_articulated_corrected/payload_definitions.png)
shows how the definition affects comparisons. MPM particles are numerical
material samples, not real soil grains.

Cylinder virtual work gives torque = transmission Jacobian transpose × force.
The pump estimate includes unequal cylinder areas, return pressure, meter-out
loads, shared supply pressure, valve margin and assumed efficiency. Ideal holding
with zero flow uses zero modeled pump energy. Real idle/leakage losses are omitted
by default. This is estimated hydraulic input, not measured hydraulic or fuel
consumption. See [hydraulic histories](results/earth_articulated_corrected/baseline/hydraulics.png).

## 3. Explain what is differentiable

A smooth PyTorch ensemble learns mass, estimated energy, force and constraint
metrics from actual articulated runs. Autograd differentiates the ensemble and
spline regularizer; it never differentiates Newton MPM or particle membership.
Autograd/finite-difference agreement checks the learned function, not true
physics gradients. The selected surrogate winners came from Adam iterates,
although each search also considered surrogate-ranked uniform supplements.

K6 held-out mass MAE is 0.246 kg; K8 is 0.300 kg. Feasibility predictions are
imperfect, and several failure modes have no prediction head. Every final
candidate must pass Newton checks. Ensemble spread and the sparse distance
filter do not supply a safety guarantee.

## 4. Compare the measured outcomes and costs

Each method receives 168 data/search calls plus eight single-world checks.
K6 mean objectives across three search seeds are -0.808 (surrogate), -0.826
(CEM) and -0.709 (Newton finite differences), versus nominal -0.384.
CEM slightly wins the mean comparison. Surrogate search takes about 307 s with
existing data/model, or 621 s including collection/training; CEM takes 603 s.
AD does not automatically win when the dataset cost is included.

The fixed phase path scores -1.048 and retains 5.083 kg at 1,920 J estimated
input, beating all nine optimized K6 paths. The exploratory K8 winner scores -1.123, with 4.640 kg at 1,588 J.
Its smaller reference-acceleration penalty changes the phase-versus-K8 ranking;
it is not the maximum-payload path. K8 uses a different nominal curve, separate
data and one search seed. Its unchanged nominal is itself numerically invalid.
See [the K6 comparison](results/earth_articulated_corrected/optimization_comparison.png).

## 5. Lead with the limitations when discussing realism

Final video inspection invalidated the first study: a missing lagged velocity
proxy correction allowed wall creep. The corrected model passes baseline
containment, static weight balance, full reset, graph/eager and neighbor-isolation
checks. The original particle-label repeatability check still fails; aggregate
world checks and isolation are reported separately.

The finer preset changes contact loads and feasibility. The selected CEM and
K8 paths fail tracking; K6 finite differences fail tracking and wall penetration;
the K6 surrogate path fails wall penetration. The finer nominal K6 baseline
passes. These are limits of the tested model/configuration, not evidence of
converged excavation physics or a calibrated machine. All failures remain in
the outputs. The next research step is stable contact and training at a validated
finer setting, before interpreting optimizer gains as robust physical gains.

The isolated A100 benchmark reaches its best measured throughput at 32 worlds,
about 11× the single-world rate; 64 worlds fit but are slower.

[Physical equations](docs/earth_articulated_physics.md) ·
[Reproducible commands](RUNBOOK.md) · [Progress and reviews](PROGRESS.md)
