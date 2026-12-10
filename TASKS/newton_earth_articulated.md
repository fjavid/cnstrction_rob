# Task: articulated NewtonEarth

## Source spec
`SPECS/newton_earth_articulated_plan.md` is authoritative. The previous
`SPECS/newton_earth_plan.md` supplies context; named uppercase extension plans
are not present. Active style: MVP. User authorizes the complete sequence.

## Overall goal
An actual dynamic three-joint excavator with two-way MPM feedback, geometric
hydraulic transmission and estimated pump energy, configurable spline search,
Newton recordings and measured optimization comparisons on the A100.

## Global constraints
Preserve all existing sources/results. Add `newton_demo.earth_articulated` and
separate configs/tests/results. Reuse common initialization/provenance/output,
soil/cavity geometry patterns and existing sampling/rendering utilities. Keep
packages in `.venv`. Do not upgrade physics dependencies or stage/commit/push.
No direct MPM differentiation, hydraulic calibration, MPC or commercial-machine
claim. Every candidate must pass actual articulated/hydraulic feasibility.

## Batches

### A. Asset decision, kinematics and unloaded machine
Status: complete; procedural geometry, CPU identities and actual air recording validated.
Inspect pinned candidate licenses/model geometry/inertias. Select original
procedural model if import rights or complexity are unsuitable. Add explicit
SI configuration, clamped splines with endpoint time constraints, a five-parameter
phase baseline, continuous-branch IK, FK, cylinder pin geometry and rigid scene.
Execute gravity/effort tracking in air and native Newton recording. Validate
inertias, FK/IK, spline derivatives/endpoints, reachability and cylinder Jacobian.

### B. Hydraulic actuation and coupled digging
Status: corrected proxy rewind/containment reviewed; GPU, physics, full reset and graph/eager checks pass. Individual particle trajectories differ across world indices; isolation and aggregate checks pass under a documented amendment. First study superseded for wall leakage.
First test quasi-static pressure/flow/energy identities; apply only delivered
pressure/torque-limited efforts. Log actual flows; reject flow violations (no
claim of a dynamic valve/pressure model). Couple supported MPM impulses through
MuJoCo body wrenches once per coupling interval. Check force/torque signs, static
load, feedback deviation, soil retention, mass balance and step sensitivity.
Review physics and hydraulic formulas independently before collecting data.

### C. GPU batches and diagnostic study
Status: corrected isolation/reset assessed, with explicit failed particle-label repeatability. Scaling 1–64 worlds and sensitivity complete; three invalid sensitivity cases preserved and excluded from accepted values. Earlier measurements remain superseded diagnostics.
Match rigid/soil world IDs; full and selective reset including caches. Test
overlapping-world isolation, repeatability, and graph/eager behavior if graphs
are used. Measure 1–64 worlds with >=3 repeats, synchronized timers/setup costs,
memory, and numerical sensitivity. Record any capacity failure or explicit
sequential fallback. Review batching and accounting independently.

### D. Articulated dataset and surrogate
Status: corrected K6/K8 128-call datasets and separate ensembles complete. Held-out errors, actual unsafe denominators and AD/FD checks recorded. Initial labels/checkpoints remain superseded and are not reused.
Generate a 32-trajectory pilot, inspect valid/feasible rates, then 128–256 samples.
Save physical labels and raw selected histories. Train a smooth ensemble with
train-only normalization/grouped splits, nonnegative outputs and held-out errors,
false-safe rate/disagreement. Separate checkpoints by spline dimension. Check
surrogate gradients by finite differences. Review labels/model independently.

### E. Constrained optimization and final deliverables
Status: complete. All ten corrected comparisons, data-only references and four refined checks complete. All four selected optimized paths fail a refined constraint; preserved as a limitation, not retuned. Reporting handles the invalid K8 nominal. All seven native exports are complete and decoded with a clean export exit. All 28 tests and artifact checks pass with clean process exits. Final Claude review is approved with no remaining blockers. Initial comparisons remain superseded.
Bounded multistart surrogate search with a documented weak nearest-data filter; Newton validation,
best true-feasible selection. Compare phase baseline, CEM and affordable Newton
finite differences with explicit total/offline/online costs and multiple seeds.
Evaluate a practical subset of spline counts. Record baseline/optimized motion
with native Newton viewer, metrics/plots/CSV, exact commands and limitations.
Fresh final review, fix blockers, run old and new regression tests.

Final reporting closure: show the fixed phase baseline in comparison figures;
include strict cavity versus inner-skin diagnostic counts and new-proposal
failure fractions. Attribute selected surrogate candidates to offline data,
Adam iterates or uniform supplements where reproducible from saved seeds.
Keep the original strict-cavity objective unchanged. After all timed physics,
export native videos, inspect representative digging/hold frames, decode every
video, rerun the full current test suite and save a final validation manifest.

Observed during corrected K8 checks: its N=1 nominal fails terminal wall
penetration (8.685 mm >6.25 mm), so its loss is null. Reporting now handles this infeasible own nominal without subtracting null:
it reports own-nominal feasibility explicitly and leaves improvement undefined.
Do not reinterpret its diagnostic mass/energy as an accepted baseline result.

## Review history
Four initial fresh review/fix rounds completed: geometry/hydraulics (`review1.md`),
coupling/COM and batching (`review2.md`), surrogate/optimizer source and empirical
results (`review3_source.md`, `review3_empirical.md`), and final source/results
(`review4_initial.md`, `review4_results.md`) under `results/earth_articulated/`.
The original empirical approval was withdrawn after discovering wall creep.

Corrected work received independent Codex coupling/batch/isolation checks and
actual Claude Sonnet correction, reconciliation, label, dataset and quantitative
reviews, saved under `results/earth_articulated_corrected/`. Quantitative review
found no numerical/source blocker; its request to lead with refined failures is
fixed. All seven media exports and clean process/test checks are complete. Final
Claude closure review is approved (`claude_final_closure_review.md`), with no
remaining blockers and explicit limits on numerical/physical claims.

## Final acceptance criteria
Actual coupled articulated motion and positive retained load; tested hydraulic
identities/limits and nonnegative estimated pump input; feasible Newton-validated
optimization comparisons; GPU evidence; native soil+machine recordings; complete
provenance, reproducible commands and honest unresolved numerical limitations.
