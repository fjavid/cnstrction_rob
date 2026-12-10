# NewtonEarth: a three-minute walkthrough

**0:00–0:45 — show the physical experiment.** Open the
[baseline GIF](results/newton_earth/baseline/excavation.gif).
“This is Newton's implicit MPM solver: material points transfer state to a
grid for the contact/stress solve and then move with the updated field. An
open bucket follows a smooth prescribed digging motion. Reaction impulses
give force, torque, and work. The retained-mass metric counts only particles
inside the lifted cavity. There is no excavator dynamics or hydraulic model.”

**0:45–1:15 — show parallelization.** Open the
[GPU scaling plot](results/newton_earth/benchmark/scaling.png).
“Each world has independent soil and colliders. Complete resets include MPM
history, not just particle positions. Neighbor perturbations do not affect
the untouched world. On this A100, 32 worlds give 2.816 trajectories per second
and 10.42 times the measured serial throughput. Going to 64 is slower; I have
not established a kernel bottleneck from profiling.”

**1:15–2:15 — show the differentiable inverse problem.** Open
[held-out predictions](results/newton_earth/surrogate/heldout_predictions.png),
then the [optimization comparison](results/newton_earth/optimization/comparison.png)
and [optimized GIF](results/newton_earth/optimization/surrogate/best/excavation.gif).
“128 Newton trajectories train a small smooth MLP from depth, angle, and drag
distance to mass, work, and force. Autograd passes through that MLP, not the
MPM solver. I optimize bounded parameters, check candidate trajectories in
Newton, and compare against CEM and Newton finite differences at 145 physics
calls each. The surrogate's verified payload rises from 0.347 to 0.991 kg,
but work and peak force also increase. Dataset and training costs are included.
For this small search, CEM achieves a better verified objective than the
surrogate optimizer.”

**2:15–3:00 — explain what remains uncertain.** Open
[numerical sensitivity](results/newton_earth/benchmark/sensitivity.png) and
[refined comparison](results/newton_earth/optimization/refined_comparison.png).
“Payload is not grid-converged, and small changes to the strict cavity boundary
affect its value. A 20 ms step leaked a particle through the floor and was
rejected even though all values stayed finite. The refined setup also reverses
the optimizer ranking: the surrogate trajectory now scores highest. These are useful capability
and limitation findings, not calibrated construction predictions. The next
physics work is contact resolution and material calibration. Actual MPC would
need a transition model plus feedback; a terminal-outcome surrogate is not enough.”

Exact values, definitions, costs and reproduction commands are in the
[report](newton_earth_report.md). `bash scripts/run_newton_earth.sh` repeats the
study; `.venv/bin/python -m pytest -q` runs old and new regression checks.
