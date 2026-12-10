"""Reproduce the measured containment defect and correction from saved runs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.leakage import analyze_record


root = Path('results/earth_articulated_corrected')
cases = [
    (Path('results/earth_articulated/baseline'), 'Missing rewind: superseded', '--'),
    (Path('results/earth_articulated/leakage_investigation/rewind'), 'Rewind alone: floor/tracking failure', ':'),
    (root/'validation/coupled', 'Rewind + 5 ms + retuned PD: passes checks', '-'),
]
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
records = []
for directory, label, style in cases:
    config = json.loads((directory/'config.json').read_text())
    with np.load(directory/'trajectory.npz') as archive:
        data = {key: archive[key] for key in ['snapshot_times', 'particle_snapshots',
                'particle_masses', 'body_times', 'body_poses', 'cavity_mass']}
    evidence = analyze_record(data, config)
    events = sorted(evidence['events'], key=lambda row: row['first_observed_time_s'])
    times = [evidence['sampled_hold_start_s']]+[row['first_observed_time_s'] for row in events]+[evidence['last_sample_s']]
    cumulative = np.r_[0., np.cumsum([row['mass_kg'] for row in events]), evidence['hold_closed_wall_crossing_mass_kg']]
    axes[0].plot(data['body_times'], data['cavity_mass'][:, 0], style, label=label)
    axes[1].step(times, cumulative, style, where='post', label=label)
    records.append({'run': str(directory), 'label': label, 'evidence': evidence})
axes[0].axvline(6.6, color='gray', lw=1, label='Final hold begins')
axes[0].set(xlabel='Simulation time [s]', ylabel='Strict cavity mass [kg]')
axes[1].set(xlabel='Simulation time [s]', ylabel='Observed closed-wall passage [kg]')
axes[0].legend(fontsize=8)
fig.suptitle('Actual saved simulations; sampled hold evidence, not proof of all-time containment')
fig.tight_layout()
fig.savefig(root/'containment_correction.png', dpi=150)
plt.close(fig)
write_json(root/'containment_correction.json', {'records': records,
    'scope': 'The accepted case also changes timestep and controller gains; this is not a single-factor performance comparison.'})
