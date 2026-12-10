"""Plot terminal cavity membership and shallow contact penetration from saved states."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from newton_demo.earth_articulated.kinematics import rotate_y
from newton_demo.earth_articulated.reconciliation import classify_bucket
from newton_demo.earth_articulated.scene import bucket_boxes


def plot(run):
    run = Path(run)
    config = json.loads((run/'config.json').read_text())
    metric = json.loads((run/'metrics.json').read_text())['metrics'][0]
    with np.load(run/'trajectory.npz') as data:
        points, masses = data['final_particles'][0], data['particle_masses'][0]
        pose = data['body_poses'][-1, 0, 2]
    local = rotate_y(points-pose[:3], -2*np.arctan2(pose[4], pose[6]))
    cavity, wall, depths = classify_bucket(points, pose, config)
    selected = points[:, 2] > config['soil']['wall_height_m']
    length, _, height = config['excavator']['bucket_size_m']
    pin = np.array([length, 0, height])
    boxes = bucket_boxes(config)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, horizontal, faces in [(axes[0], 0, [0, 1]), (axes[1], 1, [0, 2, 3])]:
        for face in faces:
            center, half = np.asarray(boxes[face][0])-pin, np.asarray(boxes[face][1])
            ax.add_patch(Rectangle((center[horizontal]-half[horizontal], center[2]-half[2]),
                2*half[horizontal], 2*half[2], facecolor='.85', edgecolor='.4'))
        for mask, color, label in [(cavity, 'seagreen', 'Strict cavity'), (wall, 'darkorange', 'Wall-band centers')]:
            subset = selected & mask
            ax.scatter(local[subset, horizontal], local[subset, 2], s=9, color=color, alpha=.65, label=label)
        ax.set(xlabel=f"Bucket-local {'x' if horizontal == 0 else 'y'} (m)", ylabel='Bucket-local z (m)',
               aspect='equal', title='Centers above soil-wall height')
    axes[0].legend(fontsize=8)
    penetration = metric['mass_reconciliation']['wall_penetration']
    upper = max(penetration['tolerance_m'], penetration['maximum_depth_m'], 1e-6)*1100
    axes[2].hist(depths[wall]*1000, weights=masses[wall], bins=np.linspace(0, upper, 26),
                 color='darkorange', edgecolor='white')
    axes[2].axvline(penetration['tolerance_m']*1000, ls='--', color='crimson', label='Configured rejection limit')
    axes[2].set(xlabel='Center depth inside wall slab (mm)', ylabel='Particle mass (kg)', title='All wall-band centers')
    axes[2].legend(fontsize=8)
    status = '' if metric['feasible'] else 'INFEASIBLE diagnostic | '
    fig.suptitle(status+f"Final strict cavity {metric['retained_mass_kg']:.3f} kg; wall-band {penetration['mass_kg']:.3f} kg; "
                 f"maximum wall depth {1000*penetration['maximum_depth_m']:.3f} mm\n"
                 'Particle-center accounting at final time; shallow contact penetration is excluded from payload', fontsize=11)
    fig.tight_layout()
    fig.savefig(run/'mass_reconciliation.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('results/earth_articulated_corrected/baseline'))
    plot(parser.parse_args().run)
