"""Run isolated, sequential A100 searches; no concurrent physics or rendering."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path('results/earth_articulated_corrected'))
parser.add_argument('--spline-count', type=int, default=6)
parser.add_argument('--methods', default='surrogate,cem,finite_difference')
parser.add_argument('--seeds', default='3,7,19')
parser.add_argument('--resume', action='store_true', help='Skip completed summaries; keep the same configuration/checkpoint')
args = parser.parse_args()
checkpoint = args.root/f'surrogate_k{args.spline_count}'/'ensemble.pt'
assert checkpoint.exists(), checkpoint
for seed in map(int, args.seeds.split(',')):
    for method in args.methods.split(','):
        name = f'{method}_seed{seed}'
        output = args.root/f'optimization_k{args.spline_count}'/name
        if args.resume and (output/'summary.json').exists():
            summary = json.loads((output/'summary.json').read_text())
            assert summary['method'] == method and summary['seed'] == seed
            assert summary['config']['trajectory']['num_control_points'] == args.spline_count
            print('Existing completed result:', output, flush=True)
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        print('Starting', output, flush=True)
        with (output.parent/f'{name}.log').open('w') as log:
            subprocess.run([sys.executable, '-m', 'newton_demo.earth_articulated.optimize',
                '--checkpoint', str(checkpoint), '--method', method, '--seed', str(seed),
                '--output', str(output)], stdout=log, stderr=subprocess.STDOUT, check=True)
        summary = json.loads((output/'summary.json').read_text())
        print('Completed', name, 'verified:', summary['best'], flush=True)
