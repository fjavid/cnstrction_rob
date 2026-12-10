"""Capture separate CUDA diagnostic profiles with recorded command exit status."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from newton_demo.earth_articulated.config import load_config
from study_articulated_throughput import SCRIPT_SHA256, write


def main(args):
    for worlds in [int(n) for n in args.worlds.split(',')]:
        directory = args.output/f'n{worlds}'
        status_path = directory/'status.json'
        if not status_path.exists():
            assert not directory.exists() or not any(directory.iterdir()), f'Preserve partial profile before retry: {directory}'
            directory.mkdir(parents=True, exist_ok=True)
            command = ['nsys', 'profile', '--trace=cuda,nvtx,osrt', '--sample=none', '--cpuctxsw=none',
                '--capture-range=cudaProfilerApi', '--capture-range-end=stop', '--cuda-graph-trace=node',
                '-o', str(directory/'profile'), sys.executable, '-u', 'scripts/study_articulated_throughput.py',
                'worker', '--worlds', str(worlds), '--profile', '--config', args.config, '--output', str(directory/'run')]
            with (directory/'nsys.log').open('w') as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            write(status_path, {'command': command, 'returncode': result.returncode})
        status = json.loads(status_path.read_text())
        assert status['returncode'] == 0, f'Failed profile retained in {directory}'
        measured = json.loads((directory/'run'/'measurement.json').read_text())
        expected = load_config(args.config)
        expected['simulation'].update(world_count=worlds, cuda_graph=True)
        expected['visualization']['viewer'] = 'null'
        assert measured['profiled'] and measured['script_sha256'] == SCRIPT_SHA256
        assert measured['result']['config'] == expected
        assert all(m['valid_physics'] and m['feasible'] for m in measured['result']['metrics'])
        if not (directory/'profile.sqlite').exists():
            command = ['nsys', 'export', '--type', 'sqlite', '--output', str(directory/'profile.sqlite'), str(directory/'profile.nsys-rep')]
            with (directory/'export.log').open('w') as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            write(directory/'export_status.json', {'command': command, 'returncode': result.returncode})
            assert result.returncode == 0
        print(f'Profile complete: {worlds} worlds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/earth_throughput/profiles'))
    parser.add_argument('--worlds', default='1,32,40,48,128')
    parser.add_argument('--config', default='configs/earth_articulated/benchmark.json')
    main(parser.parse_args())
