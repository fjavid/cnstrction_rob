"""Export verified trajectories and native Newton comparison videos."""

import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

from newton_demo.common import write_json
from .plots import plot_run


def decoded_frames(executable, path):
    """Decode the entire movie; a valid but shortened MP4 is incomplete too."""
    result = subprocess.run([executable, '-v', 'error', '-nostats', '-i', str(path),
        '-f', 'null', '-', '-progress', 'pipe:1'], check=True, capture_output=True, text=True)
    return int([line.split('=', 1)[1] for line in result.stdout.splitlines() if line.startswith('frame=')][-1])


def render_recording(command, run, output, executable):
    """Resume an interrupted export of these unchanged saved states/settings."""
    import numpy as np
    digest = hashlib.sha256((run/'trajectory.npz').read_bytes()).hexdigest()
    with np.load(run/'trajectory.npz') as data:
        expected_frames = len(data['snapshot_times'])
    try:
        source = json.loads((output/'source.json').read_text())
        recording = json.loads((output/'recording.json').read_text())
        if (source['sha256'] == digest and recording['frames'] == expected_frames
                and decoded_frames(executable, output/'newton_excavation.mp4') == expected_frames):
            print('Reusing complete verified recording:', output, flush=True)
            return
    except (FileNotFoundError, json.JSONDecodeError, KeyError, IndexError, subprocess.CalledProcessError):
        pass
    print('Rendering:', output, flush=True)
    subprocess.run(command, check=True)
    assert decoded_frames(executable, output/'newton_excavation.mp4') == expected_frames


def export(root):
    import imageio_ffmpeg
    root = Path(root)
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    candidates = []
    for path in sorted((root/'optimization_k6').glob('*/summary.json')):
        summary = json.loads(path.read_text())
        if summary['best'] is not None:
            candidates.append((path, summary))
    assert len(candidates) == 9, 'Complete the three-method, three-seed K6 cohort first'
    selections = {
        'optimized_surrogate': min((item for item in candidates if item[1]['method'] == 'surrogate'), key=lambda item: item[1]['best']['loss']),
        'optimized_best_k6': min(candidates, key=lambda item: item[1]['best']['loss']),
    }
    exploratory = []
    for path in sorted((root/'optimization_k8').glob('*/summary.json')):
        summary = json.loads(path.read_text())
        if summary['best'] is not None:
            exploratory.append((path, summary))
    if exploratory:
        selections['optimized_k8'] = min(exploratory, key=lambda item: item[1]['best']['loss'])
    manifest = []
    for name, (path, summary) in selections.items():
        destination = root/name
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ['config.json', 'metrics.json', 'trajectory.npz', 'parameters.json']:
            shutil.copy2(path.parent/'best'/filename, destination/filename)
        selection = {'source_summary': str(path.resolve()), 'method': summary['method'], 'search_seed': summary['seed'],
            'selection': f"Lowest common-N=1 verified feasible objective among completed K{summary['config']['trajectory']['num_control_points']} searches in this category; selected-run demo, not an average outcome or a refined-resolution validation",
            'metrics': summary['best'], 'new_physics_calls_for_export': 0}
        write_json(destination/'selection.json', selection)
        plot_run(destination)
        command = [sys.executable, '-m', 'newton_demo.earth_articulated.cli', 'replay',
                   '--run', str(destination), '--viewer', 'gl', '--record']
        # Keep each native GL context in its own process. Interrupted exports
        # are resumed using source hashes and complete decoded recordings.
        render_recording(command, destination, destination/'recording', executable)
        if name == 'optimized_surrogate':
            render_recording(command+['--side'], destination, destination/'side_view', executable)
        manifest.append(dict(selection, destination=str(destination)))
    baseline = root/'baseline'/'recording'/'newton_excavation.mp4'
    optimized = root/'optimized_surrogate'/'recording'/'newton_excavation.mp4'
    # Both native recordings use the same camera, stored timestamps and 20 FPS.
    left = json.loads((baseline.parent/'recording.json').read_text())
    right = json.loads((optimized.parent/'recording.json').read_text())
    assert (left['frames'], left['fps']) == (right['frames'], right['fps'])
    combined = root/'baseline_vs_surrogate.mp4'
    subprocess.run([executable, '-y', '-loglevel', 'error', '-i', str(baseline), '-i', str(optimized),
        '-filter_complex', 'hstack=inputs=2', '-c:v', 'libx264', '-crf', '21', '-pix_fmt', 'yuv420p',
        '-an', '-shortest', str(combined)], check=True)
    videos = [baseline, root/'baseline'/'side_view'/'newton_excavation.mp4', combined]
    for name in selections:
        videos.append(root/name/'recording'/'newton_excavation.mp4')
    videos.append(root/'optimized_surrogate'/'side_view'/'newton_excavation.mp4')
    decoded = []
    for path in videos:
        frames = decoded_frames(executable, path)
        assert frames == left['frames'], f'Incomplete recording: {path}'
        decoded.append({'path': str(path), 'bytes': path.stat().st_size, 'frames': frames, 'full_decode_passed': True})
    write_json(root/'delivery.json', {'selected_runs': manifest, 'videos': decoded,
        'comparison_video': {'path': str(combined), 'left': 'unchanged nominal K6 baseline',
            'right': 'best verified K6 surrogate search', 'frames': left['frames'], 'fps': left['fps']},
        'new_physics_calls': 0, 'scope': 'Native Newton ViewerGL renders actual saved rigid/soil states; no generated or re-simulated motion. Energy remains an estimate.'})
    return manifest


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/earth_articulated_corrected'))
    export(parser.parse_args().root)
