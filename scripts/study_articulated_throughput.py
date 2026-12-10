"""Measure the unchanged articulated simulator; GPU jobs run sequentially.

Telemetry runs in a separate process. Simulation windows match Environment.run,
including reset and excluding reference preparation and host metric copies.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def command_output(command):
    result = subprocess.run(command, capture_output=True, text=True)
    return {'command': command, 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr}


def inventory(root):
    import psutil
    import pynvml as nv
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    memory = nv.nvmlDeviceGetMemoryInfo(handle)
    result = {'utc': datetime.now(timezone.utc).isoformat(),
        'gpu_name': nv.nvmlDeviceGetName(handle), 'gpu_memory_bytes': memory.total,
        'gpu_power_limit_w': nv.nvmlDeviceGetPowerManagementLimit(handle)/1000,
        'gpu_max_sm_clock_mhz': nv.nvmlDeviceGetMaxClockInfo(handle, nv.NVML_CLOCK_SM),
        'cpu_logical_count': psutil.cpu_count(), 'cpu_presented_core_count': psutil.cpu_count(logical=False),
        'cpu_affinity': psutil.Process().cpu_affinity(), 'host_memory_bytes': psutil.virtual_memory().total,
        'commands': [command_output(c) for c in [['lscpu'], ['nvidia-smi', '-q'],
                     ['nsys', '--version'], ['ncu', '--version'], ['nsys', 'status', '--environment'],
                     ['nsys', 'profile', '--gpu-metrics-devices=help']]],
        'cgroups': {}, 'physics_source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in Path('src/newton_demo/earth_articulated').glob('*.py')},
        'scope': 'VM-visible CPU/RAM and assigned GPU, not the entire physical CPU host.'}
    group = Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
    for directory in [group, *group.parents]:
        if not str(directory).startswith('/sys/fs/cgroup'): continue
        result['cgroups'][str(directory)] = {name: (directory/name).read_text().strip()
            for name in ['cpu.max', 'cpu.stat', 'cpuset.cpus.effective', 'memory.max'] if (directory/name).exists()}
    write(root/'hardware.json', result)
    nv.nvmlShutdown()
    return result


def sample(path, pid=None, seconds=None, interval=.2):
    """Raw device and host samples; utilization is activity time, not peak FLOPS."""
    import psutil
    import pynvml as nv
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    target = psutil.Process(pid) if pid else None
    fields = ['monotonic_ns', 'gpu_busy_pct', 'gpu_memory_busy_pct', 'gpu_memory_mib',
              'gpu_power_w', 'sm_clock_mhz', 'memory_clock_mhz', 'temperature_c',
              'clock_event_reasons', 'host_busy_pct', 'host_steal_pct', 'host_memory_used_mib',
              'process_cpu_seconds', 'process_rss_mib', 'process_threads', 'compute_pids']
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    psutil.cpu_times_percent(interval=None)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        while seconds is None or time.monotonic()-started < seconds:
            if target:
                try:
                    if not target.is_running() or target.status() == psutil.STATUS_ZOMBIE: break
                    cpu = target.cpu_times()
                    target_values = [cpu.user+cpu.system, target.memory_info().rss/2**20, target.num_threads()]
                except psutil.NoSuchProcess:
                    break
            else:
                target_values = [None, None, None]
            utilization, memory = nv.nvmlDeviceGetUtilizationRates(handle), nv.nvmlDeviceGetMemoryInfo(handle)
            host = psutil.cpu_times_percent(interval=None)
            values = [time.monotonic_ns(), utilization.gpu, utilization.memory, memory.used/2**20,
                nv.nvmlDeviceGetPowerUsage(handle)/1000, nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM), nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
                nv.nvmlDeviceGetCurrentClocksEventReasons(handle),
                100-host.idle-getattr(host, 'iowait', 0)-getattr(host, 'steal', 0), getattr(host, 'steal', 0),
                psutil.virtual_memory().used/2**20, *target_values,
                ','.join(str(p.pid) for p in nv.nvmlDeviceGetComputeRunningProcesses(handle))]
            writer.writerow(dict(zip(fields, values))); stream.flush()
            time.sleep(interval)
    nv.nvmlShutdown()


def worker(args):
    import psutil
    process = psutil.Process()
    available = process.cpu_affinity()
    if args.cpus != 'all': process.cpu_affinity([int(n) for n in args.cpus.split(',')])
    # Set affinity before importing NumPy/Newton or initializing thread pools.
    import warp as wp
    from newton_demo.earth_articulated.config import load_config
    from newton_demo.earth_articulated.environment import Environment
    from newton_demo.earth_articulated.metrics import finite_json

    class ObservedEnvironment(Environment):
        """Only timing/profiler hooks; delegate every physics operation unchanged."""
        measuring = False

        def reset(self, world_mask=None):
            if self.measuring:
                self.completed_steps = 0
                self.window = {'start_ns': time.monotonic_ns()}
                self.cpu_start = process.cpu_times()
            super().reset(world_mask)

        def advance(self, step):
            if self.measuring and args.profile and step == round(args.profile_start/self.config['simulation']['mpm_dt_s']):
                import nvtx
                wp.synchronize_device(self.device)
                wp.cuda_profiler_start(self.device)
                nvtx.push_range('active_dig_window')
                self.profile_start_ns = time.monotonic_ns()
            super().advance(step)
            if self.measuring:
                self.completed_steps = step+1
                end = round(args.profile_start/self.config['simulation']['mpm_dt_s'])+args.profile_steps
                if args.profile and step+1 == end:
                    import nvtx
                    wp.synchronize_device(self.device)
                    self.profile_end_ns = time.monotonic_ns()
                    nvtx.pop_range()
                    wp.cuda_profiler_stop(self.device)

        def record(self):
            super().record()
            if self.measuring and self.completed_steps == self.coupling_steps:
                # Environment.run synchronizes immediately after this record too.
                wp.synchronize_device(self.device)
                self.window['end_ns'] = time.monotonic_ns()
                cpu_end = process.cpu_times()
                self.window['cpu_seconds'] = cpu_end.user+cpu_end.system-self.cpu_start.user-self.cpu_start.system

    config = load_config(args.config)
    config['simulation'].update(world_count=args.worlds, cuda_graph=args.graph == 'on')
    config['visualization']['viewer'] = 'null'
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output/'config.json', config)
    env = ObservedEnvironment(config)
    env.measuring = True
    start = time.monotonic()
    result = env.run()
    end_to_end = time.monotonic()-start
    window = env.window
    window['seconds'] = (window['end_ns']-window['start_ns'])/1e9
    window['cpu_core_equivalents'] = window['cpu_seconds']/window['seconds']
    window['cpu_full_vm_capacity_pct'] = 100*window['cpu_core_equivalents']/len(available)
    window['cpu_assigned_affinity_pct'] = 100*window['cpu_core_equivalents']/len(process.cpu_affinity())
    window['timer_relative_difference'] = abs(window['seconds']-result['wall_seconds'])/result['wall_seconds']
    assert window['timer_relative_difference'] < .005, 'Instrumented window must match original simulation timer'
    artifact = {'result': result, 'simulation_window': window, 'run_end_to_end_seconds': end_to_end,
        'affinity': process.cpu_affinity(), 'available_cpu_count': len(available), 'profiled': args.profile,
        'profile_start_simulation_s': args.profile_start if args.profile else None,
        'profile_steps': args.profile_steps if args.profile else None,
        'script_sha256': SCRIPT_SHA256,
        'timing_scope': result['timing'], 'end_to_end_scope': 'Environment.run incl reference prep, host copies, metrics and provenance; excludes process imports/setup and output write.'}
    write(args.output/'measurement.json', finite_json(artifact))
    if args.save_final:
        import numpy as np
        np.savez_compressed(args.output/'final_state.npz', q=env.state0.joint_q.numpy(),
            particles=env.soil_state.particle_q.numpy(), history=env.history.numpy())
    # Retain the CUDA context briefly so the sampler brackets the final boundary.
    # This dwell is outside both reported timers, even in the unmonitored control.
    time.sleep(.3)
    assert all(m['valid_physics'] and m['feasible'] for m in result['metrics']), 'Infeasible run; raw metrics retained'
    print(f'worlds={args.worlds} graph={args.graph} seconds={result["wall_seconds"]:.4f} feasible={len(result["metrics"])}', flush=True)


def check_case(output, case, config, expected_sources):
    from newton_demo.earth_articulated.config import load_config
    measured = json.loads((output/'measurement.json').read_text())
    expected = load_config(config)
    expected['simulation'].update(world_count=case['worlds'], cuda_graph=case['graph'] == 'on')
    expected['visualization']['viewer'] = 'null'
    assert measured['result']['config'] == expected, 'Worker did not use the frozen configuration'
    assert measured['script_sha256'] == SCRIPT_SHA256, 'Worker used a different measurement script'
    if expected_sources is not None:
        assert measured['result']['provenance']['articulated_source_sha256'] == expected_sources


def run_case(root, case, repeat, monitor=True, config='configs/earth_articulated/benchmark.json', expected_sources=None):
    name = f'{case["name"]}_r{repeat}'
    output = root/'runs'/name
    status_file = output/'status.json'
    if status_file.exists():
        previous = json.loads(status_file.read_text())
        assert previous['returncode'] == 0 and previous['sampler_returncode'] in [None, 0], f'Previous failure remains in {output}; inspect before continuing'
        assert previous['telemetry'] == monitor
        check_case(output, case, config, expected_sources)
        print('Reuse completed:', name, flush=True)
        return previous
    assert not output.exists() or not any(output.iterdir()), f'Partial run in {output}; preserve it separately before retrying'
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', __file__, 'worker', '--output', str(output),
               '--worlds', str(case['worlds']), '--graph', case['graph'], '--cpus', case['cpus'], '--config', str(config)]
    with (output/'run.log').open('w') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        sampler = None
        with (output/'sampler.log').open('w') as sample_log:
            if monitor:
                sampler = subprocess.Popen([sys.executable, '-u', __file__, 'sample', '--pid', str(child.pid),
                    '--output', str(output/'telemetry.csv')], stdout=sample_log, stderr=subprocess.STDOUT)
            returncode = child.wait()
            sampler_code = sampler.wait(timeout=10) if sampler else None
    status = {'case': case, 'repeat': repeat, 'command': command, 'returncode': returncode,
              'sampler_returncode': sampler_code, 'telemetry': monitor, 'directory': str(output)}
    if returncode != 0 or sampler_code not in [None, 0]:
        write(status_file, status)
        raise AssertionError(f'Failure retained in {output}')
    check_case(output, case, config, expected_sources)
    write(status_file, status)
    print('Completed:', name, flush=True)
    return status


def sweep(args):
    from newton_demo.earth_articulated.config import load_config
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if not (root/'hardware.json').exists(): inventory(root)
    if not (root/'idle_before.csv').exists(): sample(root/'idle_before.csv', seconds=30)
    frozen_config = load_config(args.config)
    frozen_path = (root/'frozen_config.json').resolve()
    if frozen_path.exists(): assert json.loads(frozen_path.read_text()) == frozen_config
    else: write(frozen_path, frozen_config)
    expected_sources = {Path(p).name: digest for p, digest in json.loads((root/'hardware.json').read_text())['physics_source_sha256'].items()}
    current = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src/newton_demo/earth_articulated').glob('*.py')}
    assert current == expected_sources, 'Physics changed after inventory'
    counts = [int(n) for n in args.counts.split(',')]
    cases = [{'name': f'graph_on_n{n}', 'worlds': n, 'graph': 'on', 'cpus': 'all', 'monitor': True} for n in counts]
    if args.controls:
        first_cpu = json.loads((root/'hardware.json').read_text())['cpu_affinity'][0]
        cases += [{'name': f'graph_off_n{n}', 'worlds': n, 'graph': 'off', 'cpus': 'all', 'monitor': True} for n in [1, 32]]
        cases += [{'name': 'one_cpu_n32', 'worlds': 32, 'graph': 'on', 'cpus': str(first_cpu), 'monitor': True},
                  {'name': 'unmonitored_n1', 'worlds': 1, 'graph': 'on', 'cpus': 'all', 'monitor': False}]
    rng = random.Random(20261206)
    schedule = []
    for repeat in range(args.repeats):
        order = cases.copy(); rng.shuffle(order)
        schedule.extend({'case': case, 'repeat': repeat} for case in order)
    protocol = {'seed': 20261206, 'schedule': schedule,
        'design': 'Randomized blocks, one independent process per cell; cached compilation/setup excluded from simulation rate.',
        'config': frozen_config, 'physics_source_sha256': expected_sources,
        'script_sha256': SCRIPT_SHA256,
        'telemetry_boundary_dwell_s': .3, 'dwell_scope': 'Outside reported simulation and Environment.run timers.'}
    if (root/'protocol.json').exists():
        assert json.loads((root/'protocol.json').read_text()) == protocol, 'Resume the exact frozen protocol'
    else: write(root/'protocol.json', protocol)
    for item in schedule:
        run_case(root, item['case'], item['repeat'], item['case']['monitor'], frozen_path, expected_sources)
    sample(root/'idle_after.csv', seconds=30)
    print('Sweep complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['inventory', 'sample', 'worker', 'sweep'])
    parser.add_argument('--output', type=Path, default=Path('results/earth_throughput'))
    parser.add_argument('--config', default='configs/earth_articulated/benchmark.json')
    parser.add_argument('--worlds', type=int, default=1)
    parser.add_argument('--graph', choices=['on', 'off'], default='on')
    parser.add_argument('--cpus', default='all')
    parser.add_argument('--pid', type=int)
    parser.add_argument('--seconds', type=float, default=None)
    parser.add_argument('--counts', default='1,16,24,32,40,48,64,96,128,256')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--controls', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--profile-start', type=float, default=3.)
    parser.add_argument('--profile-steps', type=int, default=20)
    parser.add_argument('--save-final', action='store_true')
    args = parser.parse_args()
    if args.mode == 'inventory': inventory(args.output)
    elif args.mode == 'sample': sample(args.output, args.pid, args.seconds)
    elif args.mode == 'worker': worker(args)
    else: sweep(args)
