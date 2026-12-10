"""Separate dense-compute/copy reference tests, never concurrent with physics.

These measure available hardware on simple library workloads. Their rates do
not estimate MPM FLOPS, bandwidth, or the fraction of peak used by the simulator.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import cupy as cp
import numpy as np
import psutil
import torch
from cupy.cuda import cublas


def measured_seconds(operation, device, repeats, iterations):
    for _ in range(3): operation()
    if device == 'cuda': cp.cuda.get_current_stream().synchronize()
    samples = []
    for _ in range(repeats):
        if device == 'cuda':
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            for _ in range(iterations): operation()
            end.record(); end.synchronize()
            elapsed = cp.cuda.get_elapsed_time(start, end)/1000
        else:
            start = time.perf_counter()
            for _ in range(iterations): operation()
            elapsed = time.perf_counter()-start
        samples.append(elapsed/iterations)
    return samples


def main(args):
    gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    assert 'A100-SXM4-40GB' in gpu_name, 'Vendor comparison targets the specified A100 40 GB SXM'
    torch.set_num_interop_threads(1)
    rows = []
    for threads in [1, 6, 12]:
        assert threads <= len(psutil.Process().cpu_affinity())
        torch.set_num_threads(threads)
        n = args.cpu_size
        a, b, out = [torch.ones((n, n), dtype=torch.float32) for _ in range(3)]
        seconds = measured_seconds(lambda: torch.mm(a, b, out=out), 'cpu', args.repeats, 3)
        assert torch.all(out == n).item()
        rows.append({'kind': 'cpu_fp32_gemm', 'threads': threads, 'matrix_size': n,
                     'seconds': seconds, 'median_tflops': 2*n**3/statistics.median(seconds)/1e12})
    n = args.gpu_size
    a, b, out = [cp.ones((n, n), dtype=cp.float32, order='F') for _ in range(3)]
    handle = cp.cuda.device.get_cublas_handle()
    cublas.setStream(handle, cp.cuda.get_current_stream().ptr)
    cublas.setPointerMode(handle, 0)  # CUBLAS_POINTER_MODE_HOST
    cublas.setMathMode(handle, 2)  # CUBLAS_PEDANTIC_MATH, CUDA cublas_api.h; excludes TF32
    assert cublas.getMathMode(handle) == 2
    alpha, beta = np.array(1, dtype=np.float32), np.array(0, dtype=np.float32)
    def sgemm():
        cublas.sgemm(handle, 0, 0, n, n, n, alpha.ctypes.data, a.data.ptr, n,
                     b.data.ptr, n, beta.ctypes.data, out.data.ptr, n)
    seconds = measured_seconds(sgemm, 'cuda', args.repeats, 5)
    assert cp.all(out == n).item()
    rows.append({'kind': 'gpu_fp32_gemm', 'matrix_size': n, 'tf32': False, 'cublas_math_mode': 'CUBLAS_PEDANTIC_MATH (2)',
                 'seconds': seconds, 'median_tflops': 2*n**3/statistics.median(seconds)/1e12})
    del a, b, out
    cp.get_default_memory_pool().free_all_blocks()
    size_bytes = args.copy_mib*2**20
    source = cp.ones(size_bytes//4, dtype=cp.float32)
    destination = cp.empty_like(source)
    def copy():
        cp.cuda.runtime.memcpyAsync(destination.data.ptr, source.data.ptr, size_bytes,
                                    cp.cuda.runtime.memcpyDeviceToDevice, cp.cuda.get_current_stream().ptr)
    seconds = measured_seconds(copy, 'cuda', args.repeats, 20)
    assert cp.array_equal(source, destination).item()
    rows.append({'kind': 'gpu_device_copy', 'payload_bytes': size_bytes, 'seconds': seconds,
                 'median_payload_gb_s': size_bytes/statistics.median(seconds)/1e9,
                 'median_read_plus_write_gb_s': 2*size_bytes/statistics.median(seconds)/1e9,
                 'traffic_definition': 'One full read plus one full write; 512 MiB buffers exceed the 40 MB A100 L2. Copy-engine/library workload, not MPM traffic.'})
    result = {'torch': torch.__version__, 'cupy': cp.__version__, 'cuda_runtime': cp.cuda.runtime.runtimeGetVersion(),
              'cublas_version': cublas.getVersion(handle), 'gpu': gpu_name, 'affinity': psutil.Process().cpu_affinity(),
              'torch_build': torch.__config__.show(), 'repeats': args.repeats,
              'rows': rows, 'scope': __doc__}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    vendor_path = args.output.parent/'vendor_capacity.json'
    if not vendor_path.exists():
        vendor = {'vendor_nominal_fp32_tflops': 19.5, 'vendor_nominal_scalar_fp64_tflops': 9.7,
                  'vendor_nominal_hbm_bandwidth_gb_s': 1555,
                  'references': ['https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf'],
                  'scope': 'A100 40 GB SXM vendor peaks; not achieved physics FLOPS or bandwidth.'}
        vendor_path.write_text(json.dumps(vendor, indent=2)+'\n')
    for row in rows: print({k: v for k, v in row.items() if k != 'seconds'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/earth_throughput/capacity_calibration.json'))
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--cpu-size', type=int, default=4096)
    parser.add_argument('--gpu-size', type=int, default=8192)
    parser.add_argument('--copy-mib', type=int, default=512)
    main(parser.parse_args())
