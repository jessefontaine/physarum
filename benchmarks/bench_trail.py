"""Benchmark one trail-map step (diffuse + decay): NumPy vs Taichi.

Run with: uv run python benchmarks/bench_trail.py
"""

import time

import numpy as np
import taichi as ti

from physarum.params import TrailParams
from physarum.ti_simulation import TiTrailMap
from physarum.trail import TrailMap

ti.init(arch=ti.gpu)  # no debug: bounds checks slow every access
print(f"Taichi backend: {ti.lang.impl.current_cfg().arch}")

# parameters
params = TrailParams(decay_rate=0.95, diffusion_rate=0.3)
size = (2000, 2000)
n_steps = 100
n_repeats = 5

# same random start for both, so they do the same work as a running simulation
start = np.random.default_rng(0).random(size, dtype=np.float32)


def bench(step, sync=lambda: None) -> float:
    """Best time per step over n_repeats runs, in milliseconds."""
    step()  # warm-up (compiles Taichi kernels)
    sync()
    best = float("inf")
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        for _ in range(n_steps):
            step()
        sync()  # Taichi kernels return before the GPU finishes
        best = min(best, time.perf_counter() - t0)
    return best / n_steps * 1000


tm_np = TrailMap(size, params)
tm_np.grid = start.copy()
ms_np = bench(tm_np.step)

tm_ti = TiTrailMap(size, params)
tm_ti.grid.from_numpy(start)
ms_ti = bench(tm_ti.step, ti.sync)

print(f"grid {size[0]}x{size[1]}, best of {n_repeats} x {n_steps} steps")
print(f"numpy : {ms_np:8.3f} ms/step")
print(f"taichi: {ms_ti:8.3f} ms/step  ({ms_np / ms_ti:.1f}x faster)")
