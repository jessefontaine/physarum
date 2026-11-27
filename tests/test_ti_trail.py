import numpy as np
import pytest
from numpy.testing import assert_allclose

from physarum.params import TrailParams
from physarum.trail import TrailMap
from physarum.ti_simulation import TiTrailMap

SIZE = (20, 30)  # non-square, so a swapped height and width shows up

@pytest.mark.parametrize("decay, diffusion", [(1.0, 0.0), (1.0, 1.0), (0.9, 0.3)])
def test_step_matches_numpy(decay, diffusion):
    params = TrailParams(decay_rate=decay, diffusion_rate=diffusion)
    start = np.random.default_rng(0).random(SIZE, dtype=np.float32)

    ref = TrailMap(SIZE, params)
    ref.grid = start.copy()

    ti_map = TiTrailMap(SIZE, params)
    ti_map.grid.from_numpy(start)

    for _ in range(5):          # several steps, so a broken swap shows up
        ref.step()
        ti_map.step()

    assert_allclose(ti_map.to_numpy(), ref.grid, rtol=1e-5, atol=1e-6)

def test_to_numpy_shape_and_dtype():
    ti_map = TiTrailMap(SIZE, TrailParams(decay_rate=1.0, diffusion_rate=0.0))
    out = ti_map.to_numpy()
    assert out.shape == SIZE
    assert out.dtype == np.float32


def test_uniform_grid_only_decays():
    """A constant grid stays constant under blur, edges included, and only decays."""
    ti_map = TiTrailMap(SIZE, TrailParams(decay_rate=0.5, diffusion_rate=1.0))
    ti_map.grid.from_numpy(np.ones(SIZE, dtype=np.float32))
    ti_map.step()
    assert_allclose(ti_map.to_numpy(), 0.5, rtol=1e-6)


@pytest.mark.parametrize(
    "field, new_value",
    [("decay_rate", 0.5), ("diffusion_rate", 0.8)],
)
def test_live_param_change_takes_effect(field, new_value):
    """Changing params between steps changes the next step, like the NumPy version."""
    params = TrailParams(decay_rate=0.9, diffusion_rate=0.3)
    start = np.random.default_rng(1).random(SIZE, dtype=np.float32)

    ref = TrailMap(SIZE, TrailParams(decay_rate=0.9, diffusion_rate=0.3))
    ref.grid = start.copy()
    ti_map = TiTrailMap(SIZE, params)
    ti_map.grid.from_numpy(start)

    # one step at the old value, so the kernels are compiled before the change
    ref.step()
    ti_map.step()

    setattr(params, field, new_value)
    setattr(ref.params, field, new_value)
    ref.step()
    ti_map.step()

    assert_allclose(ti_map.to_numpy(), ref.grid, rtol=1e-5, atol=1e-6)
