import numpy as np
import pytest
import taichi as ti
from numpy.testing import assert_allclose

from physarum.colormaps import CYCLE, lut
from physarum.ti_simulation import Colorizer

H, W = 3, 5  # non-square, so a swapped height and width shows up


def _trail(values: np.ndarray) -> ti.ScalarField:
    f = ti.field(ti.f32, shape=values.shape)
    f.from_numpy(values.astype(np.float32))
    return f


def _expected(values: np.ndarray, cmap: str, vmax: float) -> np.ndarray:
    """Reference in numpy: canvas layout is [x, y] with y up."""
    idx = np.round(np.clip(values / vmax, 0, 1) * 255).astype(int)
    rgb = lut(cmap)[idx].astype(np.float32) / 255
    return rgb[::-1].transpose(1, 0, 2)


def test_image_shape_is_width_by_height():
    c = Colorizer(size=(H, W), cmap=CYCLE[0], vmax=1.0)
    assert c.image.shape == (W, H)
    assert c.lut.shape == (256,)


@pytest.mark.parametrize("cmap", CYCLE)
def test_lut_matches_colormap(cmap):
    c = Colorizer(size=(H, W), cmap=cmap, vmax=1.0)
    assert_allclose(c.lut.to_numpy(), lut(cmap) / 255, atol=1e-6)


def test_set_cmap_swaps_lut():
    c = Colorizer(size=(H, W), cmap=CYCLE[0], vmax=1.0)
    c.set_cmap(CYCLE[1])
    assert c.cmap == CYCLE[1]
    assert_allclose(c.lut.to_numpy(), lut(CYCLE[1]) / 255, atol=1e-6)


def test_paint_matches_numpy_reference():
    values = np.random.default_rng(0).random((H, W)) * 2
    c = Colorizer(size=(H, W), cmap=CYCLE[0], vmax=1.5)
    c.paint(_trail(values))
    assert_allclose(c.image.to_numpy(), _expected(values, CYCLE[0], 1.5), atol=1e-6)


def test_paint_puts_row_zero_at_top():
    values = np.zeros((H, W))
    values[0, 0] = 1.0  # top-left cell
    c = Colorizer(size=(H, W), cmap="bone", vmax=1.0)
    c.paint(_trail(values))
    img = c.image.to_numpy()
    # canvas origin is bottom-left, so the top-left cell is x=0, y=H-1
    assert_allclose(img[0, H - 1], lut("bone")[255] / 255, atol=1e-6)
    assert_allclose(img[0, 0], lut("bone")[0] / 255, atol=1e-6)


def test_paint_clips_to_vmax_and_zero():
    values = np.array([[-1.0, 0.0, 0.5, 1.0, 9.0]] * H)
    c = Colorizer(size=(H, W), cmap="magma", vmax=1.0)
    c.paint(_trail(values))
    img = c.image.to_numpy()
    assert_allclose(img[0, 0], lut("magma")[0] / 255, atol=1e-6)
    assert_allclose(img[4, 0], lut("magma")[255] / 255, atol=1e-6)


def test_vmax_change_applies_on_next_paint():
    values = np.full((H, W), 0.5)
    c = Colorizer(size=(H, W), cmap="magma", vmax=1.0)
    c.paint(_trail(values))
    c.vmax = 0.5
    c.paint(_trail(values))
    assert_allclose(c.image.to_numpy()[0, 0], lut("magma")[255] / 255, atol=1e-6)
