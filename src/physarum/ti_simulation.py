import taichi as ti
import numpy as np
import numpy.typing as npt

from physarum.params import TrailParams


@ti.data_oriented
class TiTrailMap:
    def __init__(
        self,
        size: tuple[int, int],
        params: TrailParams,
    ) -> None:
        self.size = size
        self.params = params

        # create the fields
        self._grid: ti.ScalarField = ti.field(ti.f32, shape=self.size)
        self._next_grid: ti.ScalarField = ti.field(ti.f32, shape=self.size)

    @property
    def grid(self) -> ti.ScalarField:
        return self._grid

    def to_numpy(self) -> npt.NDArray[np.float32]:
        return self._grid.to_numpy(dtype=np.float32)

    def step(self) -> None:
        self._diffuse(self._grid, self._next_grid, self.params.diffusion_rate)
        self._grid, self._next_grid = self._next_grid, self._grid
        self._decay(self._grid, self.params.decay_rate)

    @ti.kernel
    def _diffuse(
        self,
        src: ti.template(),
        dst: ti.template(),
        rate: ti.f32,
    ):
        for i, j in src:
            total: ti.f32 = 0.0
            count: ti.i32 = 0

            # average kernel
            # unrolls itself at compile
            for di in ti.static(range(-1, 2)):
                for dj in ti.static(range(-1, 2)):
                    ni, nj = i + di, j + dj

                    # interpolation is nearest
                    ni = min(max(0, ni), self.size[0] - 1)
                    nj = min(max(0, nj), self.size[1] - 1)

                    total += src[ni, nj]
                    count += 1

            blurred: ti.f32 = total / count
            dst[i, j] = ti.math.mix(src[i, j], blurred, rate)

    @ti.kernel
    def _decay(
        self,
        src: ti.template(),
        rate: ti.f32,
    ):
        for i, j in src:
            src[i, j] *= rate