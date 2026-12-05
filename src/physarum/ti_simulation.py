from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import taichi as ti
from numpy.random import Generator, default_rng

from physarum.colormaps import lut
from physarum.params import AgentParams, SimParams, TrailParams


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

@ti.data_oriented
class TiAgents:
    def __init__(
        self,
        size: tuple[int, int],
        rng: Generator,
        params: AgentParams,
    ) -> None:
        self.size = size
        self.params = params
        self.rng = rng

        # create the agents
        self.ys = ti.field(ti.f32, shape=self.params.count)
        self.xs = ti.field(ti.f32, shape=self.params.count)
        self.heading = ti.field(ti.f32, self.params.count)

        # fill them with random starting positions
        self.ys.from_numpy(self.size[0] * self.rng.random(self.params.count, dtype=np.float32))
        self.xs.from_numpy(self.size[1] * self.rng.random(self.params.count, dtype=np.float32))
        self.heading.from_numpy(2 * np.pi * self.rng.random(self.params.count, dtype=np.float32))

    def step(self, trail: ti.ScalarField) -> None:
        p = self.params
        self._sense_turn_move(trail, p.sensor_distance, p.sensor_angle, p.turn_speed, p.step_size)
        self._deposit(trail, p.deposit_amount)

    @ti.func
    def _sense(
        self, 
        trail: ti.template(),
        y: ti.f32,
        x: ti.f32,
        angle: ti.f32,
        dist: ti.f32
    ) -> ti.f32:

        sy, sx = y + dist * ti.sin(angle), x + dist * ti.cos(angle)
        return trail[ti.i32(sy) % self.size[0], ti.i32(sx) % self.size[1]]

    @ti.kernel
    def _sense_turn_move(
        self, 
        trail: ti.template(), 
        dist: ti.f32, 
        angle: ti.f32, 
        turn: ti.f32, 
        step: ti.f32
    ):
        for a in self.heading:

            # select agent
            y = self.ys[a]
            x = self.xs[a]
            h = self.heading[a]

            # sense
            left = self._sense(trail, y, x, h + angle, dist)
            front = self._sense(trail, y, x, h, dist)
            right = self._sense(trail, y, x, h - angle, dist)

            # steer
            steer = 0.0
            if (left > front) & (left > right):
                steer = 1.0
            elif (right > front) & (right > left):
                steer = -1.0
            elif (front < left) & (front < right):
                steer = 1.0 if ti.random() < 0.5 else -1.0
            h = (h + steer * turn) % (2 * np.pi)

            # move
            y = (y + step * ti.sin(h)) % self.size[0]
            x = (x + step * ti.cos(h)) % self.size[1]

            # write back into fields
            self.ys[a] = y
            self.xs[a] = x
            self.heading[a] = h

    @ti.kernel
    def _deposit(
        self,
        trail: ti.template(),
        amount: ti.f32
    ):
        for a in self.ys:
            y, x = self.ys[a], self.xs[a]
            trail[ti.i32(y) % self.size[0], ti.i32(x) % self.size[1]] += amount


class TiSimulation:
    def __init__(self, params: SimParams) -> None:
        self.params = params
        self.rng: Generator = default_rng(self.params.seed)

        # create sub components
        self.trail_map = TiTrailMap(self.params.size, self.params.trail)
        self.agents = TiAgents(self.params.size, self.rng, self.params.agent)

        # frame counter to keep track of states
        self.frame: int = 0

    @classmethod
    def from_file(cls, path: str | Path) -> Self:
        return cls(SimParams.from_toml(path))

    def step(self) -> None:
        """Advance one frame."""

        # agent actions
        self.agents.step(self.trail_map.grid)

        # trail update, diffuse and decay
        self.trail_map.step()

        # track frame change
        self.frame += 1


@ti.data_oriented
class Colorizer:
    """Map a trail field to an RGB image on the GPU.

    The image is laid out for ``ti.ui.Canvas.set_image``, which indexes
    ``[x, y]`` with ``y`` pointing up: trail row 0 ends up at the top.

    Parameters
    ----------
    size : tuple[int, int]
        Shape of the trail as ``(height, width)``.
    cmap : str
        Name of a registered matplotlib colormap.
    vmax : float
        Trail value that maps to the top of the colormap; higher values clip.

    Attributes
    ----------
    lut : ti.Vector.field(3, f32), shape (256,)
        Colormap lookup table with RGB values in ``[0, 1]``.
    image : ti.Vector.field(3, f32), shape (width, height)
        The painted RGB image.
    """

    def __init__(self, size: tuple[int, int], cmap: str, vmax: float) -> None:
        self.size = size
        self.cmap = cmap
        self.vmax = vmax

        # create the fields
        self.lut = ti.Vector.field(3, ti.f32, shape=256)
        self.image = ti.Vector.field(3, ti.f32, shape=(self.size[1], self.size[0]))

        self.set_cmap(self.cmap)

    def set_cmap(self, name: str) -> None:
        """Load the lookup table of a colormap.

        Parameters
        ----------
        name : str
            Name of a registered matplotlib colormap.
        """
        self.cmap = name
        self.lut.from_numpy(lut(self.cmap).astype(np.float32) / 255)

    def paint(self, trail: ti.ScalarField) -> None:
        """Paint a trail into ``image`` using the current colormap and vmax.

        Parameters
        ----------
        trail : ti.ScalarField, shape (height, width)
            Trail concentrations.
        """
        self._paint(trail, self.vmax)

    @ti.kernel
    def _paint(self, trail: ti.template(), vmax: ti.f32):
        """Kernel behind `paint`; vmax is an argument so changes need no recompile."""
        for i, j in trail:

            # normalize/clip values
            t = ti.math.clamp(trail[i, j] / vmax, 0.0, 1.0)
            idx = ti.cast(ti.round(t * 255), ti.i32)
            self.image[j, self.size[0] - 1- i] = self.lut[idx]
