from pathlib import Path

import numpy as np
from numpy.random import default_rng
from numpy.testing import assert_allclose, assert_array_equal

from physarum.params import AgentParams, SimParams, TrailParams
from physarum.simulation import Simulation
from physarum.ti_simulation import TiSimulation

PRESET = Path(__file__).parents[1] / "presets" / "default_parameters.toml"


def _sim_params(count: int = 200, seed: int = 0) -> SimParams:
    """Non-square settings, so a swapped height and width shows up."""
    return SimParams(
        grid_height=20,
        grid_width=30,
        trail=TrailParams(decay_rate=0.9, diffusion_rate=0.3),
        agent=AgentParams(
            count=count,
            step_size=1.0,
            deposit_amount=1.0,
            sensor_distance=4.0,
            sensor_angle=np.pi / 4,
            turn_speed=0.3,
        ),
        seed=seed,
    )


def test_frame_counts_steps():
    sim = TiSimulation(_sim_params())
    assert sim.frame == 0
    for _ in range(3):
        sim.step()
    assert sim.frame == 3


def test_deposits_survive_the_buffer_swap():
    """Each step's deposits land in the grid the trail map steps next.

    If agents wrote into a stale buffer, diffuse would overwrite them and the
    trail would stay empty. With no decay, the total equals all deposits.
    """
    params = _sim_params(count=50)
    params.trail.decay_rate = 1.0
    sim = TiSimulation(params)

    for _ in range(4):
        sim.step()

    assert_allclose(sim.trail_map.to_numpy().sum(), 4 * 50 * 1.0, rtol=1e-5)


def test_start_matches_numpy():
    params = _sim_params(seed=5)
    ref = Simulation(params)
    sim = TiSimulation(params)

    assert_array_equal(sim.agents.ys.to_numpy(), ref.agents.ys)
    assert_array_equal(sim.agents.xs.to_numpy(), ref.agents.xs)
    assert_array_equal(sim.agents.heading.to_numpy(), ref.agents.heading)


def test_one_step_matches_numpy():
    """On a random positive trail (no ties), one step matches Simulation.

    Allows a tiny fraction of cells to differ, for f32 sin/cos landing an agent
    on the other side of a cell boundary.
    """
    params = _sim_params(count=500, seed=2)
    ref = Simulation(params)
    sim = TiSimulation(params)

    start = default_rng(9).random(params.size, dtype=np.float32) + 0.1
    ref.trail_map.grid = start.copy()
    sim.trail_map.grid.from_numpy(start)

    ref.step()
    sim.step()

    got = sim.trail_map.to_numpy()
    assert_allclose(got.sum(), ref.trail_map.grid.sum(), rtol=1e-5)
    assert np.mean(np.isclose(got, ref.trail_map.grid, rtol=1e-4, atol=1e-5)) > 0.99


def test_from_file_loads_preset():
    sim = TiSimulation.from_file(PRESET)
    assert sim.params == SimParams.from_toml(PRESET)
    assert sim.trail_map.to_numpy().shape == sim.params.size
    sim.step()
    assert sim.frame == 1
