import numpy as np
import pytest
import taichi as ti
from numpy.random import default_rng
from numpy.testing import assert_allclose, assert_array_equal

from physarum.agents import Agents
from physarum.params import AgentParams
from physarum.ti_simulation import TiAgents

# Non-square, so a swapped height and width shows up.
SIZE = (20, 30)


def _params(count: int = 1, **overrides) -> AgentParams:
    settings = {
        "count": count,
        "step_size": 1.0,
        "deposit_amount": 1.0,
        "sensor_distance": 3.0,
        "sensor_angle": np.pi / 4,
        "turn_speed": 0.3,
    }
    settings.update(overrides)
    return AgentParams(**settings)


def _trail_field(grid: np.ndarray) -> ti.ScalarField:
    field = ti.field(ti.f32, shape=grid.shape)
    field.from_numpy(grid.astype(np.float32))
    return field


def _state(agents) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ys, xs, heading) as NumPy arrays, for either backend."""
    if isinstance(agents, TiAgents):
        return agents.ys.to_numpy(), agents.xs.to_numpy(), agents.heading.to_numpy()
    return agents.ys, agents.xs, agents.heading


def _set_state(agents, ys, xs, heading) -> None:
    if isinstance(agents, TiAgents):
        agents.ys.from_numpy(np.asarray(ys, dtype=np.float32))
        agents.xs.from_numpy(np.asarray(xs, dtype=np.float32))
        agents.heading.from_numpy(np.asarray(heading, dtype=np.float32))
    else:
        agents.ys = np.asarray(ys, dtype=np.float32)
        agents.xs = np.asarray(xs, dtype=np.float32)
        agents.heading = np.asarray(heading, dtype=np.float32)


def _numpy_step(agents: Agents, grid: np.ndarray) -> None:
    """One NumPy agent step, in the same order as Simulation.step."""
    agents.turn(agents.sense(grid))
    agents.move()
    agents.deposit(grid)


def _angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest difference between angles, so 0 and 2*pi count as equal."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def test_start_matches_numpy_for_same_seed():
    params = _params(count=50)
    np_agents = Agents(SIZE, default_rng(3), params)
    ti_agents = TiAgents(SIZE, default_rng(3), params)

    for got, want in zip(_state(ti_agents), _state(np_agents)):
        assert_array_equal(got, want)


def test_straight_move_and_wrap():
    """An agent on a flat trail goes straight and wraps across both edges."""
    params = _params(count=2, step_size=2.0)
    ti_agents = TiAgents(SIZE, default_rng(0), params)
    # agent 0 heads -y from row 0.5, agent 1 heads +x from the last column
    _set_state(ti_agents, [0.5, 5.5], [5.5, 29.5], [3 * np.pi / 2, 0.0])
    trail = _trail_field(np.zeros(SIZE))

    ti_agents.step(trail)

    ys, xs, _ = _state(ti_agents)
    assert_allclose(ys, [18.5, 5.5], atol=1e-4)
    assert_allclose(xs, [5.5, 1.5], atol=1e-4)


@pytest.mark.parametrize("side, expected", [("left", 1.0), ("right", -1.0)])
def test_turns_toward_stronger_side(side, expected):
    params = _params(count=1, sensor_angle=np.pi / 2, turn_speed=0.3, step_size=0.0)
    ti_agents = TiAgents(SIZE, default_rng(0), params)
    _set_state(ti_agents, [10.5], [15.5], [0.0])  # heading +x

    # with heading 0: left sensor is at +y (h + angle), right at -y
    grid = np.zeros(SIZE, dtype=np.float32)
    row = 13 if side == "left" else 7
    grid[row, 15] = 1.0
    trail = _trail_field(grid)

    ti_agents.step(trail)

    _, _, heading = _state(ti_agents)
    assert_allclose(_angle_diff(heading, expected * 0.3 % (2 * np.pi)), 0.0, atol=1e-5)


def test_tie_turns_randomly_both_ways():
    """Front weakest and sides equal: agents turn, some each way."""
    params = _params(count=200, sensor_angle=np.pi / 2, turn_speed=0.3, step_size=0.0)
    ti_agents = TiAgents(SIZE, default_rng(0), params)
    _set_state(ti_agents, np.full(200, 10.5), np.full(200, 15.5), np.zeros(200))

    grid = np.zeros(SIZE, dtype=np.float32)
    grid[13, 15] = grid[7, 15] = 1.0  # both sides equal, front (row 10, col 18) is 0
    trail = _trail_field(grid)

    ti_agents.step(trail)

    _, _, heading = _state(ti_agents)
    left = _angle_diff(heading, 0.3) < 1e-5
    right = _angle_diff(heading, 2 * np.pi - 0.3) < 1e-5
    assert np.all(left | right)
    assert left.any() and right.any()


def test_deposit_adds_per_agent_in_shared_cells():
    params = _params(count=3, step_size=0.0, deposit_amount=0.5)
    ti_agents = TiAgents(SIZE, default_rng(0), params)
    # two agents in cell (2, 4), one in (7, 9); positions truncate to cells
    _set_state(ti_agents, [2.2, 2.9, 7.1], [4.1, 4.8, 9.5], [0.0, 0.0, 0.0])
    trail = _trail_field(np.zeros(SIZE))

    ti_agents.step(trail)

    grid = trail.to_numpy()
    assert grid[2, 4] == pytest.approx(1.0)
    assert grid[7, 9] == pytest.approx(0.5)
    assert grid.sum() == pytest.approx(1.5)


def test_step_matches_numpy():
    """Same start and trail: one step gives the same agents and deposits.

    A random positive trail makes ties (the only random case) practically
    impossible, so both backends take the same branch for every agent. A few
    agents may still land differently when f32 sin/cos differ in the last bit
    right at a cell boundary, so allow a tiny fraction of mismatches.
    """
    count = 500
    params = _params(count=count, sensor_distance=4.0, step_size=1.0)
    np_agents = Agents(SIZE, default_rng(7), params)
    ti_agents = TiAgents(SIZE, default_rng(7), params)

    grid = default_rng(8).random(SIZE, dtype=np.float32) + 0.1
    trail = _trail_field(grid)
    np_grid = grid.copy()

    _numpy_step(np_agents, np_grid)
    ti_agents.step(trail)

    ti_ys, ti_xs, ti_h = _state(ti_agents)
    np_ys, np_xs, np_h = _state(np_agents)
    close = (
        (np.abs(ti_ys - np_ys) < 1e-3)
        & (np.abs(ti_xs - np_xs) < 1e-3)
        & (_angle_diff(ti_h, np_h) < 1e-4)
    )
    assert close.mean() > 0.99, f"{(~close).sum()} of {count} agents differ"

    assert_allclose(trail.to_numpy().sum(), np_grid.sum(), rtol=1e-5)
    assert np.mean(np.isclose(trail.to_numpy(), np_grid, atol=1e-5)) > 0.99


def test_live_param_change_takes_effect():
    """Changing step_size between steps changes the next move."""
    params = _params(count=1, step_size=1.0)
    ti_agents = TiAgents(SIZE, default_rng(0), params)
    _set_state(ti_agents, [10.5], [5.5], [0.0])
    trail = _trail_field(np.zeros(SIZE))

    ti_agents.step(trail)  # compiles the kernels with step_size 1
    params.step_size = 3.0
    ti_agents.step(trail)

    _, xs, _ = _state(ti_agents)
    assert_allclose(xs, [9.5], atol=1e-4)
