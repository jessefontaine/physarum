"""Drive `run_taichi` with a scripted fake GGUI window (no display needed)."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

import physarum.ti_window as tw
from physarum.capture import Recorder
from physarum.colormaps import CYCLE, next_name
from physarum.params import AgentParams, SimParams, TrailParams
from physarum.ti_simulation import TiSimulation


def _sim() -> TiSimulation:
    return TiSimulation(
        SimParams(
            grid_height=8,
            grid_width=12,
            trail=TrailParams(decay_rate=0.9, diffusion_rate=0.3),
            agent=AgentParams(
                count=20,
                step_size=1.0,
                deposit_amount=1.0,
                sensor_distance=2.0,
                sensor_angle=np.pi / 4,
                turn_speed=0.3,
            ),
            seed=0,
        )
    )


class FakeSubWindow:
    def __init__(self, overrides):
        self.overrides = overrides
        self.texts: list[str] = []

    def text(self, s):
        self.texts.append(s)

    def slider_float(self, label, value, lo, hi):
        return self.overrides.get(label, value)

    def slider_int(self, label, value, lo, hi):
        return value


class FakeWindow:
    """Runs one frame per entry of `script`; each entry is a list of key presses."""

    def __init__(self, script, shift=False, overrides=None):
        self.script = list(script)
        self.frame = 0
        self.shift = shift
        self.res = None
        self.images = 0
        self.sub = FakeSubWindow(overrides or {})
        self._stopped = False

    # ti.ui.Window(...) is replaced by this
    def __call__(self, title, res, vsync):
        self.res = res
        return self

    @property
    def running(self):
        return not self._stopped and self.frame < len(self.script)

    @running.setter
    def running(self, value):
        self._stopped = not value

    def get_events(self, kind):
        return [SimpleNamespace(key=k) for k in self.script[self.frame]]

    def is_pressed(self, key):
        return self.shift

    def get_canvas(self):
        return SimpleNamespace(set_image=lambda img: setattr(self, "images", self.images + 1))

    def get_gui(self):
        @contextmanager
        def sub_window(*args):
            yield self.sub

        return SimpleNamespace(sub_window=sub_window)

    def show(self):
        self.frame += 1


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run `run_taichi` against a FakeWindow; returns (sim, window, recorder, colorizer)."""

    def _run(script, window_px=None, **kw):
        window = FakeWindow(script, **kw)
        monkeypatch.setattr(ti.ui, "Window", window)

        made = []
        real = tw.Colorizer

        def colorizer(**ckw):
            made.append(real(**ckw))
            return made[-1]

        monkeypatch.setattr(tw, "Colorizer", colorizer)

        sim = _sim()
        rec = Recorder(sim.params, vmax=1.0, out_dir=tmp_path)
        tw.run_taichi(sim, window_px=window_px, recorder=rec)
        return sim, window, rec, made[0]

    return _run


def test_steps_and_draws_once_per_frame(run):
    sim, window, _, _ = run([[], [], []])
    assert sim.frame == 3
    assert window.images == 3


@pytest.mark.parametrize(("window_px", "res"), [(None, (12, 8)), (24, (24, 16))])
def test_window_res_is_width_by_height(run, window_px, res):
    _, window, _, _ = run([[]], window_px=window_px)
    assert window.res == res


def test_space_toggles_pause(run):
    sim, *_ = run([[ti.ui.SPACE], [], [ti.ui.SPACE], []])
    assert sim.frame == 2  # paused on loops 0-1, stepping again on loops 2-3


def test_escape_quits(run):
    sim, *_ = run([[], [ti.ui.ESCAPE], [], []])
    assert sim.frame == 2  # the Esc frame still finishes


def test_recording_is_off_by_default(run):
    _, _, rec, _ = run([[], []])
    assert rec.frames == []


def test_r_toggles_recording(run):
    _, _, rec, _ = run([["r"], [], ["r"], []])
    assert [f for f, _ in rec.frames] == [1, 2]


def test_r_flushes_old_frames(run, monkeypatch):
    _, _, rec, _ = run([["r"], ["r"], ["r"], []])
    assert [f for f, _ in rec.frames] == [3, 4]


@pytest.mark.parametrize(("shift", "step"), [(False, 1), (True, -1)])
def test_c_cycles_colormap(run, shift, step):
    *_, colorizer = run([["c"]], shift=shift)
    assert colorizer.cmap == next_name(CYCLE[0], step)


def test_h_hides_panel(run):
    _, window, _, _ = run([["h"], []])
    assert window.sub.texts == []


def test_slider_change_updates_params_and_is_noted(run):
    sim, _, rec, _ = run([[]], overrides={"turn speed": 0.5})
    assert sim.params.agent.turn_speed == 0.5
    assert {"frame": 1, "key": "agent.turn_speed", "value": 0.5} in rec.changes


def test_vmax_slider_updates_colorizer_and_recorder(run):
    _, _, rec, colorizer = run([[]], overrides={"vmax": 2.0})
    assert colorizer.vmax == rec.vmax == 2.0


def test_g_saves_gif(run, tmp_path):
    run([["r"], [], ["g"]])
    assert list(tmp_path.glob("*.gif"))
