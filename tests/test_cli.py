import pytest
import taichi as ti

import physarum
import physarum.render
import physarum.simulation
import physarum.ti_simulation
import physarum.ti_window


def test_defaults():
    args = physarum._parse_args([])
    assert args.backend == "taichi"
    assert args.arch == "gpu"
    assert args.preset == "presets/taichi_default.toml"


def test_numpy_backend_uses_numpy_preset():
    assert physarum._parse_args(["--backend", "numpy"]).preset == "presets/numpy_default.toml"


def test_explicit_preset_wins():
    args = physarum._parse_args(["--backend", "numpy", "--preset", "p.toml"])
    assert args.preset == "p.toml"


def test_renderer_options_absent_unless_given():
    assert physarum._run_kwargs(physarum._parse_args([])) == {}


def test_renderer_options_passed_through():
    args = physarum._parse_args(["--vmax", "2.5", "--window-px", "800"])
    assert physarum._run_kwargs(args) == {"vmax": 2.5, "window_px": 800}


def test_rejects_unknown_backend():
    with pytest.raises(SystemExit):
        physarum._parse_args(["--backend", "cuda"])


@pytest.fixture
def calls(monkeypatch):
    seen = {}
    monkeypatch.setattr(physarum.simulation.Simulation, "from_file", classmethod(lambda c, p: ("np", p)))
    monkeypatch.setattr(physarum.ti_simulation.TiSimulation, "from_file", classmethod(lambda c, p: ("ti", p)))
    monkeypatch.setattr(physarum.render, "run_matplotlib", lambda sim, **kw: seen.update(run=(sim, kw)))
    monkeypatch.setattr(physarum.ti_window, "run_taichi", lambda sim, **kw: seen.update(run=(sim, kw)))
    monkeypatch.setattr(ti, "init", lambda **kw: seen.update(init=kw))
    return seen


def test_main_numpy_backend(calls):
    physarum.main(["--backend", "numpy", "--preset", "p.toml", "--vmax", "3"])
    assert calls == {"run": (("np", "p.toml"), {"vmax": 3.0})}


def test_main_taichi_backend(calls):
    physarum.main(["--arch", "cpu", "--window-px", "500"])
    assert calls["init"] == {"arch": ti.cpu}
    assert calls["run"] == (("ti", "presets/taichi_default.toml"), {"window_px": 500})
