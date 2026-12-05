import argparse

RUN_OPTS = ("vmax", "window_px")  # renderer kwargs; add new ones here
DEFAULT_PRESETS = {
    "numpy": "presets/numpy_default.toml",
    "taichi": "presets/taichi_default.toml",
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters
    ----------
    argv : list[str] or None, default None
        Arguments to parse; ``None`` reads ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        Parsed options. Renderer options appear only when given.
    """
    p = argparse.ArgumentParser(prog="physarum")
    p.add_argument("--backend", choices=["numpy", "taichi"], default="taichi")
    p.add_argument(
        "--preset",
        default=None,
        help="parameter file (default: the backend's preset in presets/)",
    )
    p.add_argument("--arch", choices=["gpu", "cpu"], default="gpu", help="taichi only")

    run = p.add_argument_group("renderer options")
    run.add_argument("--vmax", type=float, default=argparse.SUPPRESS)
    run.add_argument("--window-px", type=int, default=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.preset is None:
        args.preset = DEFAULT_PRESETS[args.backend]
    return args


def _run_kwargs(args: argparse.Namespace) -> dict[str, object]:
    """Pick the renderer keyword arguments out of the parsed options.

    Parameters
    ----------
    args : argparse.Namespace
        Output of `_parse_args`.

    Returns
    -------
    dict[str, object]
        The options named in ``RUN_OPTS`` that were given.
    """
    return {k: v for k, v in vars(args).items() if k in RUN_OPTS}

def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: run the simulation in a window.

    Parameters
    ----------
    argv : list[str] or None, default None
        Arguments to parse; ``None`` reads ``sys.argv``.
    """
    args = _parse_args(argv)

    if args.backend == "numpy":
        from physarum.render import run_matplotlib
        from physarum.simulation import Simulation

        sim = Simulation.from_file(args.preset)
        run_matplotlib(sim, **_run_kwargs(args))
        return

    import taichi as ti
    ti.init(arch=getattr(ti, args.arch))
    from physarum.ti_simulation import TiSimulation
    from physarum.ti_window import run_taichi

    sim = TiSimulation.from_file(args.preset)
    run_taichi(sim, **_run_kwargs(args))
    return

