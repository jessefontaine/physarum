from typing import Any, Literal

import taichi as ti

from physarum.capture import Recorder
from physarum.colormaps import CYCLE, next_name
from physarum.params import AgentParams, SimParams, TrailParams
from physarum.ti_simulation import Colorizer, TiSimulation


def run_taichi(
        sim: TiSimulation,
        vmax: float = 0.1,
        window_px: int = 900,
        dpi: int = 300,
        recorder: Recorder | None = None,
) -> None:

    if not recorder:
        recorder = Recorder(sim.params, vmax)

    # create the window
    scale: float = window_px / max(sim.params.grid_height, sim.params.grid_width)
    window: ti.ui.Window = ti.ui.Window(
        "Physarum",
        res=(int(sim.params.grid_width * scale), int(sim.params.grid_height * scale)),
        vsync=True,
    )
    canvas: ti.ui.Canvas = window.get_canvas()

    # create the colorizer
    colorizer = Colorizer(size=sim.trail_map.size, cmap=CYCLE[0], vmax=vmax)

    # gui
    gui = window.get_gui()

    def slider(
            w,
            section: Literal["agent", "trail"], 
            name: str, 
            lo: float | int, 
            hi: float | int
        ) -> None:

        p = getattr(sim.params, section)

        old = getattr(p, name)
        new = w.slider_float(name.replace("_", " "), old, lo, hi)

        if new != old:
            recorder.note_change(sim.frame, f"{section}.{name}", new)
            setattr(p, name, new)

    # start the simulation
    while window.running:
        sim.step()

        # get the rgb
        colorizer.paint(sim.trail_map.grid)
        canvas.set_image(colorizer.image)

        # record the frame
        recorder.push(sim.frame, sim.trail_map.to_numpy())

        # sliders
        with gui.sub_window("Parameters", 0.02, 0.02, 0.25, 0.35) as w:
            # agent parameter
            slider(w, "agent", "sensor_angle", 0.0, 1.6)
            slider(w, "agent", "turn_speed", 0.0, 1.6)
            slider(w, "agent", "sensor_distance", 1, 20)
            slider(w, "agent", "deposit_amount", 0.5, 10)
            slider(w, "agent", "step_size", 0.5, 5.0)

            # trail parameters
            slider(w, "trail", "decay_rate", 0.0, 1.0)
            slider(w, "trail", "diffusion_rate", 0.0, 1.0)

            # display settings
            colorizer.vmax = w.slider_float("vmax", colorizer.vmax, 0.5, 10.0)
            colorizer.set_cmap(CYCLE[w.slider_int(f"colormap: {colorizer.cmap}", CYCLE.index(colorizer.cmap), 0, len(CYCLE) - 1)])
        
        window.show()

