from typing import Literal

import taichi as ti

from physarum.capture import Recorder
from physarum.colormaps import CYCLE, next_name
from physarum.ti_simulation import Colorizer, TiSimulation


def run_taichi(
        sim: TiSimulation,
        vmax: float = 1.0,
        window_px: int | None = None,
        recorder: Recorder | None = None,
) -> None:
    """Run a Taichi simulation in an interactive GGUI window.

    Blocks until the window is closed. A side panel holds sliders for the
    agent and trail parameters, the colormap and vmax; slider changes are
    noted in the recorder at the current frame.

    Keys: ``s`` save PNG, ``g`` save GIF, ``c``/``C`` next/previous colormap,
    ``r`` start/stop recording, ``Space`` pause, ``h`` hide panel, ``Esc`` quit.

    Parameters
    ----------
    sim : TiSimulation
        Simulation to step and display. Its parameters are edited in place.
    vmax : float, default 1.0
        Trail value shown at the top of the colormap.
    window_px : int or None, default None
        Length of the window's longest side in pixels. ``None`` uses one
        pixel per grid cell.
    recorder : Recorder or None, default None
        Frame buffer for captures. ``None`` creates one from ``sim.params``.
    """

    if not recorder:
        recorder = Recorder(sim.params, vmax)

    # create the window
    longest = max(sim.params.grid_height, sim.params.grid_width)
    scale: float = (window_px or longest) / longest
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
            lo: float, 
            hi: float
        ) -> None:
        """Draw a float slider for ``sim.params.<section>.<name>``, noting changes."""

        p = getattr(sim.params, section)

        old = getattr(p, name)
        new = w.slider_float(name.replace("_", " "), old, lo, hi)

        if new != old:
            recorder.note_change(sim.frame, f"{section}.{name}", new)
            setattr(p, name, new)

    # start the simulation with gui showing and recording off
    paused: bool = False
    recording: bool = False
    show_gui: bool = True
    while window.running:

        # key actions parity with matplotlib version
        for e in window.get_events(ti.ui.PRESS):
            if e.key == "s":
                print(recorder.save_png(colorizer.cmap) or "Nothing buffered yet")
            elif e.key == "g":
                print(recorder.save_gif(colorizer.cmap) or "Nothing buffered yet")
            elif e.key == "c":
                step = -1 if window.is_pressed(ti.ui.SHIFT) else 1
                colorizer.set_cmap(next_name(colorizer.cmap, step))
            elif e.key == ti.ui.ESCAPE:
                window.running = False
            elif e.key == "h":
                show_gui = not show_gui
            elif e.key == "r":
                recording = not recording
                print("Recording frame buffer" if recording else "Frame buffer stopped")
                # flush the buffer for new recording
                if recording:
                    recorder.flush()
            elif e.key == ti.ui.SPACE:
                paused = not paused

        # simulate and record
        if not paused:
            sim.step()
            if recording:
                recorder.push(sim.frame, sim.trail_map.to_numpy())

        # GUI: sliders that mutate the parameters and note changes in at the frame num
        if show_gui:
            with gui.sub_window("Parameters", 0.02, 0.02, 0.25, 0.40) as w:
                w.text(f"frame {sim.frame}  ·  {sim.params.agent.count:,} agents")
                w.text(f"cmap {colorizer.cmap}")
                w.text("")

                # agent parameter
                w.text("Agent Parameters:")
                slider(w, "agent", "sensor_angle", 0.0, 1.6)
                slider(w, "agent", "turn_speed", 0.0, 1.6)
                slider(w, "agent", "sensor_distance", 1, 20)
                slider(w, "agent", "deposit_amount", 0.5, 10)
                slider(w, "agent", "step_size", 0.5, 5.0)
                w.text("")

                # trail parameters
                w.text("Trail Parameters:")
                slider(w, "trail", "decay_rate", 0.0, 1.0)
                slider(w, "trail", "diffusion_rate", 0.0, 1.0)
                w.text("")

                # display settings
                w.text("Visualization Sliders")
                colorizer.set_cmap(CYCLE[w.slider_int(f"colormap: {colorizer.cmap}", CYCLE.index(colorizer.cmap), 0, len(CYCLE) - 1)])
                v = w.slider_float("vmax", colorizer.vmax, 0.1, 10.0)
                if v != colorizer.vmax:
                    recorder.note_change(sim.frame, "vmax", v)
                    recorder.vmax = colorizer.vmax = v
                w.text("")

                # text explaining controls
                w.text("")              # blank line as a spacer
                w.text("Controls")
                w.text("  h      hide/show this panel")
                w.text("  c / C  next / previous colormap")
                w.text("  s      save PNG")
                w.text("  g      save GIF")
                w.text(
                    "  r      Start / stop frame buffer recording. "
                    f"Buffer: {'ON' if recording else 'OFF'}"
                )
                w.text(
                    "  Space  Pause the simulation. "
                    f"Simulation: {'PAUSED' if paused else 'RUNNING'}"
                )
                w.text("  Esc    quit")

        # render the with the values set by the gui
        colorizer.paint(sim.trail_map.grid)
        canvas.set_image(colorizer.image)

        # present the rendered window
        window.show()
