# Physarum slime-mold simulation

> Millions of simple agents leave pheromone trails and follow each other's scent. Living and branching networks emerge, simulated live on the GPU from Python.

![Early transport networks forming](docs/img/2026-11-19_first-networks.png)

<!-- TODO: replace with a GIF captured in the Taichi window. -->

## What it does

Each agent follows one local rule: sense the trail ahead, turn toward the strongest scent, step forward and leave a little pheromone behind. The trail spreads out and fades over time. No agent knows about the bigger picture, yet together they build transport networks that look like slime mold, veins or mycelium.

The project builds the model from scratch twice:

- **NumPy backend:** a readable, vectorized reference version, shown with matplotlib.
- **Taichi backend:** the same algorithm as GPU kernels, running millions of agents live with sliders to tune the look.

It is also a learning project in GPU programming from Python.

## Quick start

```bash
git clone https://github.com/jessefontaine/physarum.git
cd physarum
uv sync
uv run physarum
```

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. The Taichi backend runs on a GPU by default. Use `--arch cpu` on machines without one.

## Usage

```bash
uv run physarum                                    # Taichi backend, presets/taichi_default.toml
uv run physarum --backend numpy                    # NumPy backend, presets/numpy_default.toml
uv run physarum --preset presets/my_preset.toml    # any parameter file
uv run physarum --arch cpu --window-px 1200        # Taichi on the CPU, smaller window
```

| Option        | Default                     | Description                                          |
| ------------- | --------------------------- | ---------------------------------------------------- |
| `--backend`   | `taichi`                    | `taichi` (GPU) or `numpy` (reference)                |
| `--preset`    | the backend's default preset | TOML parameter file                                 |
| `--arch`      | `gpu`                       | Taichi device: `gpu` or `cpu` (Taichi only)          |
| `--vmax`      | renderer default            | Trail value shown at full brightness                 |
| `--window-px` | renderer default            | Length of the window's longest side, in pixels      |

### Controls

| Key       | Taichi | NumPy | Action                                   |
| --------- | :----: | :---: | ---------------------------------------- |
| `s`       | ✓      | ✓     | Save the latest buffered frame as PNG    |
| `g`       | ✓      | ✓     | Save the frame buffer as a GIF           |
| `c` / `C` | ✓      | ✓     | Next / previous colormap                 |
| `r`       | ✓      |       | Start / stop recording to the frame buffer |
| `Space`   | ✓      |       | Pause / resume                           |
| `h`       | ✓      |       | Hide / show the parameter panel          |
| `Esc`     | ✓      |       | Quit                                     |

The Taichi window has a side panel with live sliders for every agent and trail parameter, plus the colormap and `vmax`.

### Captures

Captures go to `captures/`, named `YYYYMMDD-HHMMSS_f<start>-<end>`. The buffer holds the last 100 frames. The NumPy window records every frame. The Taichi window records only while `r` is on, because copying a large grid off the GPU every frame is slow. Each capture gets a sidecar file with the starting parameters and every slider change, along with the frame it happened on, so any image can be reproduced.

## Presets

Parameters live in TOML files in [presets/](presets/):

```toml
grid_height = 1440
grid_width = 2560
seed = 1

[trail]
decay_rate = 0.95
diffusion_rate = 0.75

[agent]
count = 5_000_000
step_size = 1.0
deposit_amount = 5.0
sensor_distance = 10.0
sensor_angle = 1.0
turn_speed = 0.2
```

| Parameter               | Meaning                                                                 |
| ----------------------- | ----------------------------------------------------------------------- |
| `grid_height`, `grid_width` | Trail map size in cells                                             |
| `seed`                  | Random seed, so runs are reproducible                                   |
| `trail.decay_rate`      | Multiplier applied to every cell each frame. Lower means trails fade faster (typical 0.9–0.99) |
| `trail.diffusion_rate`  | How much of a 3×3 blur is mixed in each frame (0 = none, 1 = full blur) |
| `agent.count`           | Number of agents                                                        |
| `agent.step_size`       | Distance moved per frame, in cells                                      |
| `agent.deposit_amount`  | Pheromone added to the agent's cell after each move                     |
| `agent.sensor_distance` | How far ahead the sensors sit. Larger values give coarser networks (typical 5–15) |
| `agent.sensor_angle`    | Angle between the front and side sensors, in radians                    |
| `agent.turn_speed`      | How far an agent turns per frame, in radians                            |

`taichi_default.toml` runs 5,000,000 agents. `numpy_default.toml` uses the same settings with 5,000 agents, so the CPU version stays interactive.

## How it works

The model follows Jeff Jones (2010), *Characteristics of pattern formation and evolution in approximations of Physarum transport networks*. Each frame:

1. **Agents.** Each agent has a position and a heading.
   - **Sense:** read the trail at three points, front-left, front and front-right, `sensor_distance` ahead and `±sensor_angle` apart.
   - **Turn:** steer toward the stronger side by `turn_speed`. Go straight if the front is strongest. If the front is weakest and the sides tie, turn in a random direction.
   - **Move:** step forward by `step_size`, wrapping around the edges.
   - **Deposit:** add `deposit_amount` to the cell under the agent.
2. **Trail map.** The trail is a 2D float grid.
   - **Diffuse:** blend each cell with its 3×3 neighborhood by `diffusion_rate`.
   - **Decay:** multiply by `decay_rate`.
3. **Render:** map trail values through a colormap, clipped at `vmax`.

### Two backends

The NumPy version does each step as whole-array operations: fancy indexing for sensing, `np.add.at` for deposits that land on the same cell, and a SciPy filter for the blur.

The Taichi version stores agents and the trail map as Taichi fields and runs each step as a GPU kernel with one thread per agent or cell. Deposits use atomic adds, so agents that share a cell don't overwrite each other. The colormap is applied on the GPU too, so the trail goes straight to the screen without being copied back to the CPU.

Design notes and the build plan are in [docs/design-notes.md](docs/design-notes.md). Progress is in [docs/devlog.md](docs/devlog.md).

## Performance

<!-- TODO: measure and fill in. -->

| Backend | Agents    | Grid      | Hardware | FPS |
| ------- | --------- | --------- | -------- | --- |
| NumPy   | 5,000     | 2560×1440 |          |     |
| Taichi  | 5,000,000 | 2560×1440 |          |     |

## Project status

Started 17-11-2026. Status: active. The NumPy and Taichi backends work. Next up: benchmarks and named presets.

## AI assistance

Parts of this project were developed with AI assistance. See [AI-USE.md](AI-USE.md) for details.

## License

MIT. See [LICENSE](LICENSE).
