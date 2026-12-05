# Devlog

Working notes, newest entries first. The overall plan is in [design-notes.md](design-notes.md).

---

## 2026-12-05:

**Goal:** Port the existing numpy+matplotlib implementation to use Taichi in order to render frames on the GPU.

**Done:**
- Created a new branch: `taichi-port` to work on the port, since it spans multiple files and keeps main clean.
- Added Taichi to the environment using uv.
- New file, `ti_simulation.py`. Started with a new class `TiTrailMap`, that mirrors the numpy class' logic, but uses Taichi's kernels. It has an additional `to_numpy()` method to get frames from the gpu to the cpu, for the recorder.
- `benchmarks/bench_trial.py` holds a small banchmarking script to see how much of a speedup this new framework can give using the new class. On first instance it seemed significantly faster, but this was on a weaker laptop with radeon graphics. Anyways, I decided to push on.
- Created `TiAgents` class, that implements the agents class in taichi.
- New `TiSimulation` class that does the same orchestration as the numpy one.
- `Colorizer` is a novel class that is made to take the trailmap on the gpu and convert it to rgb using the desired colormap, in the gpu.
- New module file `ti_window.py` implements the running of the simulation. It started with parity to the numpy version's run function in its signature. It adds live parameter sliders as a new feature only available in the taichi version.
- Running taichi with the recored on caused a slowdown (see notes). I added a record key that enables it if you want to capture a state. Its off by default and makes the simulation run significantly faster. To avoid jumpcuts due to starting and stopping recording within the buffer, I added a `flush()` method to the recorder, that flushes the buffer once recording is enabled.
- The `__init__.py` needed a numpy and taichi branch. Implemented this, with a little cli to select one, but default to taichi.
- Added keyboard controls to the simulation. With a little hint in the parameters window.

**Next:**
- Adding multiple species.
- Adding a logger, to make debugging easier 
- Replay feature to take recording sidecars and get to that state.

**Commits:**
- `7310652` Created Taichi trail port
- `7c3639b` Created Taichi agents port
- `1061cbe` ruff fixes
- `98e4187` Created Taichi simulation port
- `c02e75b` Added colorizer that converts the traail to RGB
- `e2e89d6` New defaults
- `f244bef` ti_window module that creates the window and orchestrates the simulation.
- `9d41caa` Added flush to Recorder to clear the frame buffer.
- `e89200f` Command line interface to pick the backend, preset and renderer options.
- `11c75f6` Keyboard controls, pause, recording toggle and help panel in the Taichi window.
- `8e97125` Docstrings and tests for the colorizer.
- `006ba65` update gitignore to ignore taichi in file
- `4e7a479` Changed default params to two files, one for taichi and one for numpy.
- `1b6ba97` Update README.md with help from Claude

**Notes:**
- **Slowdown:** The recorder is receiving frames to buffer every step. It needs to convert to numpy (send to cpu), which is communication between the gpu and cpu every step. Instead of doing the buffer every other frame or whatever, I chose to just turn it on and off.

## 2026-11-23:

**Goal:** Add feature to save simulation frames and buffer to images and gifs, with sidecars. Life cycling through colormaps and keystroke actions.

**Done:**
- Added `pillow` with uv.
- New colormap module that handles converting frames to colors. Registers a new colormap to matplotlib on import.
- Capture module that stores a frame buffer of the simulation and can store to gif or pngs, with a sidecar of imformation to replicate.
- Added keystroke actions to renderer. We can now save pngs, gifs, and cycle colormaps.
- Tests for new modules and methods written by Claude.

**Next:**
- Update README.md
- Making live updates to the parameters.
- Multiple species of mold.

**Commits:**
- `ad15b0e` Added a frame counter.
- `c744528` Added colormap cycle with custom physarum map
- `1d6d129` Added Recorder rolling buffer and change log
- `d514487` Added saving png and gif methods to Recorder
- `cef836e` Borderless window with colormap cycling and capture keys
- `f3de99d` Documentation to new modules.

## 2026-11-20: 

**Goal:** Add loading and saving settings to files.

**Done:**
- Added `from_dict`, `to_dict`, `from_toml` and `to_toml` methods for file loading.
- Created helper function to check if dataclass fields and dict keys match.
- Created a field metadata property to check bounded values.
- Created a subclass that validates fields against their bounded values. Imported by other parameter classes.
- Created preset folder and default setting file.
- Added `tomli-w` with uv.

**Next:**
- Find a way to live update the params while the simulation is running.
- See about adding multiple species of mold that interact differently and have differen colors.
- Output function to save a image or gif to disk, with a parameter sidecar (which includes frame nr(s)!)

**Commits:**
- `197ad5a` Environment updates
- `281b9b5` Added toml loading and dumping to parameters
- `cd92b63` Default presets file

## 2026-11-19: Added agents class and tested it's new parameters

**Goal:** Create agents class that deposits pheromones and follows trails.

**Done:**
- `Agents` created in `agents.py`. It stores agent positions and headings on sub-index values, and can move them. They can place a pheromone on the grid, and sense the grids pheromones to decide their next heading.
- `AgentParams` in `params.py` to store parameters that can be live updated.
- Edited existing tests that were written before agents existed, and new tests for agents. This was done by Claude.

**Next:**
- Make the params loadable from a file.
- Find a way to live update the params while the simulation is running.
- See about adding multiple species of mold that interact differently and have differen colors.
- Output function to save a image or gif to disk, with a parameter sidecar (which includes frame nr(s)!)

**Note:**
An example of what it looks like now!

![First networks](img/2026-11-19_first-networks.png)
```
height, width = 200, 200
decay_rate, diffusion_rate = 0.875, 0.075
count = 400
step_size, deposit_amount = 1, 1
sensor_distance, sensor_angle = 10, 1
turn_speed = 0.07
seed = 1
```

**Commits:** `dbb84a6` Added agents to the simulation

## 2026-11-18: Create prototype in numpy and move it into modules

**Goal:** Create a prototype of the world grid and experiment with how it can be displayed in matplotlib

**Done:**
- Created a prototype script with classes for the trailmap and simulation, a function to run them, and dataclasses for parameters.
- Added documentation for them.
- Moved to separate modules in src and deleted script.
- Let Claude write the tests for simulation and trailmap.

**Decisions:**
- The separation of responsibilities in the classes to keep simplicity.

**Next:**
- Create agents class that will deposit pheromones and follow trails.

**Commits:**
- `8f9408f` Prototype of creating, running and displaying the map that the agents will later live in.
- `a95ad7f` Moved prototype script into modules


## 2026-11-17: Repo scaffolding and plan for the first step

**Goal:** Set up the repo and make a numpy prototype.

**Done:**
- Created repo with `uv init --package --vcs git --python 3.12 --description "Physarum slime-mold simulation on the GPU" physarum`
- Added numpy, scipy and matplotlib, and pytest and ruff as devtools
- Setup the repo with README, CLAUDE, AI-USE and LICENSE.
- Placed an idea note that was written from a chat with Claude: [design-notes.md](design-notes.md).
- Setup placeholder test.

**Decisions:**
- **Python 3.12, not newer:** Taichi that will be used later does not reliably support newer versions.
- **Matplotlib for displaying:** `imshow` to open a window and then update it with `set_data` each frame. Speedier solutions for later.

**Next:**
- Step 1 would be to build a prototype in python of how the world is gonna behave. See if the diffuse and decay work well.

**Commits:** `598f803` Initial project scaffold