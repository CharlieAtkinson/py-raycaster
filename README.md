[![CI](https://github.com/CharlieAtkinson/py-raycaster/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CharlieAtkinson/py-raycaster/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Numba](https://img.shields.io/badge/Numba-JIT-00A3E0)
![Pygame-CE](https://img.shields.io/badge/Pygame--CE-2.5-brightgreen)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Py-Raycaster

A 2.5D raycasting engine and tactical arena shooter built from scratch in Python, inspired by *Wolfenstein 3D*. 

Instead of relying on OpenGL, Unity, or Unreal, everything here is software-rendered on the CPU. The engine runs a real-time Digital Differential Analysis (DDA) loop, Z-buffered sprite projection, and depth-based edge detection directly onto a NumPy pixel buffer, using Numba JIT compilation to keep framerates high.

![Latest build showing architectural edge outlines, low cover, rotating radar, and enemy line-of-sight combat](screenshots/10_final_gameplay.png)

## Why I Built This
I wanted to understand how early 90s 3D games actually worked under the hood, specifically the linear algebra behind projecting a flat 2D grid into a playable first-person space without modern graphics APIs. 

What started as an experiment to draw untextured walls without fisheye distortion turned into a full mini-game with multi-height cover, enemy line-of-sight AI, a rotating radar, and a standalone level editor.

## Key Features
- **Vector-Based DDA Raycaster:** Casts one ray per screen column using 2D direction and camera plane vectors (`0.90` FOV), avoiding expensive trig functions inside the inner loop.
- **Numba JIT Rendering:** Hot rendering kernels (`_cast_walls_jit` and `_cast_sprites_jit`) compile to native machine code via `@njit(fastmath=True)`, writing straight to a `uint8` NumPy frame buffer before blitting to Pygame.
- **Half-Walls & Sliding Doors:** Supports standard walls, recessed sliding blast doors (`E` to open), and waist-high cover (`tile 4`) that rays pass over while properly clipping the bottom half of enemies standing behind them.
- **Z-Buffered Sprites & Enemy AI:** Projects enemy sprites into camera space via an inverse camera matrix, sorts them back-to-front, and clips them against a 1D Z-buffer. Guards perform raycast line-of-sight checks before advancing or firing.
- **Player-Centred Radar:** Top-right radar that rotates with your view angle so forward is always up, projecting nearby walls, your FOV cone, and enemies into local space.
- **2D Level Editor (`editor.py`):** A built-in grid editor for painting walls, cover, doors, and enemy spawns and exporting them straight to `maps/*.json`.

## Architecture & Rendering Pipeline

```text
[ JSON Level Data (maps/level_1.json) ]
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│            World & Camera State (60+ Hz Tick)            │
│  - 2D Rotation Matrix & Sliding Wall Collision           │
│  - Door Animation Timers & Enemy Line-of-Sight AI        │
└─────────────────────────────┬────────────────────────────┘
                              │
                              ▼ (Contiguous NumPy Grids)
┌──────────────────────────────────────────────────────────┐
│          Numba JIT Software Renderer (raycaster.py)      │
│  1. DDA Grid Traversal & Perpendicular Distance          │
│  2. Depth-Discontinuity Edge Outlines & Half-Wall Pass   │
│  3. Inverse-Matrix Sprite Projection & 1D Z-Buffer Clip  │
└─────────────────────────────┬────────────────────────────┘
                              │
                              ▼ (800x536 uint8 RGB Buffer)
┌──────────────────────────────────────────────────────────┐
│           Hardware Upscale & HUD Overlay (main.py)       │
│  - Aspect-Matched Fullscreen Scaling                     │
│  - Weapon Sway, Hitscan Combat & Rotating Radar          │
└──────────────────────────────────────────────────────────┘
```

## Development Progression
Here is how the engine evolved from basic wall projection to a playable multi-sector game:

| Milestone | Visual | What Changed |
| :--- | :---: | :--- |
| **1. Untextured DDA Core** | ![Initial untextured raycaster](screenshots/01_initial_dda.png) | First working DDA loop with fisheye correction and directional shading on Y-facing walls. |
| **2. Texture & Sprite Z-Buffer** | ![Textured room with barrels](screenshots/03_textured_zbuffer.png) | Added 64×64 surface sampling, exponential distance fog, and 1D Z-buffered sprite occlusion. |
| **3. Half-Walls & Clear Timer** | ![Half walls and sector cleared screen](screenshots/05_half_walls_timer.png) | Introduced multi-height cover geometry, expanded map layouts, and a speedrun sector timer. |
| **4. Clean Colour & Edge Outlines** | ![Edge outlined blocks and gun](screenshots/08_edge_outlines.png) | Switched to high-visibility solid colours with depth-discontinuity corner outlines and first-person weapon rendering. |
| **5. Rotating Radar & Combat** | ![Rotating minimap and full brightness](screenshots/11_rotating_radar.png) | Built a player-centred rotating radar, full-brightness lighting, and enemy line-of-sight combat. |

## Performance & Optimisation
Rendering 800 vertical wall columns and depth-sorted sprites every frame in pure Python loops initially bottlenecked performance at ~45-60 FPS. Refactoring the inner rendering loops into stateless Numba JIT kernels operating on pre-packed NumPy arrays produced a massive speedup:

| Rendering Stage | Pure Python + NumPy Loops | Numba `@njit(fastmath=True)` | Improvement |
| :--- | :---: | :---: | :---: |
| **Frame Time (Render Pass)** | ~16.8 ms | **~1.8 - 2.5 ms** | **~7× faster** |
| **Framerate (Uncapped)** | ~55-60 FPS | **350-450+ FPS** | **> 6× throughput** |
| **DDA Grid Evaluations** | ~4,200 steps/frame | ~4,200 steps/frame (native LLVM) | Zero interpreter overhead |

*(Live frame time, DDA step counts, and active frustum sprites can be inspected in real time during gameplay by pressing `F3`.)*

## Notable Bugs & Fixes

| The Bug | What Went Wrong | How I Fixed It |
| :--- | :--- | :--- |
| **Fisheye Wall Distortion** | Using raw Euclidean distance from the player to the wall hit point caused straight walls to bow outward near screen edges. | Replaced Euclidean distance with perpendicular distance projected onto the camera plane (`side_dist - delta_dist`). |
| **Enemies Rendering Over Low Cover** | Sprite rendering only checked `z_buffer` against full-height walls, ignoring nearer waist-high barricades (`tile 4`). *(Captured in [early half-wall build](screenshots/04_half_wall_occlusion_bug.png).)* | Added a secondary `hw_z_buffer` tracking the nearest half-wall per column and clipped sprite vertical draw bounds above `half_h` when behind cover. |
| **Start-Up Physics & Timer Spike** | Numba's first-frame JIT compilation took ~0.6s, causing the initial `dt` delta to skip movement and inflate the level timer. | Clamped frame delta time (`dt = min(raw_dt, 0.05)`) so compilation overhead never affects gameplay physics or speedrun timing. |
| **Map Coordinate Spawn Collisions** | Editing JSON grids manually occasionally left entity or player coordinates inside solid wall cells. | Added startup bounds and walkability validation in `World.__init__` to fail fast with descriptive coordinate errors. |

## Quickstart

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/CharlieAtkinson/py-raycaster.git
cd py-raycaster

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Game
```bash
python main.py
```

### 3. Run the 2D Level Editor
```bash
python editor.py
```

### 4. Run Automated Tests
```bash
pytest -v
```

## Controls & Telemetry

### Game Controls (`main.py`)
| Key / Input | Action |
| :--- | :--- |
| **`W` `A` `S` `D`** | Move forward/back and strafe left/right |
| **`Mouse` / `Left` `Right`** | Turn camera (`Tab` toggles mouse cursor capture) |
| **`Left Click`** | Fire hitscan weapon (scavenge `+6` ammo per takedown) |
| **`E`** | Open / close sliding blast doors |
| **`Enter`** | Advance to next sector upon clearing all hostiles |
| **`R`** | Restart current sector (or reset campaign if downed) |
| **`M`** | Toggle top-right rotating radar |
| **`F3`** | Toggle real-time engine telemetry & DDA step profiler |
| **`F12`** | Save timestamped screenshot to `screenshots/` |
| **`Esc`** | Quit engine |

## 2D Level Editor (`editor.py`)
The repository includes a standalone grid editor that reads and writes the engine's JSON level format (`maps/level_1.json`):
- **Number Keys (`0`-`4`, `9`):** Select floor, full walls, low cover barricades, or sliding doors.
- **`P` / `G`:** Place player spawn point or enemy guard positions.
- **`Left Click` / `Right Click`:** Paint tiles or clear cells.
- **`Ctrl + S`:** Export directly to JSON for immediate testing in `main.py`.

## Tech Stack
- **Language:** Python 3.13 / 3.14
- **Windowing, Input & 2D Blitting:** `pygame-ce`
- **Frame Buffer & Linear Algebra:** `NumPy`
- **JIT Native Compilation:** `Numba` (`@njit`)
- **Level Serialisation:** JSON

## License
This project is licensed under the MIT License. See the `LICENSE` file for details.

## Author
**Charlie Atkinson** - [@CharlieAtkinson](https://github.com/CharlieAtkinson)