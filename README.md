# Push Box EKF Evaluation

A self-contained MuJoCo simulation of a single pusher pushing box-like objects on a table, with:

1. **Mock VLM prior** that returns Gaussian distributions over mass and friction based on object class (with Ollama integration for llava)
2. **Extended Kalman Filter** that estimates mass and friction online from force/acceleration measurements
3. **Safe push controller** that uses the current belief to set a safe push force and aborts if topple risk exceeds threshold
4. **Evaluation loop** comparing three conditions across randomized trials

## Gallery

### Objects from the `assets/` folder

The simulation uses real mesh assets for visualization with accurate bounding-box collision geometry.

| Foam Brick | Sugar Box | Mug |
|:----------:|:---------:|:---:|
| ![Foam Brick](screenshots/061_foam_brick_initial.png) | ![Sugar Box](screenshots/004_sugar_box_initial.png) | ![Mug](screenshots/025_mug_initial.png) |

### Push Conditions Compared

Three control strategies running on the same object with identical true parameters:

| no_prior (blind guess) | fixed_guess + EKF | vlm_ekf (visual prior + EKF) |
|:----------------------:|:-----------------:|:----------------------------:|
| ![no_prior](screenshots/push_no_prior.png) | ![fixed_guess](screenshots/push_fixed_guess.png) | ![vlm_ekf](screenshots/push_vlm_ekf.png) |

- **no_prior**: Uses a fixed uninformed guess (`mass=0.5`, `mu=0.35`) with no online learning.
- **fixed_guess**: Same uninformed prior, but the EKF updates mass and friction estimates from force/acceleration measurements during the push.
- **vlm_ekf**: Uses a class-dependent visual prior (from VLM/mock) as the EKF initial state, then refines online.

### Behaviors

**Successful push** — object reaches the target distance without toppling:

![Successful push](screenshots/success_push.png)

**Topple risk** — excessive force causes the object to tip over:

![Topple risk](screenshots/topple_risk.png)

## Prerequisites

- Python 3.10+
- macOS (tested on MacBook Air M4) or Linux
- [Ollama](https://ollama.com) installed with `llava` model pulled

## Installation

### Option 1: Using Conda (recommended)

```bash
# Create environment
conda create -y -n pusher_ekf python=3.12
conda activate pusher_ekf

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Using venv

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Requirements

The `requirements.txt` contains:

```
mujoco>=3.8.0
ollama>=0.6.0
trimesh>=4.0.0
numpy>=1.24.0
scipy>=1.10.0
matplotlib>=3.7.0
```

### Ollama Setup (for VLM prior)

The VLM prior can query a local Ollama instance. If Ollama is not running, the system falls back to mock priors.

```bash
# Start Ollama server (in a separate terminal)
ollama serve

# Pull the llava model (one-time)
ollama pull llava

# Verify the model is available
ollama list
```

## Quick Start

### Batch Evaluation

Run the evaluation across 20 randomized trials comparing three conditions:

```bash
conda activate pusher_ekf
python main.py --trials 20 --seed 42
```

Output shows per-trial results and a summary table:
```
no_prior
  Success rate      : 11/20 (55.0%)
  Abort rate        : 3/20 (15.0%)
  Avg total force   : 1093.2 N
  Avg distance      : 0.282 m
  Avg mass error    : 0.665 kg
  Avg friction error: 0.085
```

### Interactive Visualization

Visualize a single push trial with the actual mesh assets in a MuJoCo viewer:

```bash
conda activate pusher_ekf
python visualize.py --obj 061_foam_brick --mass 0.5 --mu 0.3 --condition vlm_ekf
```

Available objects are in the `assets/` folder (e.g., `061_foam_brick`, `004_sugar_box`, `025_mug`, `019_pitcher_base`).

## Modules

| File | Purpose |
|------|---------|
| `main.py` | Entry point for batch evaluation |
| `evaluate.py` | Runs randomized trials across three conditions |
| `simulation.py` | MuJoCo simulation wrapper using real asset meshes |
| `assets_loader.py` | Loads URDF meshes from `assets/` and builds MJCF models |
| `controller.py` | Safe push controller with topple-risk abort |
| `ekf.py` | Extended Kalman Filter for online mass & friction estimation |
| `vlm_prior.py` | Mock VLM prior + Ollama client integration |
| `visualize.py` | Interactive MuJoCo viewer for single trials |
| `generate_screenshots.py` | Renders screenshots for the README |

## Conditions Compared

- **no_prior**: Fixed uninformed guess (`mass=0.5`, `mu=0.35`), no EKF. Pushes blindly.
- **fixed_guess**: Fixed uninformed guess + online EKF updates. Learns parameters during pushing.
- **vlm_ekf**: VLM prior (object-class-dependent Gaussian) + online EKF updates. Starts with a visual-informed guess and refines online.

## Design Decisions

- **Real mesh assets**: Objects from `assets/` are used for visualization. Collision geometry is approximated by bounding-box boxes for stable contact dynamics (mesh collision in MuJoCo produces unstable multi-contact friction).
- **Density-based mass**: Mass is set via geom density so MuJoCo auto-computes realistic inertial properties, avoiding COM/geometry mismatches that cause objects to fall through the table.
- **Table friction**: Set to `0.001` because MuJoCo 3.8.0 uses the *maximum* (not minimum) of the two contacting geom friction coefficients.
- **Push height**: Fixed at 50% of object height for stability across diverse object geometries.
- **EKF measurement model**: `a = F/m - mu*g`. Updates are skipped when acceleration is near zero (static friction regime).

## Notes

- Ollama must be running locally (`ollama serve`) for the VLM prior to query `llava:latest`. If Ollama is unavailable, the module falls back to mock priors based on object class.
- The trimesh warning `invalid value encountered in cast` is harmless and comes from some YCB mesh files.
- Visualization requires a display (not headless). On macOS, the MuJoCo viewer will open a native window.
