# Push Box EKF Evaluation

A self-contained MuJoCo simulation of a single pusher pushing box-like objects on a table, with:

1. **Mock VLM prior** that returns Gaussian distributions over mass and friction based on object class (with Ollama integration for llava)
2. **Extended Kalman Filter** that estimates mass and friction online from force/acceleration measurements
3. **Safe push controller** that uses the current belief to set a safe push force and aborts if topple risk exceeds threshold
4. **Evaluation loop** comparing three conditions across randomized trials

## Setup

```bash
conda create -y -n pusher_ekf python=3.12 numpy scipy matplotlib
conda activate pusher_ekf
pip install mujoco ollama trimesh
```

## Quick Start

Run the evaluation (20 trials, 3 conditions):

```bash
python main.py --trials 20 --seed 42
```

Visualize a single trial with the actual mesh assets:

```bash
python visualize.py --obj 061_foam_brick --mass 0.5 --mu 0.3 --condition vlm_ekf
```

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

## Conditions Compared

- **no_prior**: Fixed uninformed guess (`mass=0.5`, `mu=0.35`), no EKF
- **fixed_guess**: Fixed uninformed guess + online EKF updates
- **vlm_ekf**: VLM prior (object-class-dependent) + online EKF updates

## Design Decisions

- **Real mesh assets**: Objects from `assets/` are used for visualization and collision geometry approximated by bounding-box boxes for stable contact dynamics.
- **Density-based mass**: Mass is set via geom density so MuJoCo auto-computes realistic inertial properties, avoiding COM/geometry mismatches that cause objects to fall through the table.
- **Table friction**: Set to `0.001` because MuJoCo 3.8.0 uses the *maximum* (not minimum) of the two contacting geom friction coefficients.
- **Push height**: 50% of object height for stability.

## Notes

- Ollama must be running locally (`ollama serve`) for the VLM prior to query `llava:latest`. If Ollama is unavailable, the module falls back to mock priors.
- The trimesh warning `invalid value encountered in cast` is harmless and comes from some YCB mesh files.
