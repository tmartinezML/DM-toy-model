# DM Toy Model: Educational 2D Diffusion Model

An educational implementation of a 2D diffusion model for understanding how diffusion processes work. This project provides visualization and animation utilities for exploring diffusion dynamics.

## Features

- **2D Gaussian Mixture Distributions**: Easily define and sample from 2D distributions
- **Diffusion Process**: Forward and reverse diffusion with configurable noise schedules
- **Score Function**: Analytical score computation for Gaussian mixtures
- **Visualization**: Scatter plots, vector fields, density heatmaps, trajectory overlays
- **Animation**: Generate GIF/MP4 animations of diffusion trajectories

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
import numpy as np
from dm_toy import GaussianMixture, DiffusionProcess, ScoreCalculator, Visualizer

# Create a distribution
dist = GaussianMixture()

# Create diffusion process
diffusion = DiffusionProcess(timesteps=1000)

# Calculate scores
calculator = ScoreCalculator(dist, diffusion)

# Visualize
viz = Visualizer()

# Sample and plot
samples = dist.sample(1000)
ax = viz.scatter_plot(samples)
```

## Project Structure

- `dm_toy/`: Main package
  - `distributions.py`: Distribution classes with sampling and score computation
  - `diffusion.py`: Forward/reverse diffusion process
  - `score.py`: Score function and ideal denoiser
  - `visualization.py`: Plotting utilities
  - `animation.py`: Animation rendering
- `notebooks/`: Example Jupyter notebooks
  - `sampling.ipynb`: Basic sampling
  - `score_field.ipynb`: Score function visualization
  - `denoiser_output.ipynb`: Ideal denoiser
  - `diffusion_trajectory.ipynb`: Single trajectory
  - `diffusion_process.ipynb`: Full process visualization
- `tests/`: Unit tests

## Examples

See the `notebooks/` directory for interactive examples.

## License

Educational use only.
