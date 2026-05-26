# EDM Sigma Formalism Refactoring

## Overview
The diffusion process has been completely refactored from the alpha/beta formalism to the EDM (Elucidating the Design Space of Diffusion-Based Generative Models) sigma-based formalism. This provides a cleaner mathematical framework and support for deterministic ODE integration.

## Key Concepts

### Sigma Formalism
- **Forward process**: `x_t = x_0 + sigma(t) * noise`
- **Time parameterization**: `t ∈ [0, 1]` (continuous)
  - `t = 0`: clean data (sigma ≈ 0)
  - `t = 1`: pure noise (sigma ≈ large)
- **Noise schedules**: Only EDM and DDIM are now supported

### Deterministic Sampling
- All sampling is now **deterministic** (no stochasticity)
- Two ODE solvers available:
  - **Euler**: 1st-order, fast, simpler
  - **Heun**: 2nd-order, more accurate, ~2x score evaluations per step

## API Changes

### Old API (Alpha/Beta)
```python
# Old initialization
diffusion = DiffusionProcess(
    timesteps=1000, 
    schedule="ddim",  # Could be 'linear', 'cosine', 'exponential', 'ddim'
    beta_start=1e-4, 
    beta_end=0.02
)

# Old sampling (stochastic)
samples, traj = calculator.ddim_sample(n_samples=100, num_steps=50, eta=0.0)
```

### New API (Sigma)
```python
# New initialization
diffusion = DiffusionProcess(
    timesteps=1000,
    schedule="edm",  # Now only 'edm' or 'ddim'
    sigma_min=0.002,
    sigma_max=80.0
)

# New sampling (deterministic with Euler)
samples, traj = calculator.euler_sample(n_samples=100, num_steps=50)

# New sampling (deterministic with Heun - more accurate)
samples, traj = calculator.heun_sample(n_samples=100, num_steps=50)

# Or use general sample() with solver choice
samples, traj = calculator.sample(n_samples=100, num_steps=50, solver="euler")
```

## Migration Guide

### If using DiffusionProcess directly:

**Before:**
```python
diffusion = DiffusionProcess(timesteps=1000, schedule="cosine")
x_t, noise = diffusion.forward(x_0=data, t=np.array([500]))
alpha_t = diffusion.alphas[500]
```

**After:**
```python
diffusion = DiffusionProcess(timesteps=1000, schedule="edm")
x_t, noise = diffusion.forward(x_0=data, t=np.array([0.5]))  # t in [0,1]
sigma_t = diffusion._get_sigma(np.array([0.5]))
```

### If using ScoreCalculator for sampling:

**Before:**
```python
# DDIM sampling with stochasticity option
samples, trajectory = calculator.ddim_sample(
    n_samples=1000,
    num_steps=50,
    eta=0.0  # 0 = deterministic
)
```

**After:**
```python
# Euler solver (equivalent to old deterministic DDIM)
samples, trajectory = calculator.euler_sample(
    n_samples=1000,
    num_steps=50
)

# Heun solver for better quality
samples, trajectory = calculator.heun_sample(
    n_samples=1000,
    num_steps=50
)
```

## Removed Methods
- `ideal_denoiser()` → Use `denoiser()` instead
- `reverse_step()` → Use `euler_step()` or `heun_step()`
- `ddim_sample(eta=...)` → Use `euler_sample()` or `heun_sample()`

## New Methods
- `denoiser(x_t, sigma_t)`: Deterministic denoising using score
- `euler_step(x_t, t_curr, t_next)`: Single Euler ODE step
- `heun_step(x_t, t_curr, t_next)`: Single Heun ODE step
- `sample(n_samples, num_steps, solver)`: General ODE integration
- `euler_sample(n_samples, num_steps)`: Convenience wrapper
- `heun_sample(n_samples, num_steps)`: Convenience wrapper

## Notes on Noise Schedules

### EDM Schedule
Uses exponential scaling with power parameter ρ=7:
```
sigma_i = (sigma_max^(1/ρ) + i/(N-1) * (sigma_min^(1/ρ) - sigma_max^(1/ρ)))^ρ
```
- Provides smooth interpolation between noise levels
- Default: sigma_min=0.002, sigma_max=80.0

### DDIM Schedule
Linear in log-space:
```
sigma(t) = exp(log(sigma_max) + t * (log(sigma_min) - log(sigma_max)))
```
- Simpler, more direct control
- Useful for comparison studies

## Tips for Usage

1. **For most cases**: Use `heun_sample()` for best quality (slightly slower but more accurate)
2. **For quick sampling**: Use `euler_sample()` for fast iteration
3. **Number of steps**: Even 20-30 steps often work well with deterministic solvers
4. **Sigma bounds**: Adjust `sigma_min` and `sigma_max` based on your data scale

## Example Usage
```python
import numpy as np
from dm_toy.distributions import TwoMoonDistribution
from dm_toy.diffusion import DiffusionProcess
from dm_toy.score import ScoreCalculator

# Setup
dist = TwoMoonDistribution()
diffusion = DiffusionProcess(timesteps=1000, schedule="edm", sigma_min=0.002, sigma_max=80.0)
calculator = ScoreCalculator(dist, diffusion)

# Generate samples with Heun solver
samples, trajectory = calculator.heun_sample(n_samples=1000, num_steps=50)

# Visualize
print(f"Generated {samples.shape[0]} samples")
```
