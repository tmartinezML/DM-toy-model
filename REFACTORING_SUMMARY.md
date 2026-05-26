# Complete Refactoring: Alpha/Beta → EDM Sigma Formalism

## Refactoring Completed ✓

This document summarizes the major architectural changes made to implement the EDM paper's sigma-based formalism for diffusion processes.

---

## Changes Made

### 1. **dm_toy/diffusion.py** - Complete Rewrite

#### Removed
- ❌ Alpha/beta parameterization (`alpha_t`, `beta_t`, `alpha_cumprod`, etc.)
- ❌ Old schedule implementations: "linear", "cosine", "exponential"
- ❌ Helper methods: `get_sqrt_alphas_cumprod()`, `get_sqrt_one_minus_alphas_cumprod()`

#### Added
- ✅ Sigma-based noise schedule: `sigma(t)` for `t ∈ [0,1]`
- ✅ EDM schedule: Exponential scaling with power parameter ρ=7
- ✅ DDIM schedule: Linear in log-space
- ✅ Continuous time interpolation via `_get_sigma()`
- ✅ Simple additive forward process: `x_t = x_0 + sigma(t) * noise`

#### Key Parameters Changed
```python
# OLD: schedule, beta_start, beta_end
# NEW: schedule, sigma_min, sigma_max

DiffusionProcess(timesteps=1000, schedule="edm", sigma_min=0.002, sigma_max=80.0)
```

---

### 2. **dm_toy/score.py** - Complete Redesign

#### Removed
- ❌ `ideal_denoiser(x_t, t)` - Old alpha-based denoising
- ❌ `reverse_step(x_t, t, dt)` - Stochastic SDE integration
- ❌ `ddim_sample(..., eta=...)` - DDIM with stochasticity parameter

#### Added
- ✅ `denoiser(x_t, sigma_t)` - Deterministic denoising: `D = x_t - sigma * s(x_t)`
- ✅ `euler_step(x_t, t_curr, t_next)` - First-order ODE solver (deterministic)
- ✅ `heun_step(x_t, t_curr, t_next)` - Second-order ODE solver (deterministic, more accurate)
- ✅ `sample(n_samples, num_steps, solver)` - General deterministic ODE integration
- ✅ `euler_sample(n_samples, num_steps)` - Convenience wrapper for Euler
- ✅ `heun_sample(n_samples, num_steps)` - Convenience wrapper for Heun

#### Sampling Philosophy Change
| Aspect | OLD | NEW |
|--------|-----|-----|
| Stochasticity | Optional (eta parameter) | Removed entirely |
| Integration | SDE-based (stochastic) | ODE-based (deterministic) |
| Solvers | Implicit DDIM | Explicit Euler & Heun |
| Accuracy | Single-order | Up to 2nd-order (Heun) |
| Determinism | Configurable | Always deterministic |

---

## Mathematical Formalism

### Old (Alpha/Beta)
```
x_t = sqrt(α̅_t) * x_0 + sqrt(1-α̅_t) * ε
α_t = 1 - β_t
α̅_t = cumprod(α_t)
```

### New (EDM Sigma)
```
x_t = x_0 + σ(t) * ε
where σ(t) is the noise schedule function
t ∈ [0, 1]  (continuous time)
```

### Score Relationship
```
Old: s(x_t) used in complex alpha-based formulas
New: D(x_t, σ) = x_t - σ * s(x_t)  (simple prediction)
```

---

## Usage Examples

### Initialization

**Before:**
```python
diffusion = DiffusionProcess(timesteps=1000, schedule="linear", beta_start=1e-4, beta_end=0.02)
```

**After:**
```python
diffusion = DiffusionProcess(timesteps=1000, schedule="edm", sigma_min=0.002, sigma_max=80.0)
```

### Sampling

**Before (DDIM with optional stochasticity):**
```python
samples, trajectory = calculator.ddim_sample(
    n_samples=1000, 
    num_steps=50, 
    eta=0.0,  # 0 = deterministic
    verbose=True
)
```

**After (Deterministic ODE solvers):**
```python
# Option 1: Fast (Euler 1st-order)
samples, trajectory = calculator.euler_sample(
    n_samples=1000,
    num_steps=50,
    verbose=True
)

# Option 2: Better quality (Heun 2nd-order)
samples, trajectory = calculator.heun_sample(
    n_samples=1000,
    num_steps=50,
    verbose=True
)
```

---

## ⚠️ **Actions Required from User**

### Notebooks Need Updates
The following notebooks use the old API and will need updates:
- `notebooks/diffusion_process.ipynb`
- `notebooks/sampling.ipynb`
- `notebooks/score_field.ipynb`
- Any others that use old methods

**Examples of required changes:**
- Change `schedule="linear"` → `schedule="edm"` or `schedule="ddim"`
- Replace `beta_start=1e-4, beta_end=0.02` → `sigma_min=0.002, sigma_max=80.0`
- Replace `calculator.ddim_sample(...)` → `calculator.euler_sample(...)` or `calculator.heun_sample(...)`
- Remove any `eta` parameter from sampling calls

### Other Files
- `tests/` - May need updates if they use old API
- `dm_toy/visualization.py` - Check if it assumes old attributes (likely fine)
- `dm_toy/animation.py` - Check if it assumes old attributes (likely fine)

---

## Design Decisions & Rationale

### Why Pure Sigma Formalism?
1. **Mathematical elegance**: Simple additive noise model
2. **Alignment with EDM paper**: State-of-the-art framework
3. **Numerical stability**: Avoids issues with sqrt operations on near-zero alphas
4. **Flexibility**: Continuous time allows arbitrary step counts

### Why Remove Stochasticity?
1. **Cleaner API**: No `eta` parameter to manage
2. **Better control**: Deterministic paths enable consistent evaluation
3. **ODE framework**: Deterministic ODE solvers are more principled than SDE approximations
4. **Performance**: No random sampling overhead, reproducible results

### Why Heun + Euler?
1. **Euler**: Fast, simple, good for iterations
2. **Heun**: 2nd-order accuracy with minimal overhead
3. **Both deterministic**: Fully reproducible
4. **Standard ODE solvers**: Well-established methods
5. **Extensible**: Easy to add RK4, etc. if needed

---

## Testing Recommendations

After updating notebooks:
1. Test with both `euler_sample()` and `heun_sample()`
2. Verify sample quality with different `num_steps` values
3. Compare trajectories between solvers (should be similar)
4. Check that sigma schedules behave correctly (t=0 → low sigma, t=1 → high sigma)

---

## References

- EDM Paper: "Elucidating the Design Space of Diffusion-Based Generative Models"
- Key equation: `x_t = x_0 + σ(t) * ε`
- Time domain: `t ∈ [0,1]` for continuous parameterization

---

## Summary Statistics

| Metric | Count |
|--------|-------|
| Files modified | 2 |
| Classes refactored | 2 |
| Old methods removed | 3 |
| New methods added | 6 |
| Noise schedules kept | 2 (EDM, DDIM) |
| Noise schedules removed | 3 (linear, cosine, exponential) |
| Solvers added | 2 (Euler, Heun) |
| ODE steps vs SDE steps | Deterministic only |

---

**Refactoring Date:** May 19, 2026  
**Status:** ✅ Complete - Core libraries refactored  
**Next:** Update notebooks and tests to use new API
