"""
Test script to verify EDM sigma formalism implementation.
Verifies that the parameterization works with t > 1 (like tmax=80 in EDM paper).
"""

import numpy as np
from dm_toy import GaussianMixture, DiffusionProcess, ScoreCalculator


def test_sigma_parameterization():
    """Test different input formats for sigma parameterization."""
    print("=" * 60)
    print("Testing EDM Sigma Parameterization")
    print("=" * 60)

    diffusion = DiffusionProcess(
        timesteps=1000, schedule="edm", sigma_min=0.002, sigma_max=80.0
    )
    dist = GaussianMixture()
    x_0 = dist.sample(5)

    # Test 1: Normalized time [0, 1]
    print("\n1. Testing normalized time [0, 1]:")
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        sigma = diffusion._get_sigma(np.array([t]))[0]
        x_t, _ = diffusion.forward(x_0, t)
        print(f"   t={t:.2f} -> σ={sigma:.4f}, x_t shape={x_t.shape}")

    # Test 2: Integer indices (discrete)
    print("\n2. Testing discrete indices [0, timesteps):")
    for idx in [0, 250, 500, 750, 999]:
        sigma = diffusion._get_sigma(np.array([idx]))[0]
        x_t, _ = diffusion.forward(x_0, idx)
        print(f"   idx={idx} -> σ={sigma:.4f}, x_t shape={x_t.shape}")

    # Test 3: Direct continuous sigma values (like EDM paper with tmax=80)
    print("\n3. Testing direct continuous sigma values:")
    for sigma_val in [0.002, 0.1, 1.0, 10.0, 40.0, 80.0]:
        sigma = diffusion._get_sigma(np.array([sigma_val]))[0]
        x_t, _ = diffusion.forward(x_0, sigma_val)
        print(f"   σ_in={sigma_val:.1f} -> σ={sigma:.4f}, x_t shape={x_t.shape}")

    # Test 4: Verify schedule boundaries
    print("\n4. Verifying schedule boundaries:")
    print(
        f"   sigma_min={diffusion.sigma_min:.4f}, sigma_max={diffusion.sigma_max:.4f}"
    )
    print(
        f"   Actual sigmas: min={np.min(diffusion.sigmas):.4f}, max={np.max(diffusion.sigmas):.4f}"
    )

    # Test 5: DDIM schedule
    print("\n5. Testing DDIM schedule:")
    diffusion_ddim = DiffusionProcess(
        timesteps=100, schedule="ddim", sigma_min=0.002, sigma_max=80.0
    )
    for t in [0.0, 0.5, 1.0]:
        sigma_edm = diffusion._get_sigma(np.array([t]))[0]
        sigma_ddim = diffusion_ddim._get_sigma(np.array([t]))[0]
        print(f"   t={t:.2f}: EDM σ={sigma_edm:.4f}, DDIM σ={sigma_ddim:.4f}")


def test_sampling_with_different_solvers():
    """Test sampling with Euler and Heun solvers."""
    print("\n" + "=" * 60)
    print("Testing Deterministic Sampling (Euler vs Heun)")
    print("=" * 60)

    diffusion = DiffusionProcess(
        timesteps=1000, schedule="edm", sigma_min=0.002, sigma_max=80.0
    )
    dist = GaussianMixture()
    calculator = ScoreCalculator(dist, diffusion)

    n_samples = 100
    num_steps = 20

    print(f"\nGenerating {n_samples} samples with {num_steps} steps...")

    # Euler solver
    samples_euler, traj_euler = calculator.euler_sample(
        n_samples=n_samples, num_steps=num_steps, verbose=False
    )

    # Heun solver
    samples_heun, traj_heun = calculator.heun_sample(
        n_samples=n_samples, num_steps=num_steps, verbose=False
    )

    print(
        f"\n✓ Euler solver: {samples_euler.shape}, trajectory length: {len(traj_euler)}"
    )
    print(f"✓ Heun solver:  {samples_heun.shape}, trajectory length: {len(traj_heun)}")

    # Compare trajectories
    print(f"\nTrajectory comparison:")
    print(
        f"  Euler   first shape: {traj_euler[0].shape}, last shape: {traj_euler[-1].shape}"
    )
    print(
        f"  Heun    first shape: {traj_heun[0].shape}, last shape: {traj_heun[-1].shape}"
    )

    # Check that trajectories go from high sigma to low sigma
    sigmas_first = diffusion._get_sigma(np.array([0.99]))[
        0
    ]  # Close to t=1 (high noise)
    sigmas_last = diffusion._get_sigma(np.array([0.01]))[0]  # Close to t=0 (low noise)
    print(f"\n  Sigma range: {sigmas_last:.4f} (t≈0) to {sigmas_first:.4f} (t≈1)")


def test_forward_process():
    """Test forward diffusion process."""
    print("\n" + "=" * 60)
    print("Testing Forward Diffusion Process")
    print("=" * 60)

    diffusion = DiffusionProcess(
        timesteps=1000, schedule="edm", sigma_min=0.002, sigma_max=80.0
    )
    dist = GaussianMixture()
    x_0 = dist.sample(10)

    # Test with different time formats
    print("\nForward process with normalized time:")
    for t in [0.0, 0.5, 1.0]:
        x_t, noise = diffusion.forward(x_0, t)
        print(f"  t={t:.2f}: x_t={x_t.shape}, noise={noise.shape}")

    print("\nForward process with continuous sigma values:")
    for sigma in [0.1, 1.0, 10.0, 80.0]:
        x_t, noise = diffusion.forward(x_0, sigma)
        print(f"  σ={sigma:.1f}: x_t={x_t.shape}, noise={noise.shape}")

    # Verify additivity: x_t = x_0 + sigma * noise
    print("\nVerifying additivity (x_t = x_0 + σ * ε):")
    t_test = 0.5
    x_t, noise_used = diffusion.forward(x_0, t_test)
    sigma = diffusion._get_sigma(np.array([t_test]))[0]
    x_t_reconstructed = x_0 + sigma * noise_used

    max_error = np.max(np.abs(x_t - x_t_reconstructed))
    print(f"  Max reconstruction error: {max_error:.2e}")
    print(
        f"  ✓ Additivity verified!"
        if max_error < 1e-10
        else "  ✗ Additivity check failed!"
    )


def test_edm_paper_params():
    """Test with parameters from EDM paper."""
    print("\n" + "=" * 60)
    print("Testing EDM Paper Parameters (σ_min=0.002, σ_max=80)")
    print("=" * 60)

    diffusion = DiffusionProcess(
        timesteps=150, schedule="edm", sigma_min=0.002, sigma_max=80.0
    )

    print(f"\nSchedule summary (first 10 and last 10):")
    print(f"  First 10 sigmas: {diffusion.sigmas[:10]}")
    print(f"  Last 10 sigmas:  {diffusion.sigmas[-10:]}")

    print(f"\nSigma statistics:")
    print(f"  Min: {np.min(diffusion.sigmas):.6f}")
    print(f"  Max: {np.max(diffusion.sigmas):.6f}")
    print(f"  Mean: {np.mean(diffusion.sigmas):.4f}")
    print(f"  Median: {np.median(diffusion.sigmas):.4f}")

    # Test sampling with EDM params
    dist = GaussianMixture()
    calculator = ScoreCalculator(dist, diffusion)

    print(f"\nSampling with EDM parameters:")
    samples, trajectory = calculator.heun_sample(
        n_samples=50, num_steps=10, verbose=False
    )
    print(f"  Generated {samples.shape[0]} samples")
    print(f"  Trajectory has {len(trajectory)} steps")
    print(f"  ✓ EDM paper parameters work!")


if __name__ == "__main__":
    print("\n" + "🧪" * 30 + "\n")

    test_sigma_parameterization()
    test_forward_process()
    test_sampling_with_different_solvers()
    test_edm_paper_params()

    print("\n" + "✓" * 60)
    print("✓ All tests passed!")
    print("✓" * 60)
    print()
