import numpy as np
from dm_toy import (
    GaussianMixture,
    DiffusionProcess,
    ScoreCalculator,
    NoisedGaussianMixture,
)


def test_gaussian_mixture_basic():
    """Test basic Gaussian mixture functionality."""
    dist = GaussianMixture()

    # Test sampling
    samples = dist.sample(100)
    assert samples.shape == (100, 2)

    # Test log_prob
    log_probs = dist.log_prob(samples)
    assert log_probs.shape == (100,)
    assert np.all(np.isfinite(log_probs))

    # Test score
    scores = dist.score(samples)
    assert scores.shape == (100, 2)
    assert np.all(np.isfinite(scores))


def test_diffusion_process():
    """Test diffusion process with sigma formalism."""
    diffusion = DiffusionProcess(
        timesteps=100, schedule="edm", sigma_min=0.002, sigma_max=80.0
    )

    x_0 = np.random.randn(10, 2)

    # Test forward process
    x_t, noise = diffusion.forward(x_0, t=0.5)
    assert x_t.shape == (10, 2)
    assert noise.shape == (10, 2)

    # Check sigma schedule
    assert len(diffusion.sigmas) == 100
    assert diffusion.sigmas[0] >= 0  # sigma_min
    assert diffusion.sigmas[-1] <= diffusion.sigma_max  # sigma_max

    # Test _get_sigma with different input formats
    sigma_normalized = diffusion._get_sigma(np.array([0.5]))
    assert sigma_normalized.shape == (1,)
    assert sigma_normalized[0] > 0


def test_score_calculator():
    """Test score calculator with new sigma formalism."""
    dist = GaussianMixture()
    diffusion = DiffusionProcess(
        timesteps=100, schedule="edm", sigma_min=0.002, sigma_max=80.0
    )
    calculator = ScoreCalculator(dist, diffusion)

    # Test denoiser
    x_0 = dist.sample(10)
    x_t, _ = diffusion.forward(x_0, t=0.5)
    sigma_t = diffusion._get_sigma(np.array([0.5]))[0]

    x_0_hat = calculator.denoiser(x_t, sigma_t)
    assert x_0_hat.shape == (10, 2)
    assert np.all(np.isfinite(x_0_hat))

    # Test Euler sampling
    samples_euler, traj_euler = calculator.euler_sample(n_samples=10, num_steps=20)
    assert samples_euler.shape == (10, 2)
    assert len(traj_euler) == 20
    assert np.all(np.isfinite(samples_euler))

    # Test Heun sampling
    samples_heun, traj_heun = calculator.heun_sample(n_samples=10, num_steps=20)
    assert samples_heun.shape == (10, 2)
    assert len(traj_heun) == 20
    assert np.all(np.isfinite(samples_heun))


def test_noised_distribution():
    """Test noised distribution with sigma formalism."""
    dist = GaussianMixture()
    diffusion = DiffusionProcess(
        timesteps=100, schedule="edm", sigma_min=0.002, sigma_max=80.0
    )

    # Create noised distribution
    noised_dist = NoisedGaussianMixture(dist, diffusion, t=0.5)

    # Test sampling
    samples = noised_dist.sample(50)
    assert samples.shape == (50, 2)
    assert np.all(np.isfinite(samples))

    # Test log_prob
    log_probs = noised_dist.log_prob(samples)
    assert log_probs.shape == (50,)
    assert np.all(np.isfinite(log_probs))

    # Test score
    scores = noised_dist.score(samples)
    assert scores.shape == (50, 2)
    assert np.all(np.isfinite(scores))


if __name__ == "__main__":
    test_gaussian_mixture_basic()
    test_diffusion_process()
    test_score_calculator()
    test_noised_distribution()
    print("All tests passed!")
