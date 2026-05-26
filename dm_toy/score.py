import numpy as np
from .distributions import NoisedGaussianMixture


class ScoreCalculator:
    """Calculate score functions and perform deterministic ODE integration.

    Uses EDM sigma-based formalism with deterministic Euler and Heun solvers.
    """

    def __init__(self, distribution, diffusion_process):
        """
        Initialize score calculator.

        Args:
            distribution: Distribution object with score() method
            diffusion_process: DiffusionProcess object (sigma-based)
        """
        self.distribution = distribution
        self.diffusion_process = diffusion_process

    def score_function(self, x_t, sigma_t=None):
        """
        Compute score function (gradient of log p) at x_t.

        Args:
            x_t: Samples (n, 2) or (2,)
            sigma_t: Noise level (scalar)

        Returns:
            score: Score values (n, 2) or (2,)
        """
        if sigma_t is None:
            return self.distribution.score(x_t)

        noised_dist = NoisedGaussianMixture(self.distribution, sigma_t)
        return noised_dist.score(x_t)

    def denoiser(self, x_t, sigma_t):
        """
        Deterministic denoiser output using score function.

        In EDM formalism: D(x_t, sigma) = (x_t - sigma * s(x_t)) / (1 + 0)
        Where s(x_t) is the score function.

        Simplified: D(x_t, sigma) = x_t - sigma * s(x_t)
        (This is the predicted clean sample)

        Args:
            x_t: Noisy samples (n, 2) or (2,)
            sigma_t: Noise level(s) (scalar or array)

        Returns:
            denoised: Denoised estimate (n, 2) or (2,)
        """
        x_t = np.atleast_2d(x_t)
        score = self.score_function(x_t, sigma_t)

        # Reshape sigma for broadcasting
        sigma_t = np.atleast_1d(sigma_t)
        if sigma_t.ndim == 1:
            sigma_t = sigma_t.reshape(-1, 1)

        # Predicted clean sample: x_0 = x_t - sigma * score
        denoised = x_t - sigma_t**2 * score
        return denoised

    def euler_step(self, x_t, sigma_t, sigma_next, verbose=False):
        """
        Single Euler ODE solver step (deterministic).

        Integrates the ODE: dx/dsigma * dsigma

        Euler step: x_next = x_t - (sigma_next - sigma_t) * score(x_t)

        Args:
            x_t: Current sample (n, 2)
            sigma_t: Current noise level (scalar)
            sigma_next: Next noise level (scalar)
            verbose: Print progress

        Returns:
            x_next: Sample at next noise level (n, 2)
        """
        x_t = np.atleast_2d(x_t)

        # Get score at current position
        score = self.score_function(x_t, sigma_t)
        noise_pred = -(sigma_t**2) * score  # Noise prediction from score

        # Euler step: move along score direction
        # x_next = x_t - (sigma_next - sigma_t) * score
        x_next = x_t - (sigma_next - sigma_t) * score

        if verbose:
            print(f"Euler step: sigma {sigma_t:.4f} -> {sigma_next:.4f}")

        return x_next, noise_pred

    def heun_step(self, x_t, sigma_t, sigma_next, verbose=False):
        """
        Single Heun 2nd-order ODE solver step (deterministic).

        Heun's method:
        - Compute slope at current point (Euler predictor)
        - Compute slope at predicted next point
        - Average the two slopes for better accuracy

        This is more accurate than Euler while remaining deterministic.

        Args:
            x_t: Current sample (n, 2)
            sigma_t: Current noise level (scalar)
            sigma_next: Next noise level (scalar)
            verbose: Print progress

        Returns:
            x_next: Sample at next noise level (n, 2)
        """
        x_t = np.atleast_2d(x_t)

        delta_sigma = sigma_next - sigma_t

        # Stage 1: Euler predictor using current score
        score_t = self.score_function(x_t, sigma_t)
        noise_pred = -(sigma_t**2) * score_t  # Noise prediction from score
        x_pred = x_t - delta_sigma * score_t

        # Stage 2: Score at predicted point
        score_next = self.score_function(x_pred, sigma_next)

        # Heun corrector: average the two slopes
        x_next = x_t - delta_sigma * (score_t + score_next) / 2.0

        if verbose:
            print(f"Heun step: sigma {sigma_t:.4f} -> {sigma_next:.4f}")

        return x_next, noise_pred

    def sample(self, n_samples, solver="euler", verbose=False):
        """
        Generate samples using deterministic ODE integration.

        Starts from pure noise (high sigma) and integrates down to clean data (low sigma)
        using specified ODE solver (Euler or Heun).

        Args:
            n_samples: Number of samples to generate
            solver: 'euler' or 'heun' for the ODE solver
            verbose: Print progress

        Returns:
            samples: Generated samples (n_samples, 2)
            trajectory: List of samples at each step (for visualization)
        """
        if solver not in ["euler", "heun"]:
            raise ValueError(f"Unknown solver: {solver}. Use 'euler' or 'heun'.")

        # Sigma schedule: start from sigma_max (high noise), end at sigma_min (low noise)
        sigmas = self.diffusion_process.sigmas

        # Initialize from pure noise
        x_t = np.random.randn(n_samples, 2) * sigmas[0]
        trajectory = [
            {
                "samples": x_t.copy(),
                "sigma": sigmas[0],
                "noise": x_t.copy(),
            }
        ]

        # Choose solver function
        step_func = self.heun_step if solver == "heun" else self.euler_step

        for i in range(len(sigmas) - 1):
            sigma_t = sigmas[i]
            sigma_next = sigmas[i + 1]

            # Take one ODE solver step
            x_t, noise_pred = step_func(x_t, sigma_t, sigma_next, verbose=verbose)
            trajectory.append(
                {"samples": x_t.copy(), "sigma": sigma_next, "noise": noise_pred}
            )

        return x_t, trajectory

    def euler_sample(self, n_samples, verbose=False):
        """
        Generate samples using Euler solver.

        Convenience wrapper around sample() with solver='euler'.

        Args:
            n_samples: Number of samples to generate
            num_steps: Number of integration steps
            verbose: Print progress

        Returns:
            samples: Generated samples (n_samples, 2)
            trajectory: List of samples at each step (for visualization)
        """
        return self.sample(n_samples, solver="euler", verbose=verbose)

    def heun_sample(self, n_samples, verbose=False):
        """
        Generate samples using Heun 2nd-order solver.

        Convenience wrapper around sample() with solver='heun'.

        Args:
            n_samples: Number of samples to generate
            num_steps: Number of integration steps
            verbose: Print progress

        Returns:
            samples: Generated samples (n_samples, 2)
            trajectory: List of samples at each step (for visualization)
        """
        return self.sample(n_samples, solver="heun", verbose=verbose)
