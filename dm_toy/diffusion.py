from unittest import case

import numpy as np
from soupsieve import match


class DiffusionProcess:
    """Forward diffusion process using EDM sigma-based formalism.

    Following the EDM paper: x_t = x_0 + sigma(t) * noise
    Time parameterization: t is the noise level sigma (continuous)
    - t in [sigma_min, sigma_max] for continuous integration

    - Integer indices for discrete timesteps
    """

    def __init__(self, timesteps=50, schedule="edm", sigma_min=0.002, sigma_max=80.0):
        """
        Initialize diffusion process with sigma-based formalism.

        Args:
            timesteps: Number of discrete timesteps for sampling
            schedule: Noise schedule ('edm' or 'ddim')
            sigma_min: Minimum noise level (t_min, clean data, near 0)
            sigma_max: Maximum noise level (t_max, pure noise, e.g., 80)
        """
        self.timesteps = timesteps
        self.schedule = schedule
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        self._compute_sigma_schedule()

    def _compute_sigma_schedule(self):
        """Compute sigma(t) noise schedule.

        Creates discrete sigma values from sigma_min to sigma_max.
        These are used for sampling and interpolation.
        """
        indices = np.linspace(0, 1, self.timesteps)
        match self.schedule:
            case "linear":
                # Linear schedule: sigma_i = sigma_max - i/(N-1) * (sigma_max - sigma_min)
                # Provides even spacing in sigma space
                self.sigmas = self.sigma_max - indices * (
                    self.sigma_max - self.sigma_min
                )

            case "edm":
                # EDM schedule: sigma_i = (sigma_max^(1/rho) + i/(N-1) * (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho
                # With rho=7 (from EDM paper)
                # This provides smooth exponential-like spacing
                rho = 7.0

                # Compute sigmas using power interpolation
                sigma_min_rho_inv = self.sigma_min ** (1.0 / rho)
                sigma_max_rho_inv = self.sigma_max ** (1.0 / rho)

                sigmas_rho_inv = sigma_max_rho_inv + indices * (
                    sigma_min_rho_inv - sigma_max_rho_inv
                )
                self.sigmas = sigmas_rho_inv**rho

            case "ddim":
                # DDIM linear schedule in log-space
                # Provides even spacing in log-sigma spac
                log_sigmas = np.log(self.sigma_max) + indices * (
                    np.log(self.sigma_min) - np.log(self.sigma_max)
                )
                self.sigmas = np.exp(log_sigmas)

            case _:
                raise ValueError(f"Unknown schedule: {self.schedule}")

        # For interpolation: map discrete sigmas to normalized [0,1] indices
        self.sigma_indices = np.linspace(0, 1, len(self.sigmas))

    def generate_forward_trajectory(
        self,
        x_0,
    ):
        trajectory = [{"sigma": 0, "samples": x_0.copy(), "noise": x_0 * 0}]

        x_t = x_0
        for sigma_t in np.flip(self.sigmas):
            x_t, noise = self.forward_step(x_t, sigma_t)

            trajectory.append({"sigma": sigma_t, "samples": x_t, "noise": noise})

        return trajectory

    def forward_step(self, x_tminus1, t, noise=None):
        """
        Forward diffusion: x_t = x_0 + sigma(t) * noise

        Args:
            x_0: Initial clean samples (n, 2)
            t: Time points. Can be:
               - Continuous sigma values (e.g., t=80, t=0.5)
               - Normalized [0, 1] (maps to [sigma_max, sigma_min])
               - Integer indices (discrete timesteps 0 to timesteps-1)
            noise: Gaussian noise (n, 2), sampled if None

        Returns:
            x_t: Noisy samples (n, 2)
            noise: The noise used
        """
        if noise is None:
            noise = np.random.randn(*x_tminus1.shape)

        x_tminus1 = np.atleast_2d(x_tminus1)
        t = np.atleast_1d(t)

        # Get sigma(t) by interpolating the schedule
        sigma_t = self._get_sigma(t)
        sigma_tminus1 = self._get_sigma(t - 1)  # Previous timestep

        # Reshape for broadcasting if needed
        if sigma_t.ndim == 1:
            sigma_t = sigma_t.reshape(-1, 1)
        if sigma_tminus1.ndim == 1:
            sigma_tminus1 = sigma_tminus1.reshape(-1, 1)

        # Forward process: x_t = x_0 + sigma(t) * noise
        x_t = x_tminus1 + np.sqrt(sigma_t**2 - sigma_tminus1**2) * noise
        return x_t, noise

    def forward_jump(self, x_0, t, noise=None):
        """
        Forward diffusion: x_t = x_0 + sigma(t) * noise

        Args:
            x_0: Initial clean samples (n, 2)
            t: Time points. Can be:
               - Continuous sigma values (e.g., t=80, t=0.5)
               - Normalized [0, 1] (maps to [sigma_max, sigma_min])
               - Integer indices (discrete timesteps 0 to timesteps-1)
            noise: Gaussian noise (n, 2), sampled if None

        Returns:
            x_t: Noisy samples (n, 2)
            noise: The noise used
        """
        if noise is None:
            noise = np.random.randn(*x_0.shape)

        x_0 = np.atleast_2d(x_0)
        t = np.atleast_1d(t)

        # Get sigma(t) by interpolating the schedule
        sigma_t = self._get_sigma(t)

        # Reshape for broadcasting if needed
        if sigma_t.ndim == 1:
            sigma_t = sigma_t.reshape(-1, 1)

        # Forward process: x_t = x_0 + sigma(t) * noise
        x_t = x_0 + sigma_t * noise
        return x_t, noise

    def _get_sigma(self, t):
        """
        Get sigma(t) for time point(s) t.

        Supports two input formats:
        1. Integer indices: 0 <= t < timesteps (discrete timestep indices)
        2. Direct sigma values: sigma_min <= t <= sigma_max (noise levels)

        Args:
            t: Time point(s) - integer indices (int) or direct sigma values (float)

        Returns:
            sigma(t): Noise level(s)
        """
        t_array = np.atleast_1d(t)

        # Case 1: Integer indices
        # If the input is an integer type, we treat it as an index into the sigma schedule
        if np.issubdtype(t_array.dtype, np.integer):
            indices = np.clip(t_array, 0, self.timesteps - 1)
            return self.sigmas[indices]

        # Case 2: Direct sigma values (floats)
        else:
            # Clamp to valid range and return value directly
            return np.clip(t_array, self.sigma_min, self.sigma_max)

    def get_timesteps(self):
        """Return array of discrete timestep indices."""
        return np.arange(self.timesteps)
