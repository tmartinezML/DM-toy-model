import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


class Visualizer:
    """Visualization utilities for 2D diffusion processes."""

    def __init__(self, xlim=(-5, 5), ylim=(-5, 5), dpi=100):
        """
        Initialize visualizer.

        Args:
            xlim: X-axis limits
            ylim: Y-axis limits
            dpi: Figure DPI
        """
        self.xlim = xlim
        self.ylim = ylim
        self.dpi = dpi

    def visualize_timestep(self, trajectory_step, noised_dist, step_idx, num_steps):
        """
        Create three subplots (samples, density, score) for a timestep in the forward process.

        Args:
            trajectory_step: Dict from trajectory with keys 'sigma', 'samples'
            noised_dist: NoisedGaussianMixture at this timestep
            step_idx: Current step index (for title)
            num_steps: Total number of steps (for title)
        """
        sigma = trajectory_step["sigma"]
        samples = trajectory_step["samples"]

        # Create three subplots in one figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), tight_layout=True, dpi=self.dpi)

        # Samples subplot
        self.plot_samples(
            samples,
            title=f"Step {step_idx+1}/{num_steps}: σ={sigma:.3f}\nSamples",
            ax=axes[0],
        )

        # Density subplot
        self.plot_density(
            noised_dist.log_prob,
            title=f"Step {step_idx+1}/{num_steps}: σ={sigma:.3f}\nLog p(x)",
            ax=axes[1],
            resolution=100,
        )

        # Score field subplot
        self.plot_score_field(
            noised_dist.score,
            title=f"Step {step_idx+1}/{num_steps}: σ={sigma:.3f}\nScore ∇log p(x)",
            ax=axes[2],
            n_arrows=25,
        )
        return fig, axes

    def plot_samples(self, samples, title="", ax=None):
        """Plot scatter of samples."""
        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(5, 5))

        ax.scatter(samples[:, 0], samples[:, 1], alpha=0.6, s=30, color="purple")
        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_title(title, fontsize=12, fontweight="bold")
        # Remove axis labels and ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        return ax if fig is not None else fig, ax

    def plot_density(self, log_prob_fn, title="", ax=None, resolution=100, levels=50):
        """Plot probability density heatmap."""
        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(5, 5))

        x = np.linspace(*self.xlim, resolution)
        y = np.linspace(*self.ylim, resolution)
        X, Y = np.meshgrid(x, y)

        # Compute log probability on grid
        points = np.stack([X.ravel(), Y.ravel()], axis=1)
        Z = log_prob_fn(points).reshape(X.shape)

        # Plot heatmap (no colorbar)
        ax.contourf(X, Y, Z, levels=levels, cmap="viridis")
        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12, fontweight="bold")
        # Remove axis labels and ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        return ax if fig is not None else fig, ax

    def plot_score_field(self, score_fn, title="", ax=None, n_arrows=60):
        """Plot score function as vector field with fixed arrow lengths, color indicates magnitude."""
        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(5, 5))

        x = np.linspace(*self.xlim, n_arrows)
        y = np.linspace(*self.ylim, n_arrows)
        X, Y = np.meshgrid(x, y)

        # Compute score on grid
        points = np.stack([X.ravel(), Y.ravel()], axis=1)
        scores = score_fn(points)
        U = scores[:, 0].reshape(X.shape)
        V = scores[:, 1].reshape(X.shape)

        # Compute magnitude
        magnitude = np.sqrt(U**2 + V**2)

        # Normalize arrows to have equal length
        with np.errstate(divide="ignore", invalid="ignore"):
            U_norm = np.where(magnitude > 1e-6, U / magnitude, 0)
            V_norm = np.where(magnitude > 1e-6, V / magnitude, 0)

        # Plot vector field with fixed arrow length, color indicates magnitude
        ax.quiver(
            X,
            Y,
            U,
            V,
            # U_norm,
            # V_norm,
            np.log1p(magnitude),
            cmap="Purples",
            scale=12,
            width=0.003,
            scale_units="xy",
        )
        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_title(title, fontsize=12, fontweight="bold")
        # Remove axis labels and ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        return ax if fig is not None else fig, ax
