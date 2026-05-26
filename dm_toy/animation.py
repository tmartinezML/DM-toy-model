import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
from matplotlib.animation import PillowWriter

from .diffusion import DiffusionProcess
from .visualization import Visualizer
from .distributions import NoisedGaussianMixture


class Animator:
    """Animation utilities for diffusion processes."""

    def __init__(self, visualizer, output_dir="./output", fps=10):
        """
        Initialize animator.

        Args:
            visualizer: Visualizer object
            output_dir: Directory to save animations
            fps: Frames per second for video
        """
        self.visualizer = visualizer
        self.output_dir = output_dir
        self.fps = fps
        os.makedirs(output_dir, exist_ok=True)

    def score_field_process_animation(
        self,
        trajectory,
        base_dist,
        output_filename="score_field_process.gif",
        plot_kw={},
        **animation_kwargs,
    ):
        return self._field_process_animation(
            trajectory=trajectory,
            base_dist=base_dist,
            plot_fn="plot_score_field",
            dist_field="score",
            output_filename=output_filename,
            plot_kw=plot_kw,
            **animation_kwargs,
        )

    def density_process_animation(
        self,
        trajectory,
        base_dist,
        output_filename="density_process.gif",
        plot_kw={},
        **animation_kwargs,
    ):
        """
        Create an animated GIF of the forward diffusion process showing density evolution.

        Args:
            trajectory: List of trajectory dictionaries with 'sigma' and 'samples' keys
            base_dist: Base distribution (for computing log_prob and score)
            output_filename: Path to save the animation GIF
            fps: Frames per second for animation, default 10
        Returns:
            fig: Matplotlib figure object for preview in notebook
        """
        return self._field_process_animation(
            trajectory=trajectory,
            base_dist=base_dist,
            plot_fn="plot_density",
            dist_field="log_prob",
            output_filename=output_filename,
            plot_kw=plot_kw,
            **animation_kwargs,
        )

    def _field_process_animation(
        self,
        trajectory,
        base_dist,
        plot_fn,
        dist_field,
        output_filename="field_process.gif",
        plot_kw={},
        **animation_kwargs,
    ):
        n_frames = len(trajectory)

        def update_frame_fn(frame_idx, ax):
            """Update function for animation."""
            ax.clear()

            traj_step = trajectory[frame_idx]
            sigma_t = traj_step["sigma"]

            # Create NoisedGaussianMixture for this timestep
            noised_dist = NoisedGaussianMixture(base_dist, sigma_t)

            getattr(self.visualizer, plot_fn)(
                getattr(noised_dist, dist_field),
                ax=ax,
                **plot_kw,
                # Title is set below.
            )

            # Add title with sigma value
            ax.set_title(
                f"Forward Diffusion Process\nStep {frame_idx+1}/{n_frames}: σ = {sigma_t:.4f}",
                fontsize=14,
                fontweight="bold",
            )

        default_kw = dict(fps=self.fps)
        return self.create_animation(
            update_frame_fn=update_frame_fn,
            n_frames=n_frames,
            output_filename=os.path.join(self.output_dir, output_filename),
            **(default_kw | animation_kwargs),
        )

    def samples_process_animation(
        self,
        trajectory,
        output_filename="samples_process.gif",
        show_title=True,
        **animation_kwargs,
    ):
        """
        Create an animated GIF of the forward diffusion process.

        Args:
            trajectory: List of trajectory dictionaries with 'sigma' and 'samples' keys
            output_filename: Path to save the animation GIF
            fps: Frames per second for animation, default 10
            show_title: Whether to show sigma value in each frame, default True

        Returns:
            fig: Matplotlib figure object for preview in notebook
        """
        n_frames = len(trajectory)

        def update_frame_fn(frame_idx, ax):
            """Update function for animation."""
            ax.clear()

            traj_step = trajectory[frame_idx]
            sigma_t = traj_step["sigma"]
            samples = traj_step["samples"]

            self.visualizer.plot_samples(
                samples,
                ax=ax,
                # Title is set below.
            )

            # Add title with sigma value
            if show_title:
                ax.set_title(
                    f"Forward Diffusion Process\nStep {frame_idx+1}/{n_frames}: σ = {sigma_t:.4f}",
                    fontsize=14,
                    fontweight="bold",
                )

        default_kw = dict(fps=self.fps)
        return self.create_animation(
            update_frame_fn=update_frame_fn,
            n_frames=n_frames,
            output_filename=os.path.join(self.output_dir, output_filename),
            **(default_kw | animation_kwargs),
        )

    def create_animation(
        self,
        update_frame_fn,
        n_frames,
        output_filename,
        fps=10,
    ):
        """
        Create an animated GIF of the forward diffusion process.

        Args:
            update_frame_fn: Function to update animation frame
            n_frames: Number of frames in the animation
            output_filename: Path to save the animation GIF
            fps: Frames per second for animation, default 10

        Returns:
            fig: Matplotlib figure object for preview in notebook
        """

        # Create figure and axis
        fig, ax = plt.subplots(figsize=(8, 8))

        update_frame = lambda frame_idx: update_frame_fn(frame_idx, ax)

        # Create animation
        # interval = 1000 / fps gives milliseconds per frame
        interval_ms = 1000 / fps
        anim = animation.FuncAnimation(
            fig,
            update_frame,
            frames=n_frames,
            interval=interval_ms,
            repeat=True,
            repeat_delay=2000,
        )

        # Save animation
        print(f"Creating animation with {n_frames} frames at {fps} fps...")
        writer = PillowWriter(fps=fps)
        anim.save(output_filename, writer=writer)
        print(f"✓ Animation saved to {output_filename}")

        return fig
