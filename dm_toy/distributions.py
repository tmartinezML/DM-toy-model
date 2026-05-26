import numpy as np
from abc import ABC, abstractmethod
from scipy.stats import multivariate_normal
from scipy.spatial.distance import cdist


class Distribution(ABC):
    """Base class for 2D distributions."""

    @abstractmethod
    def sample(self, n):
        """Sample n points from the distribution. Returns (n, 2) array."""
        pass

    @abstractmethod
    def log_prob(self, x):
        """Compute log probability density. x shape: (n, 2) or (2,). Returns (n,) or scalar."""
        pass

    @abstractmethod
    def score(self, x):
        """Compute score function (gradient of log prob). x shape: (n, 2) or (2,). Returns (n, 2) or (2,)."""
        pass

    def prob(self, x):
        """Compute probability density."""
        return np.exp(self.log_prob(x))

    @property
    def variance(self):
        """Compute variance of the distribution."""
        pass

    @abstractmethod
    def _compute_center_of_mass(self):
        """Compute center of mass of the distribution. Returns (2,) array."""
        pass

    @abstractmethod
    def _center_distribution(self):
        """Center the distribution at the origin by translating its components."""
        pass

    def get_center_of_mass(self):
        """Get current center of mass of the distribution. Returns (2,) array."""
        return self._compute_center_of_mass()


class ArrayDistribution(Distribution):

    def __init__(self, pdf, extent):
        """
        Initialize distribution defined by an array of probability values.
        This array approximates a continuous pdf over a grid of points in 2D space.

        Args:
            pdf: (k, k) array of probability values (not necessarily normalized)
            extent: single max. value for x and y (symmetric limits around origin)
        """
        self.pdf = np.asarray(pdf)
        assert (
            self.pdf.ndim == 2 and self.pdf.shape[0] == self.pdf.shape[1]
        ), f"PDF must be a square 2D array, got shape {self.pdf.shape}"
        self.pdf /= self.pdf.sum()  # Normalize to sum to 1
        self.limits = (-extent, extent)
        self.support = self._create_support(extent, self.pdf.shape)

        self._center_distribution()

    @classmethod
    def from_image(cls, image_path, extent):
        """Create ArrayDistribution from an image file (grayscale)."""
        from PIL import Image

        img = Image.open(image_path).convert("L")  # Convert to grayscale
        pdf = np.array(img, dtype=np.float32)
        return cls(pdf=pdf, extent=extent)

    def _create_support(self, extent, shape):
        """Create a grid of points corresponding to the PDF values."""
        k = shape[0]
        x = np.linspace(-extent, extent, k)
        y = np.linspace(-extent, extent, k)
        X, Y = np.meshgrid(x, y)
        support = np.stack([X.ravel(), Y.ravel()], axis=1)  # (k^2, 2)
        return support

    def sample(self, n):
        """Sample n points from the distribution."""
        indices = np.random.choice(len(self.pdf.ravel()), size=n, p=self.pdf.ravel())
        samples = self.support[indices]
        return samples

    @property
    def log_pdf(self):
        """Return a function that computes log probability density at given points."""
        return np.log(np.clip(self.pdf, 1e-20, None))

    @property
    def score_field(self):
        return np.gradient(
            self.log_pdf
        )  # (2, k, k) array of gradients in x and y directions

    def _closest_indices(self, x):
        """Find the indices of the closest support points to x."""
        dists = cdist(np.atleast_2d(x), self.support)  # (1, k^2)
        closest_indices = np.argmin(dists)
        return closest_indices

    def _closest_probs(self, x):
        """Get the probability values of the closest support points to x."""
        closest_probs = self.pdf.ravel()[self._closest_indices(x)]
        return closest_probs

    def prob(self, x):
        return self._closest_probs(x)

    def log_prob(self, x):
        """Compute log probability density at given points."""
        return np.log(np.maximum(self.prob(x), 1e-20))  # Avoid log(0)

    def score(self, x):
        """Compute score function (gradient of log prob)."""
        x = np.atleast_1d(x)
        is_1d = x.ndim == 1
        if is_1d:
            x = x.reshape(1, -1)

        closest_indices = self._closest_indices(x)
        score_x = self.score_field[0].ravel()[closest_indices]
        score_y = self.score_field[1].ravel()[closest_indices]
        score = np.stack([score_x, score_y], axis=1)  # (n, 2)
        return score[0] if is_1d else score

    def _compute_center_of_mass(self):
        """Compute center of mass as weighted average of support points."""
        com = np.sum(self.support * self.pdf.ravel()[:, np.newaxis], axis=0)
        return com

    def _center_distribution(self):
        """Center the distribution at the origin."""
        com = self._compute_center_of_mass()
        self.support -= com


class GaussianMixture(Distribution):
    """2D Gaussian Mixture Model."""

    def __init__(self, means=None, covariances=None, weights=None):
        """
        Initialize Gaussian mixture.

        Args:
            means: (k, 2) array of component means, or None for default 3-component mixture
            covariances: (k, 2, 2) array of component covariances, or None for default identity
            weights: (k,) array of component weights (normalized internally)
        """
        if means is None:
            # Default: 3-mode Gaussian mixture
            self.means = np.array([[-0.7, -0.7], [0.7, 0.0], [-0.7, 0.7]])
            self.covariances = 0.1 * np.array(
                [
                    [[0.1, 0.0], [0.0, 0.1]],
                    [[0.1, 0.0], [0.0, 0.1]],
                    [[0.1, 0.0], [0.0, 0.1]],
                ]
            )
            self.weights = np.array([1 / 3, 1 / 3, 1 / 3])
        else:
            self.means = np.asarray(means)
            if covariances is None:
                self.covariances = np.tile(np.eye(2), (len(means), 1, 1)) * 0.1
            else:
                self.covariances = np.asarray(covariances)
            if weights is None:
                self.weights = np.ones(len(means)) / len(means)
            else:
                self.weights = np.asarray(weights)
                self.weights = self.weights / self.weights.sum()

        self.k = len(self.means)
        self.covariances_inv = np.array(
            [np.linalg.inv(cov) for cov in self.covariances]
        )

        # Center the distribution at the origin
        self._center_distribution()

    def sample(self, n):
        """Sample n points from the mixture."""
        components = np.random.choice(self.k, size=n, p=self.weights)
        samples = np.zeros((n, 2))
        for i in range(self.k):
            mask = components == i
            n_i = mask.sum()
            samples[mask] = np.random.multivariate_normal(
                self.means[i], self.covariances[i], n_i
            )
        return samples

    def log_prob(self, x):
        """Compute log probability density."""
        x = np.atleast_1d(x)
        is_1d = x.ndim == 1
        if is_1d:
            x = x.reshape(1, -1)

        log_prob = np.zeros(len(x))
        for i in range(self.k):
            log_prob += self.weights[i] * multivariate_normal.pdf(
                x, self.means[i], self.covariances[i]
            )

        log_prob = np.log(np.maximum(log_prob, 1e-10))
        return log_prob[0] if is_1d else log_prob

    def score(self, x):
        """Compute score function (gradient of log prob)."""
        x = np.atleast_1d(x)
        is_1d = x.ndim == 1
        if is_1d:
            x = x.reshape(1, -1)

        n = len(x)
        score = np.zeros((n, 2))

        # Compute responsibilities (posterior probabilities)
        responsibilities = np.zeros((n, self.k))
        for i in range(self.k):
            responsibilities[:, i] = self.weights[i] * multivariate_normal.pdf(
                x, self.means[i], self.covariances[i]
            )

        total_prob = responsibilities.sum(axis=1, keepdims=True)
        responsibilities = responsibilities / np.maximum(total_prob, 1e-10)

        # Compute score as weighted sum of component gradients
        for i in range(self.k):
            diff = x - self.means[i]
            component_score = -diff @ self.covariances_inv[i].T
            score += responsibilities[:, i : i + 1] * component_score

        return score[0] if is_1d else score

    def _compute_center_of_mass(self):
        """Compute center of mass as weighted average of component means.

        Returns:
            com: (2,) array with center of mass coordinates
        """
        com = np.sum(self.weights[:, np.newaxis] * self.means, axis=0)
        return com

    def _center_distribution(self):
        """Center the distribution at the origin by subtracting the center of mass.

        This ensures that the weighted average of all component means is at the origin,
        which improves visualization by keeping the distribution centered in the frame.
        """
        com = self._compute_center_of_mass()
        self.means = self.means - com

    @property
    def variance(self):
        """Compute total variance of the mixture distribution."""
        # Variance of a mixture: Var[X] = E[Var[X|Z]] + Var[E[X|Z]]
        # Where Z is the component index
        # Mixture mean
        mean_mix = self.weights @ self.means

        # Per-component contributions
        component_traces = np.trace(self.covariances, axis1=1, axis2=2)
        mean_spread = np.sum((self.means - mean_mix) ** 2, axis=1)

        # Total variance of the mixture
        total_var = np.sum(self.weights * (component_traces + mean_spread))
        return total_var


class NoisedGaussianMixture(GaussianMixture):
    """
    Distribution of x_t = x_0 + sigma(t) * epsilon at time t.

    This is the marginal distribution obtained by convolving the base distribution
    with Gaussian noise according to the EDM sigma schedule.
    """

    def __new__(cls, base_distribution, sigma_t):
        if sigma_t == 0:
            return base_distribution
        else:
            return super().__new__(cls)

    def __init__(self, base_distribution, sigma_t):
        """
        Initialize noised distribution.

        Args:
            base_distribution: Base Distribution object (e.g. GaussianMixture)
            diffusion_process: DiffusionProcess object (sigma-based)
            sigma_t: Sigma value (sigma_min <= sigma_t <= sigma_max)
        """
        self.base_distribution = base_distribution
        self.sigma_t = sigma_t

        # Get sigma at time t
        self.var_t = self.sigma_t**2  # Noise variance in EDM formalism

        # For Gaussian mixture base, components remain Gaussian after convolution
        if isinstance(base_distribution, GaussianMixture):
            self.k = base_distribution.k
            self.weights = base_distribution.weights.copy()
            # Mean doesn't change: x_t = x_0 + sigma * noise, so E[x_t] = E[x_0]
            self.means = base_distribution.means.copy()
            # Convolve each component's covariance with noise
            # Cov[x_t] = Cov[x_0] + sigma^2 * I
            self.covariances = base_distribution.covariances + self.var_t * np.eye(2)
            self.covariances_inv = np.array(
                [np.linalg.inv(cov) for cov in self.covariances]
            )
        else:
            # Generic base distribution: use sampling/numerical estimation
            self.base_distribution = base_distribution
