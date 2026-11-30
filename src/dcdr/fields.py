"""Synthetic images used in the experiments."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import KDTree

PHI = (1 + 5 ** 0.5) / 2


def grf(n: int, sigma: float, seed: int) -> np.ndarray:
    """Gaussian random field: white noise smoothed with a Gaussian of width sigma, standardised."""
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.standard_normal((n, n)), sigma=sigma)
    return (field - field.mean()) / (field.std() + 1e-12)


def spectral_gamma(field: np.ndarray) -> float:
    """BBKS spectral parameter gamma = l2^2 / (l0 l4) of a square field."""
    n = field.shape[0]
    pk = (np.abs(np.fft.fft2(field)) ** 2 / n ** 2).ravel()
    kx = np.fft.fftfreq(n) * n
    k = np.sqrt(np.add.outer(kx ** 2, kx ** 2)).ravel()
    l0, l2, l4 = [(pk * k ** p).sum() for p in [1, 3, 5]]
    return float(np.clip(l2 ** 2 / (l0 * l4 + 1e-30), 0.0, 1.0))


def voronoi_distance_map(n_grains: int, seed: int, n: int = 128) -> np.ndarray:
    """Distance to the nearest of n_grains uniformly random seeds (a Voronoi grain map)."""
    rng = np.random.default_rng(seed)
    seeds = rng.random((n_grains, 2)) * n
    grid = np.mgrid[0:n, 0:n].reshape(2, -1).T
    dist, _ = KDTree(seeds).query(grid)
    return dist.reshape(n, n)


def smooth_profile(rng, n: int = 128, s: float = 3.0) -> np.ndarray:
    """A random smooth periodic profile of mean 0 and mean square 1."""
    g = gaussian_filter1d(rng.standard_normal(n), s, mode="wrap")
    g -= g.mean()
    return g / np.linalg.norm(g) * np.sqrt(n)


def wave(period: float, rng, kind: str, n: int = 128) -> np.ndarray:
    """Synthetic patterns indexed by row i.

    standing:   sin(2 pi i / L + phase) g(x)            (all rows are +-g)
    travelling: cos(ph_i) g1(x) + sin(ph_i) g2(x)       (rows lie on a circle)
    quasi:      sum of two travelling waves, periods L and L * golden ratio (a torus)
    aperiodic:  Gaussian field with vertical width L / 4 and horizontal width 3
    """
    i = np.arange(n)[:, None]
    if kind == "standing":
        return np.sin(2 * np.pi * i / period + rng.uniform(0, 2 * np.pi)) * smooth_profile(rng, n)[None, :]
    if kind == "travelling":
        ph = 2 * np.pi * i / period + rng.uniform(0, 2 * np.pi)
        return np.cos(ph) * smooth_profile(rng, n) + np.sin(ph) * smooth_profile(rng, n)
    if kind == "quasi":
        return wave(period, rng, "travelling", n) + wave(period * PHI, rng, "travelling", n)
    if kind == "aperiodic":
        return gaussian_filter(rng.standard_normal((n, n)), (period / 4, 3.0), mode="reflect")
    raise ValueError(kind)


def add_noise(f: np.ndarray, level: float, rng) -> np.ndarray:
    """Standardise f and add white noise of standard deviation `level`."""
    f = (f - f.mean()) / f.std()
    return f + level * rng.standard_normal(f.shape)


def separable_field(rows: int, width: int, sigma_x: float, sigma_y: float, rng) -> np.ndarray:
    """Stationary field smoothed by sigma_x across rows and sigma_y along rows (margin cropped).

    Its exact row correlation is exp(-(i - j)^2 / (4 sigma_x^2)).
    """
    pad = int(6 * max(sigma_x, sigma_y)) + 4
    f = gaussian_filter(rng.standard_normal((rows + 2 * pad, width + 2 * pad)), (sigma_x, sigma_y))
    return f[pad:pad + rows, pad:pad + width]


def noisy_travelling_wave(rows: int, width: int, period: float, sigma_y: float, eta: float, rng) -> np.ndarray:
    """cos(ph_i) g1 + sin(ph_i) g2 + eta * noise; exact row correlation cos(2 pi (i-j)/L) / (1 + eta^2)."""
    ph = 2 * np.pi * np.arange(rows)[:, None] / period + rng.uniform(0, 2 * np.pi)

    def prof():
        g = gaussian_filter1d(rng.standard_normal(width + 64), sigma_y)[32:32 + width]
        return (g - g.mean()) / g.std()

    noise = gaussian_filter(rng.standard_normal((rows, width + 64)), (0, sigma_y))[:, 32:32 + width]
    noise /= noise.std()
    return np.cos(ph) * prof() + np.sin(ph) * prof() + eta * noise
