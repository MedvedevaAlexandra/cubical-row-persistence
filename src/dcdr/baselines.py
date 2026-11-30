"""Non-topological baselines."""
from __future__ import annotations

import numpy as np


def vertical_acf(f: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Autocorrelation over the whole image for vertical shifts D = 0..max_lag (default M/4)."""
    m = f.shape[0]
    max_lag = m // 4 if max_lag is None else max_lag
    g = f - f.mean()
    var = (g ** 2).mean()
    return np.array([(g[: m - d] * g[d:]).mean() / var for d in range(max_lag + 1)])


def row_correlation(f: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix of the rows of f."""
    r = f - f.mean(axis=1, keepdims=True)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    return r @ r.T


def acf_return(f: np.ndarray, max_lag: int) -> list[float]:
    """Period-invariant summary: highest ACF value after its first zero crossing, and its lag."""
    a = vertical_acf(f, max_lag=max_lag)
    z = int(np.argmax(a < 0)) if (a < 0).any() else len(a) - 1
    return [float(a[z:].max()), float(a[z:].argmax() + z)]


def svd_energy(f: np.ndarray) -> list[float]:
    """Share of variance (after row centring) in the first two and first four principal components."""
    r = f - f.mean(axis=1, keepdims=True)
    s = np.linalg.svd(r, compute_uv=False) ** 2
    s = s / s.sum()
    return [float(s[:2].sum()), float(s[:4].sum())]
