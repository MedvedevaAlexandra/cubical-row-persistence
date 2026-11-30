"""Scalar summaries of a persistence diagram."""
from __future__ import annotations

import numpy as np


def pd_stats(dgm: np.ndarray) -> dict:
    """Number of bars, persistence entropy, longest bar and total persistence.

    Bars of length <= 1e-10 are ignored. Entropy: -sum p_i log p_i with
    p_i = l_i / sum_j l_j.
    """
    pers = (dgm[:, 1] - dgm[:, 0]) if len(dgm) > 0 else np.array([])
    pers = pers[pers > 1e-10]
    if len(pers) == 0:
        return dict(count=0, entropy=0.0, max_pers=0.0, total=0.0)
    total = pers.sum()
    p = pers / total
    return dict(count=int(len(pers)), entropy=float(-np.sum(p * np.log(p + 1e-12))),
                max_pers=float(pers.max()), total=float(total))


def top_bars(dgm: np.ndarray, k: int) -> list[float]:
    """Lengths of the k longest finite bars, padded with zeros."""
    if len(dgm) == 0:
        return [0.0] * k
    p = np.sort((dgm[:, 1] - dgm[:, 0])[np.isfinite(dgm[:, 1])])[::-1]
    return list(p[:k]) + [0.0] * max(0, k - len(p))
