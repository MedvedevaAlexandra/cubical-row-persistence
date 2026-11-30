"""The two constructions compared in this project.

DC: cubical sublevel-set filtration of an image f on the pixel grid. Pixels are the
top-dimensional cells and carry the values of f; a lower-dimensional cell gets the
minimum value of the pixels that contain it (T-construction, as in
``gudhi.CubicalComplex(top_dimensional_cells=...)``).

DR: Vietoris-Rips filtration on the rows of the image. Each row is centred and
normalised to a unit vector z_i, and the distance between rows i and j is the chord
||z_i - z_j|| = sqrt(2 - 2 rho_ij), where rho_ij is the Pearson correlation of the rows.
"""
from __future__ import annotations

import gudhi
import numpy as np
from ripser import ripser
from scipy.spatial.distance import cdist

_EPS = 1e-12


def _finite(dgm: np.ndarray) -> np.ndarray:
    dgm = np.asarray(dgm, dtype=float).reshape(-1, 2)
    return dgm[np.isfinite(dgm[:, 1])]


def dc_diagram(f: np.ndarray, dim: int = 1, normalise: bool = True) -> np.ndarray:
    """Finite bars of the cubical sublevel-set filtration of a 2D or 3D array.

    With ``normalise=True`` the values are first mapped affinely to [0, 1]; this
    rescales the diagram but does not change its combinatorics.
    """
    f = np.asarray(f, dtype=float)
    if normalise:
        f = (f - f.min()) / (f.max() - f.min() + _EPS)
    cc = gudhi.CubicalComplex(dimensions=list(f.shape), top_dimensional_cells=f.flatten())
    cc.compute_persistence()
    return _finite(cc.persistence_intervals_in_dimension(dim))


def normalised_rows(f: np.ndarray) -> np.ndarray:
    """Rows of f, each centred and scaled to unit Euclidean norm."""
    z = np.asarray(f, dtype=float)
    z = z - z.mean(axis=1, keepdims=True)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + _EPS)


def dr_diagrams(f: np.ndarray, maxdim: int = 1, rescale: bool = False) -> list[np.ndarray]:
    """Finite bars in dimensions 0..maxdim of the Rips filtration on the rows of f.

    ``rescale=True`` divides all distances by the largest one. This only rescales the
    diagram (bar counts and persistence entropy are unchanged); it is kept because
    some experiments were originally run with it.
    """
    z = normalised_rows(f)
    d = cdist(z, z)
    if rescale:
        d = d / (d.max() + _EPS)
    return [_finite(x) for x in ripser(d, distance_matrix=True, maxdim=maxdim)["dgms"]]


def dr_diagrams_from_correlation(c: np.ndarray, maxdim: int = 1) -> list[np.ndarray]:
    """DR computed from a given row-correlation matrix (e.g. the exact one)."""
    c = np.clip(np.asarray(c, dtype=float), -1, 1)
    d = np.sqrt(np.maximum(2 - 2 * c, 0))
    np.fill_diagonal(d, 0)
    return [_finite(x) for x in ripser(d, distance_matrix=True, maxdim=maxdim)["dgms"]]
