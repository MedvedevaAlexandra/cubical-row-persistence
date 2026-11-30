"""Properties of DC and DR that follow from their definitions."""
import numpy as np
import pytest

from dcdr import dc_diagram, dr_diagrams, dr_diagrams_from_correlation, pd_stats
from dcdr.fields import grf


def same(a, b, tol=1e-9):
    a = np.array(sorted(map(tuple, np.round(a, 12))))
    b = np.array(sorted(map(tuple, np.round(b, 12))))
    return a.shape == b.shape and (a.size == 0 or np.abs(a - b).max() <= tol)


@pytest.fixture(scope="module")
def field():
    return grf(64, 2.0, seed=7)


@pytest.fixture(scope="module")
def striped():
    """Strong structure along rows: random walk in every row."""
    return np.cumsum(np.random.default_rng(0).standard_normal((64, 64)), axis=1)


def test_dc_lower_cells_take_the_minimum():
    # two diagonal pixels with value 0 share a vertex; T-construction joins them at level 0
    img = np.array([[0.0, 1.0], [1.0, 0.0]])
    h0 = dc_diagram(img, dim=0, normalise=False)
    assert len(h0) == 0  # only the essential class, which is infinite and dropped


@pytest.mark.parametrize("t", [np.transpose, np.fliplr, np.flipud,
                               lambda x: np.rot90(x, 1), lambda x: np.rot90(x, 2)])
def test_dc_invariant_under_grid_symmetries(field, t):
    assert same(dc_diagram(field), dc_diagram(t(field)))


def test_dc_monotone_recalibration_maps_bars(field):
    d1 = dc_diagram(field, normalise=False)
    d2 = dc_diagram(field ** 3, normalise=False)
    assert same(d1 ** 3, d2, tol=1e-8)
    assert pd_stats(d1)["count"] == pd_stats(d2)["count"]


def test_dc_changes_under_row_permutation(field):
    p = np.random.default_rng(1).permutation(field.shape[0])
    assert not same(dc_diagram(field), dc_diagram(field[p]))


def test_dr_invariances(striped):
    rng = np.random.default_rng(2)
    base = dr_diagrams(striped)[1]
    p, q = rng.permutation(64), rng.permutation(64)
    a = rng.uniform(0.2, 5, (64, 1))
    b = rng.normal(0, 10, (64, 1))
    assert same(base, dr_diagrams(striped[p])[1])                 # row permutation
    assert same(base, dr_diagrams(striped[:, q])[1])              # common column permutation
    assert same(base, dr_diagrams(a * striped + b)[1], tol=1e-7)  # row-wise affine, a > 0


def test_dr_changes_under_transposition(striped):
    assert not same(dr_diagrams(striped)[1], dr_diagrams(striped.T)[1])


def test_dr_rescaling_keeps_count_and_entropy(field):
    s0 = pd_stats(dr_diagrams(field)[1])
    s1 = pd_stats(dr_diagrams(field, rescale=True)[1])
    assert s0["count"] == s1["count"]
    assert s0["entropy"] == pytest.approx(s1["entropy"], abs=1e-6)


@pytest.mark.parametrize("sigma_x", [0.5, 1.0, 2.0, 4.0])
def test_no_h1_when_row_correlation_decreases_with_distance(sigma_x):
    lag = np.subtract.outer(np.arange(128), np.arange(128))
    exact = np.exp(-lag ** 2 / (4 * sigma_x ** 2))
    assert len(dr_diagrams_from_correlation(exact)[1]) == 0


def test_one_h1_class_for_a_circle_of_profiles():
    lag = np.subtract.outer(np.arange(128), np.arange(128))
    exact = np.cos(2 * np.pi * lag / 16) / 2
    np.fill_diagonal(exact, 1)
    assert len(dr_diagrams_from_correlation(exact)[1]) == 1
