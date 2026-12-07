"""Unit tests for the contour fits (phy3 env): python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feature_contour import (contour_lines, ellipse, fit_box, mahalanobis,  # noqa: E402
                             robust_1d, robust_2d)


def _blob(n, rng, center=(0, 0), cov=((4, 1.5), (1.5, 1))):
    return rng.multivariate_normal(center, cov, n)


def test_robust_1d_ignores_outliers():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(5, 2, 5000), rng.normal(60, 1, 500)]   # 9% far outliers
    med, s = robust_1d(x)
    assert abs(med - 5) < .3 and abs(s - 2) < .25


def test_robust_2d_recovers_cov_with_outliers():
    rng = np.random.default_rng(1)
    X = np.r_[_blob(5000, rng), rng.uniform(-40, 40, (500, 2))]
    c, S = robust_2d(X)
    assert np.allclose(c, 0, atol=.15)
    assert np.allclose(S, [[4, 1.5], [1.5, 1]], atol=.4)


def test_ellipse_is_on_the_contour():
    c, S = np.array([1., -2.]), np.array([[4., 1.5], [1.5, 1.]])
    pts = ellipse(c, S, 2.5)
    assert np.allclose(mahalanobis(pts, c, S), 2.5)


def test_ellipse_coverage_matches_chi2():
    rng = np.random.default_rng(2)
    X = _blob(20000, rng)
    f = fit_box(X[:, 0], X[:, 1], np.zeros(len(X), int), 1, "ellipse", False)
    # 2D Gaussian: P(d > k) = exp(-k^2 / 2).
    for k in (1, 2, 3):
        assert abs((f.d > k).mean() - np.exp(-k ** 2 / 2)) < .01


def test_band_is_per_epoch():
    """Two epochs, different noise: each gets its own band, and a spike that is fine in
    the noisy epoch is an outlier in the quiet one."""
    rng = np.random.default_rng(3)
    n = 4000
    t = np.r_[rng.uniform(0, 100, n), rng.uniform(100, 200, n)]
    y = np.r_[rng.normal(0, 1, n), rng.normal(10, 5, n)]
    ep = (t >= 100).astype(int)
    f = fit_box(t, y, ep, 2, "band_y", False)
    assert [p.epoch for p in f.parts] == [0, 1]
    (m0, s0), (m1, s1) = f.parts[0].params, f.parts[1].params
    assert abs(m0) < .1 and abs(s0 - 1) < .1 and abs(m1 - 10) < .4 and abs(s1 - 5) < .3
    assert abs((f.d > 3).mean() - .0027) < .002
    lines = contour_lines(f, 3, [(0, 100), (100, 200)])
    assert len(lines) == 4 and lines[0][0][0, 0] == 0 and lines[2][0][0, 0] == 100


def test_small_epoch_falls_back_to_pooled():
    rng = np.random.default_rng(4)
    t = np.r_[rng.uniform(0, 100, 3000), rng.uniform(100, 200, 5)]
    y = rng.normal(0, 1, len(t))
    ep = (t >= 100).astype(int)
    f = fit_box(t, y, ep, 2, "band_y", False)
    assert [p.epoch for p in f.parts] == [0, None]
    assert not np.isnan(f.d).any()


def test_band_x_when_time_is_on_y():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, 3000)
    t = rng.uniform(0, 10, 3000)
    f = fit_box(x, t, np.zeros(3000, int), 1, "band_x", False)
    (poly, _), _ = contour_lines(f, 2, [(0, 10)])[:2]
    assert np.allclose(poly[:, 1], [0, 10])          # the line runs along time (y)
