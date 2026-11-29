"""Rolling protocol and diagnostics (no network)."""

import numpy as np
import pytest

from rptensor import factors, rp_pca, rp_pca_svd, unvec, vec
from rptensor.backtest import (
    block_bootstrap_indices,
    bootstrap_metrics,
    oos_metrics,
    rolling_oos,
)
from rptensor.diagnostics import (
    mean_matrix_spectrum,
    monthly_mode1_cov,
    residual_cov_summary,
    residual_tensor,
)


@pytest.mark.parametrize("gamma", [-1.0, 0.0, 10.0, 20.0])
@pytest.mark.parametrize("shape", [(60, 100), (200, 20)])
def test_svd_route_matches_eig_route(gamma, shape):
    X = np.random.default_rng(0).standard_normal(shape) + 0.2
    U, V = rp_pca(X, 4, gamma), rp_pca_svd(X, 4, gamma)
    np.testing.assert_allclose(U @ U.T, V @ V.T, atol=1e-8)


def test_rolling_oos_matches_direct_computation_and_has_no_lookahead():
    X = np.random.default_rng(1).standard_normal((80, 12)) * 0.05 + 0.01
    est = lambda Z, K: rp_pca_svd(Z, K, 10)
    out = rolling_oos(X, est, [1, 3], window=60)

    t, K = 65, 3
    U = rp_pca(X[t - 60 : t], K, 10)
    F = factors(X[t - 60 : t], U)
    w = np.linalg.solve(np.cov(F.T), F.mean(0))
    f = factors(X[t : t + 1], U)[0]
    assert np.isclose(out[K]["port"][t - 60], f @ w)
    np.testing.assert_allclose(out[K]["resid"][t - 60], X[t] - U @ f, atol=1e-12)

    changed = X.copy()
    changed[70:] += 1.0
    out2 = rolling_oos(changed, est, [1, 3], window=60)
    np.testing.assert_allclose(out2[K]["port"][:10], out[K]["port"][:10])
    np.testing.assert_allclose(out2[K]["resid"][:10], out[K]["resid"][:10])


def test_bootstrap_draws_match_direct_metrics():
    rng = np.random.default_rng(2)
    port, resid, X = rng.normal(size=50), rng.normal(size=(50, 8)), rng.normal(size=(50, 8))
    idx = block_bootstrap_indices(50, 5, 12, rng)
    assert idx.shape == (5, 50) and idx.min() >= 0 and idx.max() < 50
    assert np.all((np.diff(idx[:, :12], axis=1) % 50) == 1)  # contiguous (circular) block
    draws = bootstrap_metrics(port, resid, X, idx)
    direct = oos_metrics(port[idx[3]], resid[idx[3]], X[idx[3]])
    for key, value in direct.items():
        assert np.isclose(draws[key][3], value)


def test_mode1_residual_cov_matches_loop():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((40, 4, 6))
    U = np.linalg.qr(rng.standard_normal((24, 2)))[0]
    E = residual_tensor(vec(X), U, 4, 6)
    np.testing.assert_allclose(vec(E) @ U, 0, atol=1e-12)
    np.testing.assert_allclose(unvec(vec(X) - vec(X) @ U @ U.T, 4, 6), E)
    C = sum(Et @ Et.T for Et in E) / (40 * 6)
    np.testing.assert_allclose(monthly_mode1_cov(E).mean(0), C)
    out = residual_cov_summary(E, B=20, block=5, rng=rng)
    np.testing.assert_allclose(out["cov"], C)
    np.testing.assert_allclose(np.diag(out["corr"]), 1)


def test_mean_spectrum_finds_planted_rank():
    rng = np.random.default_rng(4)
    a, b = np.linalg.qr(rng.standard_normal((10, 2)))[0], rng.standard_normal((30, 2))
    X = a @ b.T * 0.05 + rng.standard_normal((500, 10, 30)) * 0.02
    out = mean_matrix_spectrum(X, B=200, block=6, rng=rng)
    assert out["n_above_noise"] == 2
    assert out["signal_energy_share"] > 0.9
