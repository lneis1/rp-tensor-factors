import numpy as np
import pytest

from rptensor import DGP, detect, factors, rp_matrix, rp_tensor, tensor_pca, unvec, vec
from rptensor.estimators import _rank1


def test_vec_convention_matches_kron():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(4), rng.standard_normal(6)
    X = np.outer(a, b)[None]
    assert np.allclose(vec(X)[0], np.kron(b, a))
    assert np.allclose(unvec(vec(X), 4, 6), X)
    a_hat, b_hat = _rank1(np.kron(b, a), 4, 6)
    assert np.allclose(np.abs(np.kron(b_hat, a_hat) @ np.kron(b, a)),
                       np.linalg.norm(a) * np.linalg.norm(b))


def test_gamma_minus_one_is_covariance():
    X = np.random.default_rng(1).standard_normal((200, 12))
    assert np.allclose(rp_matrix(X, -1), np.cov(X.T, bias=True))


@pytest.mark.parametrize("gamma", [0.0, 5.0, 20.0])
def test_rp_objective_identity(gamma):
    """TS error + gamma * pricing error = const - tr(U' M_gamma U) for orthonormal U."""
    rng = np.random.default_rng(2)
    T, N, K = 300, 15, 3
    X = rng.standard_normal((T, N)) + 0.3
    xbar = X.mean(0)
    M = rp_matrix(X, gamma)
    const = (X ** 2).sum() / T + gamma * xbar @ xbar
    for _ in range(5):
        U, _ = np.linalg.qr(rng.standard_normal((N, K)))
        P = U @ U.T
        loss = ((X - X @ P) ** 2).sum() / T + gamma * ((xbar - P @ xbar) ** 2).sum()
        assert np.isclose(loss, const - np.trace(U.T @ M @ U))


def test_rp_tensor_recovers_strong_cp_factors():
    dgp = DGP(sigma2=0.03, SR2=0.3, sigma_e=0.002)
    X, F = dgp.sample(400, np.random.default_rng(3))
    for est in (tensor_pca(X, 2), rp_tensor(X, 2)):
        Fh = factors(vec(X), est)
        assert detect(Fh, F[:, 0]) > 0.99
        assert detect(Fh, F[:, 1]) > 0.99


def test_kronecker_spike_smaller_than_vectorised():
    """Prop. 1 (numerical): max over Kronecker directions of (u' e)^2 is ~
    (sqrt p1 + sqrt p2)^2 / (p1 p2) times the unconstrained maximum."""
    rng = np.random.default_rng(4)
    p1, p2 = 10, 37
    ratios = []
    for _ in range(300):
        E = rng.standard_normal((p1, p2))
        ratios.append((E ** 2).sum() / np.linalg.svd(E, compute_uv=False)[0] ** 2)
    theory = p1 * p2 / (np.sqrt(p1) + np.sqrt(p2)) ** 2
    assert theory < np.mean(ratios) < 1.4 * theory
