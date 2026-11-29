"""Diagnostics for the Phase 1 gate: mode-1 noise structure and rank of the mean."""

from __future__ import annotations

import numpy as np

from .backtest import block_bootstrap_indices
from .estimators import factors, unvec


def residual_tensor(Xv: np.ndarray, U: np.ndarray, p1: int, p2: int) -> np.ndarray:
    """E_t = X_t minus its projection on the loadings, shape (T, p1, p2). No intercept."""
    return unvec(Xv - factors(Xv, U) @ U.T, p1, p2)


def monthly_mode1_cov(E: np.ndarray) -> np.ndarray:
    """S_t = E_t E_t' / C, shape (T, p1, p1). C-hat = S_t.mean(0) (uncentred)."""
    return np.einsum("tij,tkj->tik", E, E) / E.shape[2]


def to_corr(S: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


def eig_ratio(S: np.ndarray) -> float:
    """lambda_max / mean eigenvalue (1 for a multiple of the identity)."""
    return float(np.linalg.eigvalsh(S)[-1] / (np.trace(S) / len(S)))


def corr_by_lag(R: np.ndarray) -> np.ndarray:
    """Average correlation between deciles h apart, h = 1..p1-1."""
    return np.array([np.diag(R, h).mean() for h in range(1, len(R))])


def residual_cov_summary(E: np.ndarray, B: int, block: int, rng: np.random.Generator) -> dict:
    """C-hat, its correlation matrix and eigenvalue ratios, with block-bootstrap s.e.

    The bootstrap resamples months and holds the fitted loadings fixed.
    """
    S = monthly_mode1_cov(E)

    def stats(C):
        R = to_corr(C)
        return {
            "corr": R,
            "corr_by_lag": corr_by_lag(R),
            "eig_corr": np.linalg.eigvalsh(R)[::-1],
            "eig_ratio_cov": eig_ratio(C),
            "eig_ratio_corr": eig_ratio(R),
        }

    C = S.mean(0)
    point = stats(C)
    draws = [stats(S[i].mean(0)) for i in block_bootstrap_indices(len(S), B, block, rng)]
    se = {k: np.std([d[k] for d in draws], axis=0, ddof=1) for k in point}
    return {"cov": C, **point, "se": se}


def decile_demean(M: np.ndarray) -> np.ndarray:
    """Remove each characteristic's average over deciles from a (..., p1, p2) array."""
    return M - M.mean(axis=-2, keepdims=True)


def mean_matrix_spectrum(
    X: np.ndarray,
    B: int,
    block: int,
    rng: np.random.Generator,
    demean_deciles: bool = False,
) -> dict:
    """Singular values of the p1 x p2 sample-mean matrix against sampling noise.

    Noise draws are (block-bootstrap mean matrix) - (sample mean matrix). `noise_sv1_q95`
    is the 95th percentile of their LARGEST singular value, so using it as the bar for
    the 2nd, 3rd, ... singular values is conservative. `signal_energy_share` is
    1 - E||noise||_F^2 / ||M||_F^2: the part of the squared norm not explained by noise.
    """
    if demean_deciles:
        X = decile_demean(X)
    M = X.mean(0)
    idx = block_bootstrap_indices(len(X), B, block, rng)
    noise = np.stack([X[i].mean(0) - M for i in idx])
    Uleft, sv, _ = np.linalg.svd(M, full_matrices=False)
    noise_sv = np.linalg.svd(noise, compute_uv=False)
    q95 = float(np.quantile(noise_sv[:, 0], 0.95))
    energy = float(np.sum(M**2))
    return {
        "sv": sv,
        "cum_share": np.cumsum(sv**2) / energy,
        # first two decile-mode singular vectors; sign set so the top decile is positive
        "left_vectors": (Uleft[:, :2] * np.sign(Uleft[-1, :2])).T,
        "noise_sv_mean": noise_sv.mean(0),
        "noise_sv_q95": np.quantile(noise_sv, 0.95, axis=0),
        "noise_sv1_q95": q95,
        "n_above_noise": int(np.sum(sv > q95)),
        "signal_energy_share": float(1 - np.mean(np.sum(noise**2, axis=(1, 2))) / energy),
    }
