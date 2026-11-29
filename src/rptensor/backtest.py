"""Rolling out-of-sample protocol and block bootstrap (identical for every method).

For each month t >= window, using months [t - window, t) only:
  1. estimate loadings U;
  2. in-window factors F = X U (U'U)^-1 and tangency weights w = Sigma_F^-1 mu_F;
Then, for month t:
  3. factors f_t = x_t U (U'U)^-1 and portfolio return w' f_t;
  4. pricing error e_t = x_t - U f_t (cross-sectional residual).
The OOS alpha of each asset is the time average of e_t. The portfolio return does
not depend on how the loadings are rotated or sign-flipped. Weights are not rescaled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .estimators import factors


def rolling_oos(
    Xv: np.ndarray,
    estimator: Callable[[np.ndarray, int], np.ndarray],
    Ks: Sequence[int],
    window: int = 240,
) -> dict:
    """Run the rolling protocol.

    `estimator(X_window, Kmax)` must return loadings whose first K columns are the
    K-factor solution (true for PCA / RP-PCA; NOT for the CP tensor estimators,
    which need one call per K, i.e. Ks of length 1).

    Returns {K: {"port": (n_oos,), "resid": (n_oos, N)}}.
    """
    T, N = Xv.shape
    n = T - window
    out = {K: {"port": np.empty(n), "resid": np.empty((n, N))} for K in Ks}
    for i in range(n):
        train, x = Xv[i : i + window], Xv[i + window : i + window + 1]
        U_all = estimator(train, max(Ks))
        for K in Ks:
            U = U_all[:, :K]
            F = factors(train, U)
            w = np.linalg.solve(np.atleast_2d(np.cov(F.T)), F.mean(0))
            f = factors(x, U)
            out[K]["port"][i] = (f @ w)[0]
            out[K]["resid"][i] = (x - f @ U.T)[0]
    return out


def oos_metrics(port: np.ndarray, resid: np.ndarray, X_oos: np.ndarray) -> dict:
    """Monthly Sharpe ratio, RMS alpha and cross-sectional R^2 over the OOS months.

    R^2_xs = 1 - sum alpha^2 / sum (xbar - mean(xbar))^2, as in `metrics.pricing`.
    """
    alpha, xbar = resid.mean(0), X_oos.mean(0)
    return {
        "sr": float(port.mean() / port.std()),
        "rms_alpha": float(np.sqrt(np.mean(alpha**2))),
        "r2_xs": float(1 - np.sum(alpha**2) / np.sum((xbar - xbar.mean()) ** 2)),
    }


def block_bootstrap_indices(n: int, B: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """(B, n) indices for the circular block bootstrap."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(B, n_blocks))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(B, -1)[:, :n]


def bootstrap_metrics(
    port: np.ndarray, resid: np.ndarray, X_oos: np.ndarray, idx: np.ndarray
) -> dict:
    """Bootstrap draws of `oos_metrics` over OOS months, as arrays of length B.

    Loadings and weights are held fixed, so estimation uncertainty is only reflected
    through the realised OOS path. Reuse `idx` across methods for paired differences.
    """
    n = idx.shape[1]
    counts = np.stack([np.bincount(row, minlength=n) for row in idx]) / n  # (B, n)
    alpha, xbar = counts @ resid, counts @ X_oos
    mean, second = counts @ port, counts @ port**2
    centred = xbar - xbar.mean(1, keepdims=True)
    return {
        "sr": mean / np.sqrt(second - mean**2),
        "rms_alpha": np.sqrt(np.mean(alpha**2, axis=1)),
        "r2_xs": 1 - np.sum(alpha**2, axis=1) / np.sum(centred**2, axis=1),
    }
