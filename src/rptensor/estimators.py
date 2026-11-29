"""Factor estimators for matrix-valued (p1 x p2) panels of portfolio returns.

Data convention
---------------
X has shape (T, p1, p2): T months, p1 portfolios along mode 1 (e.g. deciles),
p2 along mode 2 (e.g. characteristics). Internally we use vec(X_t) with
column-major stacking, vec index = i + p1 * j, so a Kronecker (CP) loading is
u = kron(b, a) with a in R^{p1}, b in R^{p2}.

All estimators return a loading matrix U of shape (p1*p2, K); factors are
obtained by cross-sectional regression, F = X_vec U (U'U)^{-1}  (see `factors`).

Risk-premium (RP) weighting, Lettau & Pelger (2020)
---------------------------------------------------
M_gamma = (1/T) sum_t x_t x_t' + gamma * xbar xbar'
gamma = -1 gives the sample covariance (plain PCA), gamma = 0 the second moment.
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def vec(X: np.ndarray) -> np.ndarray:
    """(T, p1, p2) -> (T, p1*p2) with column-major vec (index i + p1*j)."""
    T, p1, p2 = X.shape
    return X.transpose(0, 2, 1).reshape(T, p1 * p2)


def unvec(Xv: np.ndarray, p1: int, p2: int) -> np.ndarray:
    """Inverse of `vec`."""
    return Xv.reshape(-1, p2, p1).transpose(0, 2, 1)


def rp_matrix(Xv: np.ndarray, gamma: float) -> np.ndarray:
    """Risk-premium second-moment matrix of a (T, N) panel."""
    T = Xv.shape[0]
    xbar = Xv.mean(0)
    if gamma == -1:
        Xc = Xv - xbar
        return Xc.T @ Xc / T
    return Xv.T @ Xv / T + gamma * np.outer(xbar, xbar)


def top_eig(M: np.ndarray, K: int) -> np.ndarray:
    """Top-K eigenvectors (columns) of a symmetric matrix."""
    _, V = np.linalg.eigh(M)
    return V[:, ::-1][:, :K]


def factors(Xv: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Cross-sectional OLS factors F_t = (U'U)^{-1} U' x_t, shape (T, K)."""
    return Xv @ U @ np.linalg.pinv(U.T @ U)


# ----------------------------------------------------------------------------
# vector estimators
# ----------------------------------------------------------------------------
def pca(Xv: np.ndarray, K: int) -> np.ndarray:
    return top_eig(rp_matrix(Xv, -1), K)


def rp_pca(Xv: np.ndarray, K: int, gamma: float = 10.0) -> np.ndarray:
    return top_eig(rp_matrix(Xv, gamma), K)


def rp_pca_svd(Xv: np.ndarray, K: int, gamma: float = 10.0) -> np.ndarray:
    """Same subspaces as `rp_pca`, via a thin SVD (much faster when N > T).

    M_gamma = Z'Z with Z = (I + (sqrt(1 + gamma) - 1) 11'/T) X / sqrt(T), for gamma >= -1.
    """
    if gamma < -1:
        raise ValueError("gamma must be >= -1")
    T = len(Xv)
    Z = Xv + (np.sqrt(1 + gamma) - 1) * Xv.mean(0)
    _, _, Vt = np.linalg.svd(Z / np.sqrt(T), full_matrices=False)
    return Vt[:K].T


# ----------------------------------------------------------------------------
# CP / Kronecker estimator with RP weighting (ISO-type alternating updates)
# ----------------------------------------------------------------------------
def _contract(M: np.ndarray, v: np.ndarray, mode: int, p1: int, p2: int) -> np.ndarray:
    """Contract the (p1p2 x p1p2) matrix M with v on the *other* mode.

    mode=1: returns p1 x p1 matrix  sum_{j,l} v_j v_l M[(.,j),(.,l)]   (v in R^{p2})
    mode=2: returns p2 x p2 matrix  sum_{i,k} v_i v_k M[(i,.),(k,.)]   (v in R^{p1})
    """
    M4 = M.reshape(p2, p1, p2, p1)  # [j, i, l, k]
    if mode == 1:
        return np.einsum("j,jilk,l->ik", v, M4, v)
    return np.einsum("i,jilk,k->jl", v, M4, v)


def _rank1(u: np.ndarray, p1: int, p2: int) -> tuple[np.ndarray, np.ndarray]:
    """Best rank-one Kronecker approximation u ~ kron(b, a)."""
    Uu, _, Vt = np.linalg.svd(u.reshape(p2, p1), full_matrices=False)
    return Vt[0], Uu[:, 0]


def _iso_from(M, K, p1, p2, iters, V0):
    A, B = [], []
    for k in range(K):
        a, b = _rank1(V0[:, k], p1, p2)
        A.append(a)
        B.append(b)
    N = p1 * p2
    for _ in range(iters):
        for k in range(K):
            others = [np.kron(B[j], A[j]) for j in range(K) if j != k]
            if others:
                O = np.column_stack(others)
                Q = np.eye(N) - O @ np.linalg.pinv(O)
                Mk = Q @ M @ Q
            else:
                Mk = M
            A[k] = top_eig(_contract(Mk, B[k], 1, p1, p2), 1)[:, 0]
            B[k] = top_eig(_contract(Mk, A[k], 2, p1, p2), 1)[:, 0]
    return np.column_stack([np.kron(B[k], A[k]) for k in range(K)])


def cp_iso(M: np.ndarray, K: int, p1: int, p2: int, iters: int = 30,
           inits: list[np.ndarray] | None = None) -> np.ndarray:
    """CP-structured loadings u_k = b_k (x) a_k maximising sum_k u_k' M u_k.

    Runs ISO-type alternating updates from each initial loading matrix in
    `inits` (columns ~ vec loadings) and keeps the best objective.
    """
    if inits is None:
        inits = [top_eig(M, K)]
    best, best_obj = None, -np.inf
    for V0 in inits:
        U = _iso_from(M, K, p1, p2, iters, V0)
        Un = U / np.linalg.norm(U, axis=0)
        obj = np.trace(Un.T @ M @ Un)
        if obj > best_obj:
            best, best_obj = U, obj
    return best


def tensor_pca(X: np.ndarray, K: int, **kw) -> np.ndarray:
    """Variance-only CP tensor factor loadings (gamma = -1)."""
    _, p1, p2 = X.shape
    Xv = vec(X)
    M = rp_matrix(Xv, -1)
    return cp_iso(M, K, p1, p2, inits=[top_eig(M, K)], **kw)


def rp_tensor(X: np.ndarray, K: int, gamma: float = 10.0, **kw) -> np.ndarray:
    """Risk-premium CP tensor factor loadings (the proposed estimator).

    Starts from PCA, RP-PCA and variance-only tensor solutions so that it is
    never initialised in a worse place than the baselines.
    """
    _, p1, p2 = X.shape
    Xv = vec(X)
    Mc, Mr = rp_matrix(Xv, -1), rp_matrix(Xv, gamma)
    Vc, Vr = top_eig(Mc, K), top_eig(Mr, K)
    Ut = cp_iso(Mc, K, p1, p2, inits=[Vc, Vr])
    return cp_iso(Mr, K, p1, p2, inits=[Vc, Vr, Ut], **kw)


# ----------------------------------------------------------------------------
# separable noise whitening (mode-1), experimental
# ----------------------------------------------------------------------------
def _msqrt(S: np.ndarray, power: float) -> np.ndarray:
    w, V = np.linalg.eigh(S)
    return (V * w ** power) @ V.T


def mode1_noise_cov(X: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Mode-1 residual covariance after removing the factors spanned by U.
    Normalised to trace p1."""
    T, p1, p2 = X.shape
    Xv = vec(X)
    R = unvec(Xv - factors(Xv, U) @ U.T, p1, p2)  # (T, p1, p2)
    C = np.einsum("tij,tkj->ik", R, R) / (T * p2)
    return C * p1 / np.trace(C)


def whitened_rp_tensor(X: np.ndarray, K: int, gamma: float = 10.0, **kw):
    """Two-step feasible GLS: estimate mode-1 noise covariance from a
    variance-only tensor fit, whiten mode 1, then run rp_tensor.

    Returns (U_whitened, W) where W = C^{-1/2}; factors must be computed on the
    whitened panel X_w[t] = W @ X[t].
    """
    Ut = tensor_pca(X, K)
    C = mode1_noise_cov(X, Ut)
    W = _msqrt(C, -0.5)
    Xw = np.einsum("ik,tkj->tij", W, X)
    return rp_tensor(Xw, K, gamma, **kw), W
