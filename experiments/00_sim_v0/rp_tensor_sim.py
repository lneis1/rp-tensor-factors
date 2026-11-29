"""
Monte Carlo: does a risk-premium tensor (CP / Kronecker) factor estimator detect
weak, high-Sharpe factors better than PCA, RP-PCA and a variance-only tensor model?

DGP (decile x characteristic grid, p1=10, p2=37):
    X_t = f1_t * a1 b1' + f2_t * a2 b2' + E_t
  factor 1 (strong "market"): a1 = 1, b1 = 1, mean 0.5%, sd 4.5% (monthly)
  factor 2 (weak long-short): a2 = decile slope (-1..1), b2 non-zero on m=5 of 37
          characteristics (random signs), sd sigma2 (varied), Sharpe ratio SR2 fixed
  E_t: iid N(0, sigma_e^2) [baseline] or decile-correlated (robustness)

Estimators (all with K = 2 factors):
  PCA        : top eigvecs of sample covariance of vec(X_t)          (gamma = -1)
  RP-PCA     : top eigvecs of (1/T) X'X + gamma xbar xbar'           (gamma = 10)
  Tensor     : CP / Kronecker loadings u_k = b_k (x) a_k fitted by ISO on covariance
  RP-Tensor  : same ISO, on the RP matrix M_gamma                    (new method)

Metrics:
  detect : correlation of true weak factor f2 with its projection on estimated factor
           space (sqrt of R^2 from regressing f2 on estimated factors), in-sample
  oos_sr : monthly Sharpe ratio, on a fresh test sample, of the tangency portfolio of the
           estimated factors (weights estimated in-sample, loadings fixed)
"""
import numpy as np
import json, sys, time

P1, P2 = 10, 37
N = P1 * P2


def make_loadings(rng, m=5):
    a1 = np.ones(P1); b1 = np.ones(P2)
    a2 = np.linspace(-1, 1, P1)
    b2 = np.zeros(P2)
    idx = rng.choice(P2, m, replace=False)
    b2[idx] = rng.choice([-1.0, 1.0], m)
    # vec convention: vec(X) stacks columns -> index = p + P1*c ; u = kron(b, a)
    U = np.column_stack([np.kron(b1, a1), np.kron(b2, a2)])
    return U


def simulate(rng, U, T, sigma2, SR2=0.25, sigma_e=0.02, noise="iid", L=None):
    mu = np.array([0.005, SR2 * sigma2])
    sd = np.array([0.045, sigma2])
    F = mu + sd * rng.standard_normal((T, 2))
    E = rng.standard_normal((T, N))
    if noise == "corr":
        # decile-correlated idiosyncratic noise: E = Z (I_P2 kron L)'
        E = (E.reshape(T, P2, P1) @ L.T).reshape(T, N)
    X = F @ U.T + sigma_e * E
    return X, F


def rp_matrix(X, gamma):
    T = X.shape[0]
    xbar = X.mean(0)
    if gamma == -1:
        Xc = X - xbar
        return Xc.T @ Xc / T
    return X.T @ X / T + gamma * np.outer(xbar, xbar)


def top_eig(M, K):
    w, V = np.linalg.eigh(M)
    return V[:, ::-1][:, :K]


def contract(M, v, mode):
    """M is N x N on vec(X) with vec index p + P1*c.
    mode=1: return P1 x P1 matrix  sum_{c,d} v_c v_d M[(.,c),(.,d)]
    mode=2: return P2 x P2 matrix  sum_{p,q} v_p v_q M[(p,.),(q,.)]"""
    M4 = M.reshape(P2, P1, P2, P1)  # [c, p, d, q]
    if mode == 1:
        return np.einsum("c,cpdq,d->pq", v, M4, v)
    return np.einsum("p,cpdq,q->cd", v, M4, v)


def rank1(u):
    """best rank-1 Kronecker approx u ~ kron(b, a)."""
    Umat = u.reshape(P2, P1)  # rows c, cols p
    Uu, s, Vt = np.linalg.svd(Umat, full_matrices=False)
    return Vt[0], Uu[:, 0]  # a (P1), b (P2)


def tensor_iso(M, K, iters=30, inits=None):
    """CP-style ISO on a (generalised) second-moment matrix M of vec(X).
    Runs from several initial loading matrices (columns ~ vec loadings) and keeps
    the solution with the largest objective sum_k u_k' M u_k (unit-norm u_k)."""
    if inits is None:
        inits = [top_eig(M, K)]
    best, best_obj = None, -np.inf
    for V0 in inits:
        Uh = _iso_from(M, K, iters, V0)
        Un = Uh / np.linalg.norm(Uh, axis=0)
        obj = np.trace(Un.T @ M @ Un)
        if obj > best_obj:
            best, best_obj = Uh, obj
    return best


def _iso_from(M, K, iters, V0):
    A, B = [], []
    for k in range(K):
        a, b = rank1(V0[:, k]); A.append(a); B.append(b)
    for _ in range(iters):
        for k in range(K):
            others = [np.kron(B[j], A[j]) for j in range(K) if j != k]
            if others:
                O = np.column_stack(others)
                Q = np.eye(N) - O @ np.linalg.pinv(O)
                Mk = Q @ M @ Q
            else:
                Mk = M
            a = top_eig(contract(Mk, B[k], 1), 1)[:, 0]
            b = top_eig(contract(Mk, a, 2), 1)[:, 0]
            A[k], B[k] = a, b
    return np.column_stack([np.kron(B[k], A[k]) for k in range(K)])


def factors_from(X, U):
    return X @ U @ np.linalg.pinv(U.T @ U)


def detect(Fhat, f2):
    Z = np.column_stack([np.ones(len(f2)), Fhat])
    beta, *_ = np.linalg.lstsq(Z, f2, rcond=None)
    r = f2 - Z @ beta
    return np.sqrt(max(0.0, 1 - r.var() / f2.var()))


def tangency_sr(Ftr, Fte):
    mu = Ftr.mean(0); S = np.cov(Ftr.T)
    w = np.linalg.solve(S, mu)
    p = Fte @ w
    return p.mean() / p.std()


def run_once(rng, U, T, sigma2, gamma, noise, L, SR2=0.25, Ttest=600):
    X, F = simulate(rng, U, T, sigma2, SR2=SR2, noise=noise, L=L)
    Xte, Fte_true = simulate(rng, U, Ttest, sigma2, SR2=SR2, noise=noise, L=L)
    out = {}
    Mcov = rp_matrix(X, -1)
    Mrp = rp_matrix(X, gamma)
    Vcov, Vrp = top_eig(Mcov, 2), top_eig(Mrp, 2)
    Ut = tensor_iso(Mcov, 2, inits=[Vcov, Vrp])
    ests = {
        "PCA": Vcov,
        "RP-PCA": Vrp,
        "Tensor": Ut,
        # same two starts plus the variance-only tensor solution (fair: same info)
        "RP-Tensor": tensor_iso(Mrp, 2, inits=[Vcov, Vrp, Ut]),
    }
    for name, Uh in ests.items():
        Ftr = factors_from(X, Uh); Fte = factors_from(Xte, Uh)
        out[name] = (detect(Ftr, F[:, 1]), tangency_sr(Ftr, Fte))
    out["True factors"] = (1.0, tangency_sr(F, Fte_true))
    return out


def experiment(grid_name, grid, fixed, reps, seed):
    rng = np.random.default_rng(seed)
    U = make_loadings(np.random.default_rng(123))
    rho = 0.5
    C = rho ** np.abs(np.subtract.outer(np.arange(P1), np.arange(P1)))
    L = np.linalg.cholesky(C)
    res = {}
    for g in grid:
        kw = dict(fixed); kw[grid_name] = g
        acc = {}
        for r in range(reps):
            o = run_once(rng, U, kw["T"], kw["sigma2"], kw["gamma"], kw["noise"], L, SR2=kw["SR2"])
            for k, v in o.items():
                acc.setdefault(k, []).append(v)
        res[str(g)] = {k: {"detect_mean": float(np.mean([x[0] for x in v])),
                           "detect_se": float(np.std([x[0] for x in v]) / np.sqrt(reps)),
                           "sr_mean": float(np.mean([x[1] for x in v])),
                           "sr_se": float(np.std([x[1] for x in v]) / np.sqrt(reps))}
                       for k, v in acc.items()}
        print(grid_name, g, {k: round(v["detect_mean"], 3) for k, v in res[str(g)].items()},
              flush=True)
    return res


if __name__ == "__main__":
    which = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    base = dict(T=600, sigma2=0.003, gamma=10, noise="iid", SR2=0.5)
    SRs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    t0 = time.time()
    if which == "SR":
        res = experiment("SR2", SRs, base, reps, 1)
    elif which == "SR_corr":
        b = dict(base); b["noise"] = "corr"
        res = experiment("SR2", SRs, b, reps, 2)
    elif which == "SR_g50":
        b = dict(base); b["gamma"] = 50
        res = experiment("SR2", SRs, b, reps, 5)
    elif which == "gamma":
        res = experiment("gamma", [-1, 0, 2, 5, 10, 20, 50, 100], base, reps, 3)
    elif which == "T":
        res = experiment("T", [120, 240, 480, 960, 1500], base, reps, 4)
    elif which == "sigma":
        res = experiment("sigma2", [0.002, 0.004, 0.006, 0.008, 0.010, 0.015], base, reps, 6)
    json.dump(res, open(f"res_{which}.json", "w"), indent=1)
    print("done", which, round(time.time() - t0, 1), "s")
