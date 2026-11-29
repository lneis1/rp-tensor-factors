import numpy as np, sys
exec(open('rp_tensor_sim.py').read().split('if __name__')[0])
U = make_loadings(np.random.default_rng(123))
C = 0.5 ** np.abs(np.subtract.outer(np.arange(P1), np.arange(P1))); L = np.linalg.cholesky(C)

def msqrt(S, p):
    w, V = np.linalg.eigh(S); return (V * w**p) @ V.T

def whitened_rp_tensor(X, gamma):
    # step 1: variance-only tensor fit -> residuals -> separable decile-mode noise cov
    Mcov = rp_matrix(X, -1); V = top_eig(Mcov, 2)
    Ut = tensor_iso(Mcov, 2, inits=[V])
    R = X - factors_from(X, Ut) @ Ut.T
    R3 = R.reshape(len(X), P2, P1)
    Ch = np.einsum('tcp,tcq->pq', R3, R3) / (len(X) * P2); Ch *= P1 / np.trace(Ch)
    W = msqrt(Ch, -0.5)
    Xw = (X.reshape(len(X), P2, P1) @ W.T).reshape(len(X), N)    # whiten decile mode
    Mw, Mwc = rp_matrix(Xw, gamma), rp_matrix(Xw, -1)
    Uw = tensor_iso(Mw, 2, inits=[top_eig(Mwc, 2), top_eig(Mw, 2)])
    return factors_from(Xw, Uw)

rng = np.random.default_rng(11)
for SR in [0.0, 0.5, 0.7]:
    acc = {}
    for r in range(12):
        X, F = simulate(rng, U, 600, 0.003, SR2=SR, noise="corr", L=L)
        Mcov, Mrp = rp_matrix(X, -1), rp_matrix(X, 10)
        Vc, Vr = top_eig(Mcov, 2), top_eig(Mrp, 2)
        est = {"RP-PCA": factors_from(X, Vr),
               "RP-Tensor": factors_from(X, tensor_iso(Mrp, 2, inits=[Vc, Vr])),
               "Whitened RP-Tensor": whitened_rp_tensor(X, 10)}
        for k, Fh in est.items(): acc.setdefault(k, []).append(detect(Fh, F[:, 1]))
    print("SR", SR, {k: (round(np.mean(v), 3), round(2*np.std(v)/np.sqrt(len(v)), 3)) for k, v in acc.items()}, flush=True)
