"""Phase 1: problem detection on real data. Writes results.json (see README.md).

Run from this folder, after `python -m rptensor.data.osap`:
    python run_phase1.py && python plot_phase1.py
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from rptensor import factors, rp_matrix, rp_pca_svd, rp_tensor, vec
from rptensor.backtest import (
    block_bootstrap_indices,
    bootstrap_metrics,
    oos_metrics,
    rolling_oos,
)
from rptensor.data.french import download_ff_factors, load_rf
from rptensor.data.osap import OUT_PATH
from rptensor.diagnostics import (
    mean_matrix_spectrum,
    residual_cov_summary,
    residual_tensor,
    to_corr,
)

HERE = Path(__file__).parent
GAMMAS = [-1, 0, 10, 20]  # -1 is PCA
KS = [1, 2, 3, 4, 5, 6]
WINDOW, BLOCK, B, SEED = 240, 12, 2000, 20261130
THIN = ["AdExp", "GrAdExp", "Mom6mJunk", "RDAbility"]  # decile-months with 3-5 stocks


def backtest(Xv):
    return {g: rolling_oos(Xv, lambda Z, K, g=g: rp_pca_svd(Z, K, g), KS, WINDOW) for g in GAMMAS}


def evaluate(runs, Xv, keep):
    """Metrics, bootstrap s.e., and paired differences vs PCA over OOS months `keep`."""
    X_oos = Xv[WINDOW:][keep]
    idx = block_bootstrap_indices(len(X_oos), B, BLOCK, np.random.default_rng(SEED))
    out, draws, points = {}, {}, {}
    for g in GAMMAS:
        for K in KS:
            port, resid = runs[g][K]["port"][keep], runs[g][K]["resid"][keep]
            points[g, K] = oos_metrics(port, resid, X_oos)
            draws[g, K] = bootstrap_metrics(port, resid, X_oos, idx)
            row = dict(points[g, K])
            row.update({f"{m}_se": float(d.std(ddof=1)) for m, d in draws[g, K].items()})
            if g != -1:
                for m in points[g, K]:
                    diff = draws[g, K][m] - draws[-1, K][m]
                    row[f"{m}_diff"] = points[g, K][m] - points[-1, K][m]
                    row[f"{m}_diff_se"] = float(diff.std(ddof=1))
            out.setdefault(str(g), {})[str(K)] = row
    return out


def aslist(obj):
    if isinstance(obj, dict):
        return {k: aslist(v) for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    return obj


def main():
    t0 = time.time()
    with np.load(OUT_PATH) as z:
        R, dates, signals = z["returns"], z["dates"], z["signals"]
        release = int(z["release"])
    rf_path = download_ff_factors()
    X = R - load_rf(dates, rf_path)[:, None, None]  # excess returns
    T, p1, p2 = X.shape
    Xv = vec(X)
    months = dates.astype(str)
    oos_months = months[WINDOW:]
    res = {
        "meta": {
            "T": T,
            "p1": p1,
            "C": p2,
            "signals": signals,
            "sample": [months[0], months[-1]],
            "oos": [oos_months[0], oos_months[-1]],
            "n_oos": T - WINDOW,
            "window": WINDOW,
            "bootstrap": {"B": B, "block": BLOCK, "seed": SEED},
            "osap_release": release,
            "rf_sha256": hashlib.sha256(rf_path.read_bytes()).hexdigest(),
        }
    }

    # (a) rolling out-of-sample
    runs = backtest(Xv)
    every = np.ones(T - WINDOW, bool)
    res["oos"] = evaluate(runs, Xv, every)
    res["oos_to_2017"] = evaluate(runs, Xv, oos_months <= "2017-12")
    thin_free = vec(X[:, :, ~np.isin(signals, THIN)])
    res["oos_no_thin"] = evaluate(backtest(thin_free), thin_free, every)
    res["oos_months"] = oos_months
    res["oos_port_returns"] = {str(g): {str(K): runs[g][K]["port"] for K in KS} for g in GAMMAS}
    print(f"(a) done at {time.time() - t0:.0f}s", flush=True)

    # (b) full-sample K = 5 residuals
    fits = {"PCA": rp_pca_svd(Xv, 5, -1), "RP-PCA": rp_pca_svd(Xv, 5, 10)}
    fits["RP-Tensor"] = rp_tensor(X, 5, 10)
    longer = rp_tensor(X, 5, 10, iters=90)  # convergence check for the tensor fit
    M10 = rp_matrix(Xv, 10)

    def objective(U):
        Q = np.linalg.qr(U)[0]
        return float(np.trace(Q.T @ M10 @ Q))

    res["tensor_objective"] = {
        "iters30": objective(fits["RP-Tensor"]),
        "iters90": objective(longer),
    }
    res["residual"] = {}
    rng = np.random.default_rng(SEED)
    C30, C90 = (
        residual_cov_summary(residual_tensor(Xv, U, p1, p2), 2, BLOCK, np.random.default_rng(SEED))
        for U in (fits["RP-Tensor"], longer)
    )
    res["tensor_convergence"] = {
        "max_abs_corr_change": np.abs(C90["corr"] - C30["corr"]).max(),
        "eig_ratio_corr_iters90": C90["eig_ratio_corr"],
    }
    for name, U in fits.items():
        E = residual_tensor(Xv, U, p1, p2)
        out = residual_cov_summary(E, B, BLOCK, rng)
        # separability check: the same statistic characteristic by characteristic
        lag1 = np.array([np.diag(to_corr(E[:, :, c].T @ E[:, :, c]), 1).mean() for c in range(p2)])
        out["lag1_by_signal_q10_q50_q90"] = np.quantile(lag1, [0.1, 0.5, 0.9])
        centred = residual_cov_summary(E - E.mean(0), 2, BLOCK, rng)
        out["max_abs_corr_change_if_demeaned"] = np.abs(centred["corr"] - out["corr"]).max()
        resid = Xv - factors(Xv, U) @ U.T
        out["unexplained_var"] = resid.var(0).sum() / Xv.var(0).sum()
        res["residual"][name] = out
    print(f"(b) done at {time.time() - t0:.0f}s", flush=True)

    # (c) spectrum of the 10 x C mean matrix (full sample, excess returns)
    res["mean_matrix"] = {
        key: mean_matrix_spectrum(X, B, BLOCK, np.random.default_rng(SEED), demean)
        for key, demean in [("raw", False), ("decile_demeaned", True)]
    }

    (HERE / "results.json").write_text(json.dumps(aslist(res), indent=1))
    print(f"wrote results.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
