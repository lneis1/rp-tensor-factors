"""Evaluation metrics for factor models.

detect        : corr of a true factor with the estimated factor space (sqrt R^2)
tangency_sr   : OOS Sharpe ratio of the tangency portfolio of estimated factors
pricing       : RMS alpha and cross-sectional R^2 of time-series regressions
"""
from __future__ import annotations

import numpy as np


def detect(Fhat: np.ndarray, f_true: np.ndarray) -> float:
    Z = np.column_stack([np.ones(len(f_true)), Fhat])
    beta, *_ = np.linalg.lstsq(Z, f_true, rcond=None)
    r = f_true - Z @ beta
    return float(np.sqrt(max(0.0, 1 - r.var() / f_true.var())))


def tangency_sr(F_train: np.ndarray, F_test: np.ndarray) -> float:
    """Monthly Sharpe of w = Sigma^{-1} mu (estimated on train) applied to test."""
    mu = F_train.mean(0)
    S = np.atleast_2d(np.cov(F_train.T))
    w = np.linalg.solve(S, mu)
    p = F_test @ w
    return float(p.mean() / p.std())


def pricing(Xv: np.ndarray, F: np.ndarray) -> dict:
    """Time-series regressions x_n = alpha_n + beta_n F + e.

    Returns RMS alpha, cross-sectional R^2 (1 - sum alpha^2 / sum demeaned
    means^2) and the share of unexplained time-series variance.
    """
    T = len(F)
    Z = np.column_stack([np.ones(T), F])
    coef, *_ = np.linalg.lstsq(Z, Xv, rcond=None)
    alpha = coef[0]
    resid = Xv - Z @ coef
    xbar = Xv.mean(0)
    return {
        "rms_alpha": float(np.sqrt(np.mean(alpha ** 2))),
        "r2_xs": float(1 - np.sum(alpha ** 2) / np.sum((xbar - xbar.mean()) ** 2)),
        "unexplained_var": float(resid.var(0).sum() / Xv.var(0).sum()),
    }
