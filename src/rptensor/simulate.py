"""Data-generating processes for Monte Carlo studies.

Baseline DGP (matrix-valued, p1 x p2):
    X_t = sum_k f_kt a_k b_k' + sigma_e * E_t
Factor 1: strong market (a = 1, b = 1). Factor 2: weak long-short factor with a
decile slope a_2 and sparse characteristic loadings b_2, volatility sigma2 and
monthly Sharpe ratio SR2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DGP:
    p1: int = 10
    p2: int = 37
    m_weak: int = 5          # characteristics the weak factor loads on
    mu_mkt: float = 0.005
    sd_mkt: float = 0.045
    sigma2: float = 0.003    # weak-factor volatility (monthly)
    SR2: float = 0.5         # weak-factor Sharpe ratio (monthly)
    sigma_e: float = 0.02    # idiosyncratic volatility
    rho: float = 0.0         # AR(1) correlation of noise across mode 1 (deciles)
    seed_loadings: int = 123

    def loadings(self):
        rng = np.random.default_rng(self.seed_loadings)
        a1, b1 = np.ones(self.p1), np.ones(self.p2)
        a2 = np.linspace(-1, 1, self.p1)
        b2 = np.zeros(self.p2)
        idx = rng.choice(self.p2, self.m_weak, replace=False)
        b2[idx] = rng.choice([-1.0, 1.0], self.m_weak)
        return [(a1, b1), (a2, b2)]

    def U(self):
        return np.column_stack([np.kron(b, a) for a, b in self.loadings()])

    def sample(self, T: int, rng: np.random.Generator):
        """Returns X (T, p1, p2) and true factors F (T, 2)."""
        mu = np.array([self.mu_mkt, self.SR2 * self.sigma2])
        sd = np.array([self.sd_mkt, self.sigma2])
        F = mu + sd * rng.standard_normal((T, 2))
        E = rng.standard_normal((T, self.p1, self.p2))
        if self.rho:
            idx = np.arange(self.p1)
            C = self.rho ** np.abs(np.subtract.outer(idx, idx))
            L = np.linalg.cholesky(C)
            E = np.einsum("ik,tkj->tij", L, E)
        X = np.zeros((T, self.p1, self.p2))
        for k, (a, b) in enumerate(self.loadings()):
            X += F[:, k, None, None] * np.outer(a, b)[None]
        return X + self.sigma_e * E, F
