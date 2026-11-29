"""rptensor: risk-premium tensor factor models."""

from .estimators import (
    factors,
    pca,
    rp_matrix,
    rp_pca,
    rp_pca_svd,
    rp_tensor,
    tensor_pca,
    unvec,
    vec,
    whitened_rp_tensor,
)
from .metrics import detect, pricing, tangency_sr
from .simulate import DGP

__all__ = [
    "DGP",
    "detect",
    "factors",
    "pca",
    "pricing",
    "rp_matrix",
    "rp_pca",
    "rp_pca_svd",
    "rp_tensor",
    "tangency_sr",
    "tensor_pca",
    "unvec",
    "vec",
    "whitened_rp_tensor",
]
__version__ = "0.1.0"
