"""rptensor: risk-premium tensor factor models."""
from .estimators import (factors, pca, rp_pca, rp_tensor, tensor_pca,
                         whitened_rp_tensor, vec, unvec, rp_matrix)
from .metrics import detect, pricing, tangency_sr
from .simulate import DGP

__all__ = ["factors", "pca", "rp_pca", "rp_tensor", "tensor_pca", "whitened_rp_tensor",
           "vec", "unvec", "rp_matrix", "detect", "pricing", "tangency_sr", "DGP"]
__version__ = "0.1.0"
