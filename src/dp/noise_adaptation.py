"""Adjust each transaction's gradient clipping bound using labelled LAC difficulty.

A sample with true-class probability p gets a scale (1-lambda) + lambda*(1-p).
The bound is never greater than the nominal C. The Gaussian noise on the summed
gradient is fixed at sigma*C for the local run. Gradients already below the
smaller bound are unchanged. The reporting ratio is a noise-to-bound ratio.
"""

import numpy as np
import torch


def uncertainty_to_clip_scale(u, lambda_adapt: float, min_scale: float = 0.1):
    """w_i = (1 - lambda) + lambda * u_i, clamped to [min_scale, 1]."""
    w = (1.0 - lambda_adapt) + lambda_adapt * u
    if isinstance(w, torch.Tensor):
        return torch.clamp(w, min=min_scale, max=1.0)
    return np.clip(w, min_scale, 1.0)


def conceptual_sigma(u, sigma_base: float, lambda_adapt: float, min_scale: float = 0.1):
    """Effective per-sample noise multiplier sigma_base / w_i (for reporting)."""
    return sigma_base / uncertainty_to_clip_scale(u, lambda_adapt, min_scale)


def compute_adapted_sigma(normalised_scores, sigma_base, lambda_adapt, sigma_min_ratio=0.1):
    """Backwards-compatible name for conceptual_sigma (kept for older scripts)."""
    return conceptual_sigma(normalised_scores, sigma_base, lambda_adapt, sigma_min_ratio)
