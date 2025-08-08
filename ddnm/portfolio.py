"""Portfolio utilities using forecast mean and covariance.

Minimal mean–variance routines to be expanded.
"""
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np


def markowitz_weights(mean: np.ndarray, cov: np.ndarray, target_return: Optional[float] = None) -> np.ndarray:
    """Unconstrained Markowitz solutions (may include shorts)."""
    n = len(mean)
    ones = np.ones(n)
    inv_cov = np.linalg.pinv(cov)
    A = ones @ inv_cov @ ones
    B = ones @ inv_cov @ mean
    C = mean @ inv_cov @ mean
    if target_return is None:
        # Minimum variance portfolio
        w = (inv_cov @ ones) / A
    else:
        # Target return portfolio
        lambda1 = (C - target_return * B) / (A * C - B * B)
        lambda2 = (target_return * A - B) / (A * C - B * B)
        w = lambda1 * (inv_cov @ ones) + lambda2 * (inv_cov @ mean)
    return w


def portfolio_metrics(weights: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> dict:
    port_mean = float(weights @ mean)
    port_var = float(weights @ cov @ weights)
    return {"mean": port_mean, "var": port_var, "std": float(np.sqrt(port_var))}


def optimize_portfolio(mean: np.ndarray, cov: np.ndarray, strategy: str = "min_variance", target_return: Optional[float] = None) -> np.ndarray:
    if strategy == "min_variance":
        return markowitz_weights(mean, cov, None)
    if strategy == "target_return":
        if target_return is None:
            raise ValueError("target_return must be provided for target_return strategy")
        return markowitz_weights(mean, cov, target_return)
    raise ValueError(f"Unknown strategy: {strategy}")
