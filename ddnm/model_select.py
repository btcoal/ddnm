"""Model space and power-discounted Bayesian model selection utilities.

Provides data structures and minimal routines to maintain posterior weights over
candidate models differing in parents, lags, and discounts.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np


@dataclass(frozen=True)
class CandidateModel:
    parents: Tuple[str, ...]
    num_lags: int
    state_discount: float
    vol_discount: float


def init_model_probabilities(num_models: int) -> np.ndarray:
    weights = np.ones(num_models, dtype=float)
    weights /= weights.sum()
    return weights


def update_model_probabilities(
    prior_weights: np.ndarray,
    log_likelihoods: np.ndarray,
    power_discount: float,
) -> np.ndarray:
    """Power-discounted update: w_t ∝ (w_{t-1})^α * L^α.

    Accepts log-likelihoods to ensure numerical stability.
    """
    log_prior = np.log(prior_weights + 1e-300)
    log_post_unnorm = power_discount * (log_prior + log_likelihoods)
    # log-sum-exp normalization
    c = np.max(log_post_unnorm)
    w = np.exp(log_post_unnorm - c)
    w /= w.sum()
    return w


def model_averaged_forecast(means: np.ndarray, variances: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    """Return mixture mean and variance from component means/variances and weights.
    """
    f = float(np.sum(weights * means))
    second_moment = np.sum(weights * (variances + means * means))
    q = float(second_moment - f * f)
    return f, q
