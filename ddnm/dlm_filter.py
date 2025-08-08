"""Discounted Dynamic Linear Model (DLM) filtering utilities.

This module provides minimal, clear implementations for initializing and running
one-step DLM updates with state and volatility discounting.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class DlmState:
    """State for a single series DLM.

    Attributes:
        coef_mean: Posterior mean vector m_t of regression coefficients.
        coef_cov: Posterior covariance matrix C_t of regression coefficients.
        obs_var: Posterior residual variance s_t (scalar).
        dof: Effective degrees of freedom r_t (scalar, > 2 preferred).
    """

    coef_mean: np.ndarray
    coef_cov: np.ndarray
    obs_var: float
    dof: float


def init_dlm_state(
    n_coeff: int,
    init_mean: Optional[np.ndarray] = None,
    init_cov: Optional[np.ndarray] = None,
    init_obs_var: float = 1.0,
    init_dof: float = 10.0,
) -> DlmState:
    if init_mean is None:
        init_mean = np.zeros(n_coeff)
    if init_cov is None:
        init_cov = np.eye(n_coeff) * 10.0
    return DlmState(
        coef_mean=np.asarray(init_mean, dtype=float),
        coef_cov=np.asarray(init_cov, dtype=float),
        obs_var=float(init_obs_var),
        dof=float(init_dof),
    )


def dlm_filter_step(
    state: DlmState,
    y_t: float,
    x_t: np.ndarray,
    state_discount: float,
    vol_discount: float,
) -> Tuple[DlmState, float, float]:
    """One-step DLM update with discounting.

    Returns (new_state, f_t, q_t) where f_t and q_t are forecast mean/variance.
    """
    m_t = state.coef_mean
    C_t = state.coef_cov
    s_t = state.obs_var
    r_t = state.dof

    # Evolution step with discounts
    R_t = C_t / state_discount
    a_t = m_t

    # One-step forecast
    f_t = float(x_t @ a_t)
    q_t = float(s_t * (1.0 + x_t @ (R_t @ x_t)))

    # Prediction error and adaptive variance update (conjugate t/gamma formulation)
    e_t = y_t - f_t
    r_next = vol_discount * r_t + 1.0
    s_next = (vol_discount * r_t * s_t + (e_t * e_t) / (1.0 + x_t @ (R_t @ x_t))) / r_next

    # Kalman gain and posterior update
    A_t = (R_t @ x_t) / (1.0 + x_t @ (R_t @ x_t))
    m_next = a_t + A_t * e_t
    C_next = s_next / s_t * (R_t - np.outer(A_t, A_t) * (1.0 + x_t @ (R_t @ x_t)))

    return (
        DlmState(
            coef_mean=m_next,
            coef_cov=C_next,
            obs_var=float(s_next),
            dof=float(r_next),
        ),
        f_t,
        q_t,
    )
