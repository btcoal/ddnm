"""Forecast recoupling and multi-step simulation for DDNMs.

Minimal stubs to be expanded: analytic one-step recoupling and multi-step MC.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from .dlm_filter import DlmState, init_dlm_state, dlm_filter_step


def recouple_one_step(
    order: List[str],
    parents_by_series: Dict[str, List[str]],
    contemporaneous_coefs: Dict[str, np.ndarray],
    univariate_means: Dict[str, float],
    univariate_vars: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytic one-step recoupling for triangular system.

    contemporaneous_coefs maps each series to coefficients on its parents in the
    same order as parents_by_series[series]. For root nodes, provide empty arrays.
    Returns (mean_vector, covariance_matrix) in the order specified by `order`.
    """
    m = len(order)
    name_to_index = {name: idx for idx, name in enumerate(order)}
    f = np.zeros(m)
    Q = np.zeros((m, m))

    # Process in order, building mean and covariance
    for name in order:
        j = name_to_index[name]
        parent_names = parents_by_series.get(name, [])
        a_gamma = contemporaneous_coefs.get(name, np.zeros(len(parent_names)))
        if len(parent_names) == 0:
            f[j] = univariate_means[name]
            Q[j, j] = univariate_vars[name]
        else:
            parent_idx = np.array([name_to_index[p] for p in parent_names], dtype=int)
            f[j] = float(a_gamma @ f[parent_idx]) + univariate_means[name]
            # variance from parents plus idiosyncratic variance
            Q[j, j] = float(a_gamma @ Q[np.ix_(parent_idx, parent_idx)] @ a_gamma) + univariate_vars[name]
            # cross-covariances with predecessors
            for h in range(j):
                # Cov(y_j, y_h) = sum_k a_{jk} Cov(y_k, y_h)
                cov = 0.0
                for k, pk in enumerate(parent_idx):
                    cov += a_gamma[k] * Q[pk, h]
                Q[j, h] = cov
                Q[h, j] = cov

    return f, Q


def simulate_paths():
    raise NotImplementedError("Multi-step simulation stub; to be implemented.")


# ---------- Minimal end-to-end filtering and one-step forecasting ----------

def _build_predictor_vector(
    data: pd.DataFrame,
    series: str,
    t_loc: int,
    parents_by_series: Dict[str, List[str]],
    num_lags: int,
) -> np.ndarray:
    """Predictor vector at time index t_loc for filtering.

    Composition: [intercept, own lags (t-1..t-p), contemporaneous parents at t]
    """
    values: List[float] = [1.0]
    # own lags
    for lag in range(1, num_lags + 1):
        values.append(float(data.iloc[t_loc - lag][series]))
    # contemporaneous parents
    for parent in parents_by_series.get(series, []):
        values.append(float(data.iloc[t_loc][parent]))
    return np.asarray(values, dtype=float)


def fit_filter_all_series(
    data: pd.DataFrame,
    order: List[str],
    parents_by_series: Dict[str, List[str]],
    num_lags: int,
    state_discount: float,
    vol_discount: float,
    init_obs_var: float = 1.0,
    init_dof: float = 10.0,
) -> Dict[str, DlmState]:
    """Run one-pass filtered updates for all series given a triangular structure.

    Returns final DLM states per series (posterior at last observed time).
    """
    if num_lags < 0:
        raise ValueError("num_lags must be >= 0")
    if len(data) <= num_lags:
        raise ValueError("Not enough rows to account for lags")

    # Initialize states per series with dimension = 1 + p + |parents|
    states: Dict[str, DlmState] = {}
    for name in order:
        n_coeff = 1 + num_lags + len(parents_by_series.get(name, []))
        states[name] = init_dlm_state(
            n_coeff=n_coeff,
            init_obs_var=init_obs_var,
            init_dof=init_dof,
        )

    # Iterate over time, starting at first index with all lags available
    for t_loc in range(num_lags, len(data)):
        # process in triangular order so parents' y_t are already in the row
        for name in order:
            x_t = _build_predictor_vector(data, name, t_loc, parents_by_series, num_lags)
            y_t = float(data.iloc[t_loc][name])
            new_state, _f, _q = dlm_filter_step(
                state=states[name],
                y_t=y_t,
                x_t=x_t,
                state_discount=state_discount,
                vol_discount=vol_discount,
            )
            states[name] = new_state

    return states


def one_step_joint_forecast(
    data: pd.DataFrame,
    order: List[str],
    parents_by_series: Dict[str, List[str]],
    states: Dict[str, DlmState],
    num_lags: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute joint one-step-ahead forecast (f, Q) using filtered states.

    Uses:
      - a_phi (intercept + lags) from state.coef_mean
      - a_gamma (parents) from state.coef_mean
      - univariate idiosyncratic variance = state.obs_var
      - univariate mean = x_phi @ a_phi built from last row's lags
    and recouples via contemporaneous coefficients a_gamma.
    """
    if len(data) <= 0:
        raise ValueError("data must have at least 1 row")
    last_loc = len(data) - 1

    contemporaneous_coefs: Dict[str, np.ndarray] = {}
    univariate_means: Dict[str, float] = {}
    univariate_vars: Dict[str, float] = {}

    for name in order:
        parents = parents_by_series.get(name, [])
        phi_size = 1 + num_lags
        gamma_size = len(parents)
        coeffs = states[name].coef_mean
        if coeffs.shape[0] != phi_size + gamma_size:
            raise ValueError(
                f"State size mismatch for {name}: got {coeffs.shape[0]}, expected {phi_size + gamma_size}"
            )
        a_phi = coeffs[:phi_size]
        a_gamma = coeffs[phi_size:]

        # Build x_phi for t+1 using last known lags at time t
        x_values: List[float] = [1.0]
        for lag in range(1, num_lags + 1):
            x_values.append(float(data.iloc[last_loc - (lag - 1)][name] if last_loc - (lag - 1) >= 0 else data.iloc[0][name]))
        x_phi = np.asarray(x_values, dtype=float)

        contemporaneous_coefs[name] = a_gamma.copy()
        univariate_means[name] = float(x_phi @ a_phi)
        univariate_vars[name] = float(states[name].obs_var)

    return recouple_one_step(order, parents_by_series, contemporaneous_coefs, univariate_means, univariate_vars)
