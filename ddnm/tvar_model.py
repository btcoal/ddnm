"""Time-varying autoregressive (TVAR) predictors construction.

Builds per-series predictor matrices including intercept, own lags, and
optionally contemporaneous parents (values will be supplied at forecast time).
"""
from __future__ import annotations
from typing import Dict, List, Sequence
import numpy as np
import pandas as pd


def make_predictors_matrix(
    data: pd.DataFrame,
    order: Sequence[str],
    parents_by_series: Dict[str, List[str]],
    num_lags: int,
) -> Dict[str, pd.DataFrame]:
    """Create predictor matrices X_j for each series j.

    Columns include: intercept, own lags y_{t-1..t-p}. Parent contemporaneous
    values are not included here, as they are handled via recoupling at forecast time.
    """
    predictors: Dict[str, pd.DataFrame] = {}
    for series in order:
        cols = {"intercept": np.ones(len(data))}
        # Own lags
        for lag in range(1, num_lags + 1):
            cols[f"lag_{lag}"] = data[series].shift(lag).to_numpy()
        X = pd.DataFrame(cols, index=data.index)
        predictors[series] = X
    return predictors
