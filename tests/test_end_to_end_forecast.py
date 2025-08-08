import numpy as np
import pandas as pd

from ddnm.forecasting import fit_filter_all_series, one_step_joint_forecast


def test_end_to_end_joint_forecast_shapes():
    # Simple synthetic triangular system with three series
    rng = np.random.default_rng(0)
    n = 200
    y1 = rng.normal(0.0, 0.2, size=n)
    y2 = 0.5 * y1 + rng.normal(0.0, 0.1, size=n)
    y3 = 0.3 * y1 + 0.2 * y2 + rng.normal(0.0, 0.15, size=n)
    data = pd.DataFrame({"y1": y1, "y2": y2, "y3": y3})

    order = ["y1", "y2", "y3"]
    parents = {"y1": [], "y2": ["y1"], "y3": ["y1", "y2"]}

    states = fit_filter_all_series(
        data=data,
        order=order,
        parents_by_series=parents,
        num_lags=0,
        state_discount=0.98,
        vol_discount=0.98,
        init_obs_var=0.1,
        init_dof=8.0,
    )

    f, Q = one_step_joint_forecast(
        data=data,
        order=order,
        parents_by_series=parents,
        states=states,
        num_lags=0,
    )

    assert f.shape == (3,)
    assert Q.shape == (3, 3)
    # Positive variances and symmetric covariance
    assert np.all(np.diag(Q) > 0)
    assert np.allclose(Q, Q.T)
