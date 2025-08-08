import numpy as np
from ddnm.forecasting import recouple_one_step


def test_three_series_recoupling_example():
    order = ["y1", "y2", "y3"]
    parents = {"y1": [], "y2": ["y1"], "y3": ["y1", "y2"]}
    coefs = {"y1": np.array([]), "y2": np.array([0.5]), "y3": np.array([0.3, 0.2])}
    means = {"y1": 0.10, "y2": 0.0, "y3": 0.0}
    vars_ = {"y1": 0.04, "y2": 0.01, "y3": 0.02}

    f, Q = recouple_one_step(order, parents, coefs, means, vars_)

    # Expected from README numeric example
    f_expected = np.array([0.10, 0.05, 0.04])
    Q_expected = np.array([
        [0.0400, 0.0200, 0.0160],
        [0.0200, 0.0200, 0.0100],
        [0.0160, 0.0100, 0.0268],
    ])

    assert np.allclose(f, f_expected, atol=1e-6)
    assert np.allclose(Q, Q_expected, atol=1e-6)
