import numpy as np
from ddnm.model_select import update_model_probabilities, model_averaged_forecast


def test_model_probability_update_and_mixture_moments():
    # From README numeric example
    prior = np.array([0.5, 0.5])
    alpha = 0.98
    # Likelihoods L1≈1.760, L2≈1.422; use logs
    logL = np.log(np.array([1.760, 1.422]))

    w = update_model_probabilities(prior, logL, alpha)
    assert np.allclose(w, np.array([0.552, 0.448]), atol=1e-3)

    means = np.array([0.10, 0.05])
    vars_ = np.array([0.04, 0.05])
    f, q = model_averaged_forecast(means, vars_, w)

    assert np.allclose(f, 0.0776, atol=1e-4)
    assert np.allclose(q, 0.0451, atol=1e-3)
