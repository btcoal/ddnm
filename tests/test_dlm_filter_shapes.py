import numpy as np
from ddnm.dlm_filter import init_dlm_state, dlm_filter_step


def test_dlm_step_shapes_and_types():
    state = init_dlm_state(n_coeff=3, init_obs_var=0.5, init_dof=8.0)
    y_t = 0.3
    x_t = np.array([1.0, 0.1, -0.2])
    new_state, f_t, q_t = dlm_filter_step(state, y_t, x_t, state_discount=0.98, vol_discount=0.97)

    assert isinstance(f_t, float)
    assert isinstance(q_t, float)
    assert new_state.coef_mean.shape == (3,)
    assert new_state.coef_cov.shape == (3, 3)
    assert new_state.obs_var > 0.0
    assert new_state.dof > state.dof
