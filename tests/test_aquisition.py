import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

from applications.acquisition import acquisition_ucb, acquisition_ei


def make_simple_gp():
    # simple 1D function y = x^2
    X = np.array([[0.0], [0.5], [1.0], [1.5], [2.0]])
    y = np.array([0.0, 0.25, 1.0, 2.25, 4.0])
    kernel = RBF(length_scale=1.0)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True)
    gp.fit(X, y)
    return gp


def test_ucb_returns_array_and_scalar():
    gp = make_simple_gp()
    x = np.array([1.0])
    ucb = acquisition_ucb(x, gp, beta=1.0)
    assert isinstance(ucb, np.ndarray)
    assert ucb.shape == (1,)
    # single scalar value
    assert float(ucb[0]) == float(ucb.ravel()[0])


def test_ei_non_negative_and_vectorized():
    gp = make_simple_gp()
    # choose best_y worse than predictions to get positive EI
    best_y = 10.0
    # test single candidate
    x = np.array([1.0])
    ei = acquisition_ei(x, gp, best_y, n=1)
    assert np.all(ei >= 0.0)
    # test multiple candidates
    Xcand = np.array([[0.1], [0.9], [1.2]])
    ei2 = acquisition_ei(Xcand, gp, best_y)
    assert ei2.shape[0] == Xcand.shape[0]
    assert np.all(ei2 >= 0.0)
