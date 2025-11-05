"""Acquisition functions for Bayesian optimization.

This module provides simple implementations of UCB and EI that are
compatible with the call sites used by `BayesianOptimizer`.

Functions
---------
acquisition_ucb(x, gp, kappa=2.0)
    Upper Confidence Bound (for maximization): mu + kappa * sigma

acquisition_ei(x, gp, best, minimize=True, xi=0.01)
    Expected Improvement. If `minimize=True` the improvement is best - mu.
"""
from __future__ import annotations

# no typing imports required

import numpy as np
from scipy.stats import norm


def acquisition_ucb(x: np.ndarray, gp_model, beta: float = 2.0) -> np.ndarray:
    """Upper confidence bound (UCB) acquisition.

    This implementation is vectorized: `x` can be a single 1-D point or
    a 2-D array of candidates. The function returns the UCB values for
    each candidate as a 1-D numpy array.

    Parameters
    ----------
    x
        Candidate point(s). Shape (n_features,) or (n_candidates, n_features).
    gp_model
        A fitted GaussianProcessRegressor implementing ``predict(..., return_std=True)``.
    beta
        Exploration-exploitation parameter (higher -> more exploration).

    Returns
    -------
    ndarray
        UCB values (1-D array with length equal to number of candidates).
    """
    x_arr = np.atleast_2d(np.asarray(x))
    mu, std = gp_model.predict(x_arr, return_std=True)
    # ensure arrays are 1-D
    mu = np.asarray(mu).ravel()
    std = np.asarray(std).ravel()
    return mu + beta * std


def acquisition_ei(
    x: np.ndarray, gp_model, best_y: float, n: int | None = None, minimize: bool = True, xi: float = 0.01
) -> np.ndarray:
    """Expected Improvement (EI) acquisition.

    Parameters
    ----------
    x
        Candidate point(s). If `n` is provided `x` will be reshaped to
        (-1, n). Otherwise `x` must already have shape (n_candidates, n_features)
        or (n_features,) for a single candidate.
    gp_model
        A fitted GaussianProcessRegressor implementing ``predict(..., return_std=True)``.
    best_y
        Current best observed objective value (for minimization use np.min).
    n
        Optional number of input features for reshaping a flat vector.
    minimize
        If True smaller objective values are considered better.
    xi
        Small positive exploration parameter.

    Returns
    -------
    ndarray
        EI values for each candidate (1-D array).
    """
    arr = np.asarray(x)
    if n is not None:
        x_arr = arr.reshape(-1, n)
    else:
        x_arr = np.atleast_2d(arr)

    mu, std = gp_model.predict(x_arr, return_std=True)
    mu = np.asarray(mu).ravel()
    std = np.asarray(std).ravel()

    # numerical stability
    std = np.maximum(std, 1e-10)

    if minimize:
        improvement = best_y - mu - xi
    else:
        improvement = mu - best_y - xi

    z = improvement / std
    ei = improvement * norm.cdf(z) + std * norm.pdf(z)
    # EI is non-negative
    return np.maximum(0.0, ei)
