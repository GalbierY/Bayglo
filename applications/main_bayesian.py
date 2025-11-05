"""Bayesian optimization runner (refactored for library use).

This module provides a class `BayesianOptimizer` that runs a
simple Bayesian optimization loop using a Gaussian process
surrogate and a genetic algorithm acquisition maximizer.

The implementation focuses on readability, PEP8/Ruff conventions
and making the optimizer more configurable for future packaging
as a library.

Note: This file keeps compatibility with the original project's
external dependencies (for example `Tools.functions` and
`Read_and_Run.Run_Simulation_F`). The objective/acquisition
implementations are delegated to those modules.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import joblib
import numpy as np
from nds import ndomsort
from pyDOE import lhs
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

import pygad

# acquisition functions should be provided via `aq_func` argument

LOGGER = logging.getLogger(__name__)
LOGGER.addHandler(logging.NullHandler())


class BayesianOptimizer:
    """A configurable Bayesian optimizer wrapper.

    Parameters
    ----------
    n_iterations:
        Number of Bayesian optimization iterations to run.
    aq_func:
        A callable acquisition function (for example functions in
        `applications.surrogate`). It must be provided and will be used
        as the GA fitness (higher is better). If an `objective` callable
        is provided it takes priority over `aq_func`.
    minima, maxima:
        Sequence of lower/upper bounds for each input dimension.
    output_choice:
        Free-form value forwarded to simulation (kept for compatibility).
    variable_names:
        Names of the input variables.
    reference:
        Reference point used by some acquisition functions.
    test_run:
        Flag propagated to simulation function (kept for compatibility).
    n_initial_samples:
        Number of initial LHS samples.
    output_point:
        Optional output point metadata (kept for compatibility).
    kernel:
        Optional sklearn kernel to use for the Gaussian process.
    """

    def __init__(
        self,
        n_iterations: int,
        aq_func: Callable,
        minima: Sequence[float],
        maxima: Sequence[float],
        output_choice: Any,
        variable_names: Sequence[str],
        reference: Optional[np.ndarray],
        test_run: bool,
        object_function: Callable[[np.ndarray, bool], np.ndarray],
        n_initial_samples: int = 10,
        output_point: Optional[Any] = None,
        kernel: Optional[Any] = None,
        objective: Optional[Callable[[Any, Sequence[float], int], float]] = None,
        ga_params: Optional[Dict[str, int]] = None,
    ) -> None:
        self.variable_names = list(variable_names)
        self.n_initial_samples = int(n_initial_samples)
        # acquisition function (callable) provided by caller
        self.aq_func = aq_func
        self.reference = reference
        self.output_point = output_point
        self.pareto_history: Dict[int, np.ndarray] = {}

        # Required explicit simulation function: object_function(x, test_run) -> ndarray
        self.object_function = object_function
        # Optional explicit objective callable (pygad signature or custom)
        self.objective = objective
        # GA tuning parameters (num_generations, sol_per_pop, etc.)
        self.ga_params = dict(ga_params or {})

        self.x_maximum = [float(m) for m in maxima]
        self.x_minimum = [float(m) for m in minima]
        self.n_iterations = int(n_iterations)
        self.output_choice = output_choice
        self.time_list: List[float] = []

        self.kernel = kernel or (1.0 * Matern(length_scale=1.0))

        # Validate inputs early
        self._validate_init()

        # Initialize GP and data
        (self.gp_model, self.lhs_samples, self.y_vals, self.Y, self.weights) = (
            self._initial_sets(test_run)
        )

        # Main optimization loop
        for iteration in range(self.n_iterations):
            LOGGER.info("Iteration: %d/%d", iteration + 1, self.n_iterations)

            # Fit GP surrogate
            self.gp_model.fit(self.lhs_samples, self.Y)

            # Run GA to maximize acquisition
            ga = self._create_ga_instance()
            solution, fitness, sol_idx = ga.best_solution()
            x_best = np.asarray(solution).reshape(1, -1)

            start_sim = time.time()
            y_next = np.asarray(self.object_function(x_best[0], test_run))
            end_sim = time.time()

            self.time_list.append(end_sim - start_sim)

            new_Y = float(np.dot(y_next, self.weights))

            self.lhs_samples = np.vstack((self.lhs_samples, x_best))
            self.y_vals = np.vstack((self.y_vals, y_next))
            self.Y = np.append(self.Y, new_Y)

            # Save intermediate Pareto fronts at 1/3, 2/3 and final
            checkpoints = [round(self.n_iterations / 3), round(2 * self.n_iterations / 3), self.n_iterations]
            if iteration + 1 in checkpoints:
                y_for_pf = np.array([[v[0], v[1]] for v in self.y_vals])
                fronts = ndomsort.non_domin_sort(y_for_pf, only_front_indices=True)
                pareto_idx = [i for i, f in enumerate(fronts) if f == 0]
                self.pareto_history[iteration + 1] = y_for_pf[pareto_idx]

        # Save final model
        self.save_model(f"kriging_model_{self.n_iterations}.pkl")

        # Postprocess Pareto front
        self.y_vals_for_pf = np.array([[v[0], v[1]] for v in self.y_vals])
        fronts = ndomsort.non_domin_sort(self.y_vals_for_pf, only_front_indices=True)
        self.pareto_front_indices = [i for i, f in enumerate(fronts) if f == 0]
        self.pareto_front = self.y_vals_for_pf[self.pareto_front_indices]

        self.sim_time = sum(self.time_list) + getattr(self, "init_data_time", 0.0)

    # -- Internal helpers -------------------------------------------------
    def _validate_init(self) -> None:
        if len(self.x_minimum) != len(self.x_maximum):
            raise ValueError("`minima` and `maxima` must have the same length")
        if len(self.x_minimum) != len(self.variable_names):
            raise ValueError("`variable_names` length must match bounds length")

    def _initial_sets(self, test_run: bool):
        """Create initial LHS samples and evaluate the simulator.

        Returns the GP, X_init, y_init, scalarized Y and weights.
        """
        n_vars = len(self.variable_names)
        self.lhs_samples = lhs(n_vars, samples=self.n_initial_samples)
        bounds_span = np.asarray(self.x_maximum) - np.asarray(self.x_minimum)
        self.lhs_samples = self.lhs_samples * bounds_span + np.asarray(self.x_minimum)
        self.lhs_samples = np.round(self.lhs_samples, 1)

        start = time.time()
        # Evaluate initial samples using the provided object_function
        self.y_vals = np.array([np.asarray(self.object_function(x, test_run)) for x in self.lhs_samples])
        end = time.time()
        self.init_data_time = end - start

        # Simple equal weighting across outputs
        weights = np.ones(self.y_vals.shape[1]) / float(self.y_vals.shape[1])
        Y = np.dot(self.y_vals, weights)

        gp = GaussianProcessRegressor(kernel=self.kernel, n_restarts_optimizer=10, normalize_y=True)

        LOGGER.debug("lhs shape: %s", self.lhs_samples.shape)

        return gp, self.lhs_samples, self.y_vals, Y, weights

    def save_model(self, filename: str) -> None:
        """Fit final GP and save model + raw y-values to a joblib file."""
        self.gp_model.fit(self.lhs_samples, self.Y)
        joblib.dump({"model": self.gp_model, "y_vals": self.y_vals}, filename)

    def load_model(self, filename: str):
        data = joblib.load(filename)
        LOGGER.info("Model loaded from %s", filename)
        return data.get("model")

    # -- Acquisition wrapper methods --------------------------------------
    # an explicit acquisition callable `aq_func` (or an `objective`) to be
    # provided by the caller. See `applications.acquisition` for examples.

    # -- GA creation ------------------------------------------------------
    def _create_ga_instance(self) -> pygad.GA:
        # Priority: explicit objective callable -> aq_func (callable)
        if callable(self.objective):
            # If provided, accept either pygad signature or simple(sol) callables
            def fitness_wrapper(ga_inst, sol, idx):
                try:
                    return float(self.objective(ga_inst, sol, idx))
                except TypeError:
                    return float(self.objective(sol))

            fitness = fitness_wrapper
        elif callable(self.aq_func):
            # Wrap aq_func to pygad fitness signature. aq_func may accept
            # (x, gp), (x, gp, best) or (x, gp, best, n). Support vector
            # outputs by taking the first element.
            def fitness(_ga, sol, _idx):
                try:
                    val = self.aq_func(sol, self.gp_model)
                except TypeError:
                    try:
                        val = self.aq_func(sol, self.gp_model, np.min(self.Y))
                    except TypeError:
                        # fallback trying to pass n features
                        val = self.aq_func(sol, self.gp_model, np.min(self.Y), len(self.variable_names))

                arr = np.asarray(val)
                if arr.size == 0:
                    return 0.0
                return float(arr.ravel()[0])

            fitness = fitness
        else:
            raise ValueError("`aq_func` must be a callable acquisition function")

        num_generations = int(self.ga_params.get("num_generations", 1000))
        sol_per_pop = int(self.ga_params.get("sol_per_pop", 200))
        num_parents_mating = int(self.ga_params.get("num_parents_mating", round(sol_per_pop / 2)))
        num_genes = len(self.variable_names)

        gene_space = [{"low": low, "high": high} for low, high in zip(self.x_minimum, self.x_maximum)]

        ga = pygad.GA(
            num_generations=num_generations,
            num_parents_mating=num_parents_mating,
            sol_per_pop=sol_per_pop,
            num_genes=num_genes,
            gene_space=gene_space,
            fitness_func=fitness,
            parent_selection_type="tournament",
            keep_parents=1,
            crossover_type="single_point",
            save_solutions=True,
            save_best_solutions=True,
            mutation_type="adaptive",
            mutation_percent_genes=[0.1, 0.3],
            stop_criteria="saturate_30",
            allow_duplicate_genes=True,
        )

        ga.run()
        LOGGER.info("Total solutions evaluated: %d", len(ga.solutions))
        self.bests = getattr(ga, "best_solutions", None)
        return ga

    # Note: object_function must be provided to the constructor. No fallback is used.


__all__ = ["BayesianOptimizer"]

        

    