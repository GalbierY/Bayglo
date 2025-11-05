import os
import numpy as np

from applications.main_bayesian import BayesianOptimizer
from applications.acquisition import acquisition_ucb


def simulator(x, test_run):
    # return 1D output as a length-1 array to keep shapes consistent
    return np.array([np.sum(np.asarray(x) ** 2)])


def test_bayesian_optimizer_small_ga(tmp_path):
    # Use a very small GA to keep the test fast
    ga_params = {"num_generations": 2, "sol_per_pop": 10, "num_parents_mating": 5}

    opt = BayesianOptimizer(
        n_iterations=1,
        aq_func=acquisition_ucb,
        minima=[0.0, 0.0],
        maxima=[1.0, 1.0],
        output_choice=None,
        variable_names=["x1", "x2"],
        reference=None,
        test_run=False,
        object_function=simulator,
        n_initial_samples=3,
        ga_params=ga_params,
    )

    # after running, expect some internal attributes to be present
    assert hasattr(opt, "lhs_samples")
    assert hasattr(opt, "y_vals")
    # ensure model save created a file
    model_file = f"kriging_model_{opt.n_iterations}.pkl"
    assert os.path.exists(model_file)
    # cleanup
    try:
        os.remove(model_file)
    except OSError:
        pass
