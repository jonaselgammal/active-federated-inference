"""Drive GPry's active-learning loop against the federated log-likelihood."""
import numpy as np
from gpry import Runner

GPRY_MIN_NOISE = 1e-2  # GPry's default regressor noise level (log-posterior units)


def run_gpry(loglike, bounds, max_queries, noise_sd=0.0, seed=0, converge=True, verbose=1,
             checkpoint=None):
    """Run GPry on ``loglike`` (one call = one federated query round).

    ``max_queries`` caps GPry's truth evaluations; the sites' accountants refuse anything beyond
    their budget anyway. DP noise is homoscedastic (equal per-query budget), so it enters GPry as
    its scalar regressor noise level.
    With DP noise GPry's default convergence test (agreement of predictions with new noisy
    evaluations) is not meaningful, so pass ``converge=False`` to spend the full query budget.
    Returns (runner, samples X, weights w).
    """
    surrogate = {"regressor": {"noise_level": max(float(noise_sd), GPRY_MIN_NOISE)}}
    kwargs = {} if converge else {"convergence_criterion": False}
    d = len(bounds)
    options = {"max_total": max_queries, "max_initial": min(max_queries, int(30 * d**1.5))}
    runner = Runner(loglike, bounds, surrogate=surrogate, options=options,
                    checkpoint=checkpoint, seed=seed, verbose=verbose, plots=False, **kwargs)
    runner.run()  # ends with an MC sample of the final surrogate
    mc = runner.last_mc_samples()
    w = mc["w"] if mc["w"] is not None else np.ones(len(mc["X"]))
    return runner, np.asarray(mc["X"]), np.asarray(w)
