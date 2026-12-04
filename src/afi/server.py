"""Server side: turns site answers into the log-likelihood callable that GPry queries."""
import math

import numpy as np

from .privacy import eps_to_rho, rho_to_eps
from .sites import Site


def build_sites(partitions, model, bounds, theta_ref, eps=math.inf, delta=1e-5, max_queries=None,
                noise="local", seed=0):
    """Create one ``Site`` per data partition with an equal per-query budget.

    Every site gets the same total budget ``rho(eps, delta)`` and charges ``rho / max_queries``
    per query, so each record (it sits at exactly one site) is protected at (eps, delta).
    ``noise``: "local" -> every site adds its own noise (no trust in the server; aggregate
    variance is K sigma^2). "central" -> sites return exact values and the aggregator adds noise
    once (models secure aggregation; here it is a trusted in-process aggregator).
    """
    if noise not in ("local", "central"):
        raise ValueError("noise must be 'local' or 'central'")
    rho = eps_to_rho(eps, delta)
    if not math.isinf(rho) and not max_queries:
        raise ValueError("a finite privacy budget needs max_queries to split it")
    rho_q = math.inf if math.isinf(rho) else rho / max_queries
    ss = np.random.SeedSequence(seed).spawn(len(partitions) + 1)
    sites = [Site(f"site{k}", X, y, model, bounds, theta_ref, rho_total=rho, rho_per_query=rho_q,
                  add_noise=(noise == "local"), rng=np.random.default_rng(ss[k]))
             for k, (X, y) in enumerate(partitions)]
    return sites, np.random.default_rng(ss[-1])


class FederatedLogLike:
    """Callable theta -> noisy sum_k [l_k(theta) - l_k(theta_ref)], passed to GPry as ``loglike``.

    Every call is one query round to all sites, logged in ``self.history``.
    """

    def __init__(self, sites, noise="local", rng=None):
        self.sites = list(sites)
        self.noise = noise
        self._rng = np.random.default_rng(rng)
        s0 = self.sites[0]
        if any(s.sigma != s0.sigma for s in self.sites):
            raise ValueError("this aggregator assumes equal per-site noise levels")
        # Central (secure-aggregation) noise is added once with the per-site sigma.
        self._central_sigma = s0.sigma if noise == "central" else 0.0
        self.history = []

    @property
    def noise_sd(self):
        """Standard deviation of the noise on each aggregated answer."""
        if self.noise == "central":
            return self._central_sigma
        return math.sqrt(sum(s.sigma**2 for s in self.sites))

    @property
    def n_records(self):
        return sum(s.n_records for s in self.sites)

    def privacy_spent(self, delta):
        """Worst-case (rho, eps) spent by any site so far."""
        rho = max(s.accountant.rho_spent for s in self.sites)
        return rho, rho_to_eps(rho, delta)

    def __call__(self, X):
        theta = np.asarray(X, dtype=float)
        value = sum(s.answer(theta) for s in self.sites)
        if self._central_sigma > 0:
            value += self._central_sigma * self._rng.normal()
        self.history.append((theta.copy(), value))
        return value

