"""Data-holding sites. A site answers only scalar log-likelihood-difference queries.

A site enforces its own privacy budget: it computes the sensitivity and the noise level itself
from public quantities (the prior box, theta_ref, R) and its own accountant. It does not trust
the server's numbers.
"""
import math

import numpy as np

from .privacy import ZCDPAccountant, gaussian_sigma


def max_distance_in_box(theta_ref, bounds):
    """max over theta in the box of ||theta - theta_ref|| (attained at a corner)."""
    bounds = np.asarray(bounds, dtype=float)
    far = np.maximum(np.abs(bounds[:, 0] - theta_ref), np.abs(bounds[:, 1] - theta_ref))
    return float(np.linalg.norm(far))


class Site:
    """One data holder.

    Parameters
    ----------
    name : str
    X, y : raw features (n, p) and labels in {0, 1}. Never leave the site.
    model : likelihood model with ``preprocess``, ``per_record_loglike`` and ``lipschitz``.
    bounds : public prior box, shape (d, 2). Queries outside it are refused.
    theta_ref : public reference point for difference queries.
    rho_total : this site's total zCDP budget (math.inf for no privacy).
    rho_per_query : budget charged per query (fixed before the run, so composition is valid).
    add_noise : if False the site returns exact values and the noise is assumed to be added once
        to the aggregate by secure aggregation. In this in-process simulation that means a
        *trusted aggregator*: only use it to study the secure-aggregation trust model.
    """

    def __init__(self, name, X, y, model, bounds, theta_ref, rho_total=math.inf,
                 rho_per_query=math.inf, add_noise=True, rng=None):
        self.name = name
        self.model = model
        self._Xt = model.preprocess(X)
        self._y = np.asarray(y, dtype=float)
        if not np.all(np.isin(self._y, (0.0, 1.0))):
            raise ValueError("labels must be 0/1")
        self.bounds = np.asarray(bounds, dtype=float)
        self.theta_ref = np.asarray(theta_ref, dtype=float)
        self.accountant = ZCDPAccountant(rho_total)
        self.rho_per_query = rho_per_query
        self.add_noise = add_noise
        self._rng = np.random.default_rng(rng)
        # Sensitivity of a difference query, uniform over the box (gives homoscedastic noise).
        self.sensitivity = model.lipschitz * max_distance_in_box(self.theta_ref, self.bounds)
        self.sigma = gaussian_sigma(self.sensitivity, rho_per_query)

    @property
    def n_records(self):
        return len(self._y)

    def _exact(self, theta):
        th = np.atleast_2d(theta)
        diff = (self.model.per_record_loglike(self._Xt, self._y, th)
                - self.model.per_record_loglike(self._Xt, self._y, self.theta_ref[None, :]))
        return float(diff.sum())

    def answer(self, theta):
        """Answer one query: sum_i [l_i(theta) - l_i(theta_ref)] (+ Gaussian noise)."""
        theta = np.asarray(theta, dtype=float)
        if theta.shape != self.theta_ref.shape:
            raise ValueError("theta has the wrong shape")
        if np.any(theta < self.bounds[:, 0]) or np.any(theta > self.bounds[:, 1]):
            raise ValueError("query outside the public prior box is refused")
        self.accountant.charge(0.0 if math.isinf(self.rho_per_query) else self.rho_per_query)
        value = self._exact(theta)
        if self.add_noise and self.sigma > 0:
            value += self.sigma * self._rng.normal()
        return value
