"""Zero-concentrated DP (zCDP) accounting for the Gaussian mechanism.

Conventions
-----------
* Adjacency: add/remove one record at one site.
* Gaussian mechanism: releasing ``f(D) + N(0, sigma^2)`` for a scalar query with L2 sensitivity
  ``Delta`` is ``rho``-zCDP with ``rho = Delta^2 / (2 sigma^2)`` (Bun & Steinke 2016, Prop. 1.6).
* Composition: zCDP parameters add. Per-query budgets are fixed before the run starts, so this
  holds for adaptively chosen queries.
* Conversion to (eps, delta)-DP: ``eps = rho + 2 sqrt(rho ln(1/delta))`` (Bun & Steinke 2016,
  Prop. 1.3). This is a valid but loose conversion; tighter ones exist.
"""
import math


class BudgetExhausted(RuntimeError):
    """Raised when a query would exceed the remaining zCDP budget."""


def rho_to_eps(rho, delta):
    """(eps, delta)-DP implied by rho-zCDP."""
    if math.isinf(rho):
        return math.inf
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def eps_to_rho(eps, delta):
    """Largest rho whose Bun-Steinke conversion gives at most ``eps`` at this ``delta``."""
    if math.isinf(eps):
        return math.inf
    if eps <= 0:
        raise ValueError("eps must be positive")
    L = math.log(1.0 / delta)
    s = -math.sqrt(L) + math.sqrt(L + eps)  # s = sqrt(rho) solves s^2 + 2 s sqrt(L) - eps = 0
    return s * s


def gaussian_sigma(sensitivity, rho):
    """Noise sd so that a query with this L2 sensitivity is rho-zCDP."""
    if math.isinf(rho):
        return 0.0
    if rho <= 0:
        raise ValueError("rho must be positive")
    return sensitivity / math.sqrt(2.0 * rho)


class ZCDPAccountant:
    """Tracks the zCDP budget spent by one data holder. Refuses to overspend."""

    def __init__(self, rho_total):
        if not rho_total > 0:
            raise ValueError("rho_total must be positive (use math.inf for no privacy)")
        self.rho_total = rho_total
        self.rho_spent = 0.0
        self.n_queries = 0

    @property
    def rho_remaining(self):
        return self.rho_total - self.rho_spent

    def charge(self, rho):
        if rho < 0:
            raise ValueError("rho must be non-negative")
        if self.rho_spent + rho > self.rho_total * (1 + 1e-12):
            raise BudgetExhausted(
                f"query needs rho={rho:.3g} but only {self.rho_remaining:.3g} of "
                f"{self.rho_total:.3g} remains after {self.n_queries} queries"
            )
        self.rho_spent += rho
        self.n_queries += 1
