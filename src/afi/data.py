"""Synthetic federated datasets."""
import numpy as np


def synthetic_logistic(n_total, n_sites, theta_true, rng=None, site_shift=0.0):
    """Logistic-regression data split over ``n_sites`` sites.

    Features are standard normal; site k's features are shifted by ``site_shift * (k - mean)``
    to give covariate heterogeneity across sites (0 = iid split).
    Returns a list of (X, y) with y in {0, 1}.
    """
    rng = np.random.default_rng(rng)
    theta_true = np.asarray(theta_true, dtype=float)
    p = len(theta_true) - 1
    sizes = np.full(n_sites, n_total // n_sites)
    sizes[: n_total % n_sites] += 1
    out = []
    for k, n in enumerate(sizes):
        X = rng.normal(size=(n, p)) + site_shift * (k - (n_sites - 1) / 2)
        logits = theta_true[0] + X @ theta_true[1:]
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logits))).astype(float)
        out.append((X, y))
    return out


def synthetic_binary_logistic(n, theta_true, probs, rng=None):
    """One site's data with binary (0/1) features, as in clinical yes/no covariates.

    Feature j is 1 with probability ``probs[j]``; y follows logistic regression with ``theta_true``.
    """
    rng = np.random.default_rng(rng)
    theta_true = np.asarray(theta_true, dtype=float)
    X = (rng.uniform(size=(n, len(probs))) < np.asarray(probs)).astype(float)
    logits = theta_true[0] + X @ theta_true[1:]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logits))).astype(float)
    return X, y
