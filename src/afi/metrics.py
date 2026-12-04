"""Compare an approximate posterior sample with a reference sample."""
import numpy as np


def weighted_moments(X, w=None):
    X = np.atleast_2d(X)
    w = np.ones(len(X)) if w is None else np.asarray(w, dtype=float)
    w = w / w.sum()
    mu = w @ X
    d = X - mu
    return mu, (d * w[:, None]).T @ d


def compare(ref, approx, approx_weights=None):
    """Moment-based comparison.

    mahalanobis : ||mu_a - mu_r|| in the metric of the reference covariance (units of posterior sd).
    sd_ratio    : per-parameter sd_a / sd_r.
    kl_gauss    : KL(N_r || N_a) between moment-matched Gaussians. It is only a Gaussian
                  approximation and misses non-Gaussian shape differences.
    """
    mr, Cr = weighted_moments(ref)
    ma, Ca = weighted_moments(approx, approx_weights)
    d = ma - mr
    maha = float(np.sqrt(d @ np.linalg.solve(Cr, d)))
    k = len(mr)
    Ca_inv = np.linalg.inv(Ca)
    kl = 0.5 * (np.trace(Ca_inv @ Cr) + d @ Ca_inv @ d - k
                + np.linalg.slogdet(Ca)[1] - np.linalg.slogdet(Cr)[1])
    return dict(mahalanobis=maha, sd_ratio=(np.sqrt(np.diag(Ca) / np.diag(Cr))).tolist(),
                kl_gauss=float(kl), mean_ref=mr.tolist(), mean_approx=ma.tolist())
