"""Privacy attacks by a curious server on sites that answer log-likelihood-difference queries.

Threat model: the server uses only the protocol interface (one number per query, theta inside
the public box) but chooses the query points to extract information. Public: the model, the
feature schema (here binary features), the clipping bound R, the box and theta_ref.

Logistic-regression identity used throughout (s = 2y - 1, m = x~ . theta, sp = softplus):
    l_i = -sp(-s m)  =  -sp(-m)        if y_i = 1
                     =  -sp(-m) - m    if y_i = 0
so  sum_i l_i(theta) = -sum_j N_j sp(-x~_j . theta) - b . theta,
where N_j = number of records with covariate pattern j and b = sum over y=0 records of x~_i.
Exact answers at enough theta values therefore reveal the full covariate table N_j and the
label statistic b. Labels are revealed only through b.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm


def softplus(u):
    return np.logaddexp(0.0, u)


def binary_patterns(p):
    """All 2^p rows of {0, 1}^p."""
    return ((np.arange(2**p)[:, None] >> np.arange(p)[None, :]) & 1).astype(float)


def random_box_queries(bounds, n, rng):
    bounds = np.asarray(bounds, dtype=float)
    return bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * rng.uniform(size=(n, len(bounds)))


# --- Attack 1: one snapshot of one site -> its whole covariate table ---------------------------

def snapshot_design(model, patterns, thetas, theta_ref):
    """Design matrix of the linear model answer = D @ [N_1..N_P, b_0..b_{d-1}]."""
    Xt = model.preprocess(patterns)
    A = -(softplus(-thetas @ Xt.T) - softplus(-(theta_ref @ Xt.T))[None, :])
    B = -(thetas - theta_ref)
    return np.hstack([A, B])


def snapshot_attack(answers, thetas, model, patterns, theta_ref):
    """Least-squares estimate of the pattern counts N_j (rounded, >= 0) and of b."""
    D = snapshot_design(model, patterns, thetas, theta_ref)
    coef = np.linalg.lstsq(D, np.asarray(answers), rcond=None)[0]
    P = len(patterns)
    counts = np.clip(np.rint(coef[:P]), 0, None).astype(int)
    return counts, coef[P:], coef


def true_pattern_counts(X, patterns):
    return np.array([(np.all(X == p, axis=1)).sum() for p in patterns])


# --- Attack 2: two runs, before and after one new patient -> that patient's record ------------

def differencing_attack(delta_answers, thetas, theta_ref, n_starts=10, rng=None):
    """Fit z = s x~ of the new record from delta = answers_after - answers_before.

    delta(theta) = l_new(theta) - l_new(theta_ref) = -sp(-z . theta) + sp(-z . theta_ref).
    Returns (z, y_hat, x_hat): label from the sign of the intercept component (x~_0 = 1).
    """
    rng = np.random.default_rng(rng)
    delta_answers = np.asarray(delta_answers)
    d = thetas.shape[1]

    def resid(z):
        return -softplus(-thetas @ z) + softplus(-(theta_ref @ z)) - delta_answers

    best = None
    for k in range(n_starts):
        z0 = np.zeros(d) if k == 0 else rng.normal(scale=2.0, size=d)
        r = least_squares(resid, z0)
        if best is None or r.cost < best.cost:
            best = r
    z = best.x
    s = 1.0 if z[0] >= 0 else -1.0
    return z, int(s > 0), z[1:] * s


# --- Attack 3: strongest DP adversary, testing one patient's label ----------------------------

def label_test_queries(x_tilde, bounds, theta_ref, n):
    """Repeat the box corner that maximises |x~ . (theta - theta_ref)|; the label effect is
    exactly x~ . (theta - theta_ref) (see module docstring)."""
    bounds = np.asarray(bounds, dtype=float)
    corner = np.where(x_tilde >= 0, bounds[:, 1], bounds[:, 0])
    return np.repeat(corner[None, :], n, axis=0)


def label_test(answers, mean_if_1, mean_if_0):
    """Gaussian likelihood-ratio test between the two known answer means (equal noise)."""
    a = np.asarray(answers)
    return int(np.sum((a - mean_if_1) ** 2) < np.sum((a - mean_if_0) ** 2))


def label_test_accuracy_predicted(mean_if_1, mean_if_0, sigma):
    """Accuracy of that test with prior 1/2: Phi(||mu1 - mu0|| / (2 sigma))."""
    return float(norm.cdf(np.linalg.norm(np.asarray(mean_if_1) - mean_if_0) / (2 * sigma)))


def label_accuracy_bound(rho):
    """Upper bound on any test's accuracy (prior 1/2) for one record's label under rho-zCDP
    Gaussian queries whose per-query label effect is at most the add/remove sensitivity:
    total signal-to-noise mu <= sqrt(2 rho), best accuracy Phi(mu / 2) = Phi(sqrt(rho / 2))."""
    return float(norm.cdf(np.sqrt(rho / 2))) if np.isfinite(rho) else 1.0
