"""Per-record likelihood models with a public Lipschitz bound (needed for DP sensitivity)."""
import numpy as np


class LogisticRegression:
    """Logistic regression, y in {0, 1}, theta = (intercept, w_1, ..., w_p).

    Each record's augmented feature vector x~ = (1, x) is clipped to L2 norm <= R
    (``feature_norm_bound``) by shrinking x. Clipping each record separately, with a public R,
    is data-independent, so it is compatible with DP.

    Per-record log-likelihood: l_i(theta) = -log(1 + exp(-s_i x~_i . theta)), s_i = 2 y_i - 1.
    |d l_i / d theta| = sigmoid(-s_i m_i) ||x~_i|| <= R, so for any theta, theta':
        |l_i(theta) - l_i(theta')| <= R ||theta - theta'||.
    """

    def __init__(self, n_features, feature_norm_bound):
        if feature_norm_bound <= 1:
            raise ValueError("feature_norm_bound must exceed 1 (the intercept term has norm 1)")
        self.n_features = n_features
        self.R = float(feature_norm_bound)

    @property
    def dim(self):
        return self.n_features + 1

    @property
    def lipschitz(self):
        """Per-record Lipschitz constant of l_i(theta) in theta (L2)."""
        return self.R

    def preprocess(self, X):
        """Return augmented, clipped features x~ = (1, c x) with ||x~|| <= R."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {X.shape[1]}")
        xmax = np.sqrt(self.R**2 - 1.0)
        norms = np.linalg.norm(X, axis=1)
        scale = np.minimum(1.0, xmax / np.maximum(norms, 1e-300))
        return np.column_stack([np.ones(len(X)), X * scale[:, None]])

    def per_record_loglike(self, Xt, y, thetas):
        """Return array (n_theta, n_records). ``Xt`` must already be preprocessed."""
        thetas = np.atleast_2d(thetas)
        s = 2.0 * np.asarray(y, dtype=float) - 1.0
        m = (thetas @ Xt.T) * s[None, :]
        return -np.logaddexp(0.0, -m)

    def loglike(self, Xt, y, thetas):
        """Total log-likelihood, shape (n_theta,)."""
        return self.per_record_loglike(Xt, y, thetas).sum(axis=1)
