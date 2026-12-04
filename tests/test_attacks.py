import math

import numpy as np
import pytest

from afi import attacks
from afi.data import synthetic_binary_logistic
from afi.models import LogisticRegression
from afi.privacy import eps_to_rho
from afi.server import build_sites

P_FEAT = 4
PROBS = [0.5, 0.3, 0.6, 0.2]
THETA_TRUE = [-0.5, 1.0, -1.0, 0.5, 0.8]
BOUNDS = np.array([[-3.0, 3.0]] * (P_FEAT + 1))
REF = np.zeros(P_FEAT + 1)
MODEL = LogisticRegression(P_FEAT, feature_norm_bound=3.0)


def _site(X, y, eps, M, seed):
    return build_sites([(X, y)], MODEL, BOUNDS, REF, eps=eps, max_queries=M, seed=seed)[0][0]


@pytest.mark.parametrize("seed", range(5))
def test_snapshot_attack_recovers_table_without_dp(seed):
    rng = np.random.default_rng(seed)
    X, y = synthetic_binary_logistic(40, THETA_TRUE, PROBS, rng)
    site = _site(X, y, math.inf, None, seed)
    pats = attacks.binary_patterns(P_FEAT)
    thetas = attacks.random_box_queries(BOUNDS, 60, rng)
    ans = [site.answer(t) for t in thetas]
    counts, b, _ = attacks.snapshot_attack(ans, thetas, MODEL, pats, REF)
    np.testing.assert_array_equal(counts, attacks.true_pattern_counts(X, pats))
    Xt = MODEL.preprocess(X)
    np.testing.assert_allclose(b, Xt[y == 0].sum(0), atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_differencing_attack_recovers_new_record_without_dp(seed):
    rng = np.random.default_rng(seed)
    X, y = synthetic_binary_logistic(41, THETA_TRUE, PROBS, rng)
    before = _site(X[:-1], y[:-1], math.inf, None, seed)
    after = _site(X, y, math.inf, None, seed + 100)
    thetas = attacks.random_box_queries(BOUNDS, 20, rng)
    delta = np.array([after.answer(t) - before.answer(t) for t in thetas])
    _, y_hat, x_hat = attacks.differencing_attack(delta, thetas, REF, rng=seed)
    assert y_hat == y[-1]
    np.testing.assert_allclose(x_hat, X[-1], atol=1e-6)


def test_label_test_matches_prediction_and_respects_dp_bound():
    """Empirical accuracy of the strongest label attack = predicted Phi(mu/2) <= DP bound."""
    eps, M, trials = 30.0, 20, 3000
    rng = np.random.default_rng(0)
    X, y = synthetic_binary_logistic(40, THETA_TRUE, PROBS, rng)
    x_new = np.array([1.0, 0.0, 1.0, 1.0])
    xt = MODEL.preprocess(x_new[None])[0]
    thetas = attacks.label_test_queries(xt, BOUNDS, REF, M)
    sites = {lab: _site(np.vstack([X, x_new]), np.append(y, lab), math.inf, None, 0) for lab in (0, 1)}
    mu = {lab: np.array([sites[lab].answer(t) for t in thetas]) for lab in (0, 1)}
    correct = 0
    for k in range(trials):
        lab = int(rng.integers(2))
        s = _site(np.vstack([X, x_new]), np.append(y, lab), eps, M, 1000 + k)
        ans = [s.answer(t) for t in thetas]
        correct += attacks.label_test(ans, mu[1], mu[0]) == lab
    sigma = s.sigma
    pred = attacks.label_test_accuracy_predicted(mu[1], mu[0], sigma)
    bound = attacks.label_accuracy_bound(eps_to_rho(eps, 1e-5))
    acc = correct / trials
    se = math.sqrt(pred * (1 - pred) / trials)
    assert abs(acc - pred) < 4 * se
    assert pred <= bound + 1e-12
    assert 0.6 < pred < 0.95  # the test is informative at this eps
