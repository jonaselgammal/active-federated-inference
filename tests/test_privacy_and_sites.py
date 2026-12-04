import math

import numpy as np
import pytest

from afi.data import synthetic_logistic
from afi.models import LogisticRegression
from afi.privacy import BudgetExhausted, ZCDPAccountant, eps_to_rho, gaussian_sigma, rho_to_eps
from afi.server import FederatedLogLike, build_sites

BOUNDS = np.array([[-3.0, 3.0], [-3.0, 3.0]])
THETA_REF = np.zeros(2)


@pytest.mark.parametrize("eps", [0.1, 1.0, 3.0, 10.0, 100.0])
@pytest.mark.parametrize("delta", [1e-5, 1e-8])
def test_eps_rho_roundtrip(eps, delta):
    assert rho_to_eps(eps_to_rho(eps, delta), delta) == pytest.approx(eps, rel=1e-12)


def test_gaussian_sigma_definition():
    # rho = Delta^2 / (2 sigma^2)
    s = gaussian_sigma(2.0, 0.5)
    assert 2.0**2 / (2 * s**2) == pytest.approx(0.5)


def test_accountant_refuses_overspend():
    acc = ZCDPAccountant(1.0)
    for _ in range(4):
        acc.charge(0.25)
    with pytest.raises(BudgetExhausted):
        acc.charge(1e-6)
    assert acc.n_queries == 4


def test_feature_clipping_and_lipschitz_bound():
    rng = np.random.default_rng(0)
    m = LogisticRegression(n_features=3, feature_norm_bound=2.5)
    X = rng.normal(scale=3, size=(2000, 3))
    Xt = m.preprocess(X)
    assert np.all(np.linalg.norm(Xt, axis=1) <= m.R + 1e-12)
    y = rng.integers(0, 2, size=2000)
    for _ in range(50):
        a, b = rng.normal(scale=3, size=(2, 4))
        d = np.abs(m.per_record_loglike(Xt, y, a) - m.per_record_loglike(Xt, y, b))
        assert d.max() <= m.lipschitz * np.linalg.norm(a - b) + 1e-12


def _setup(eps, noise, n=3000, K=4, max_queries=50, seed=1):
    parts = synthetic_logistic(n, K, [-0.5, 1.0], rng=seed)
    model = LogisticRegression(1, feature_norm_bound=3.0)
    sites, rng = build_sites(parts, model, BOUNDS, THETA_REF, eps=eps, max_queries=max_queries,
                             noise=noise, seed=seed)
    return parts, model, sites, FederatedLogLike(sites, noise=noise, rng=rng)


def test_noise_free_federated_sum_equals_pooled():
    parts, model, _, f = _setup(math.inf, "local")
    Xt = np.concatenate([model.preprocess(X) for X, _ in parts])
    y = np.concatenate([yk for _, yk in parts])
    th = np.array([0.3, -1.2])
    pooled = model.loglike(Xt, y, th)[0] - model.loglike(Xt, y, THETA_REF)[0]
    assert f(th) == pytest.approx(pooled, rel=1e-12)
    assert f.noise_sd == 0.0


@pytest.mark.parametrize("noise", ["local", "central"])
def test_noise_variance_and_budget(noise):
    eps, Q, K = 3.0, 400, 4
    parts, model, sites, f = _setup(eps, noise, K=K, max_queries=Q)
    th = np.array([0.3, -1.2])
    exact = sum(s._exact(th) for s in sites)
    vals = np.array([f(th) for _ in range(Q)])
    # Expected sd: per-site sigma = R * max||theta - ref|| / sqrt(2 rho/Q); local -> sqrt(K) times it.
    sigma = 3.0 * math.hypot(3, 3) / math.sqrt(2 * eps_to_rho(eps, 1e-5) / Q)
    expect = sigma * (math.sqrt(K) if noise == "local" else 1.0)
    assert f.noise_sd == pytest.approx(expect, rel=1e-12)
    # 400 draws: sample sd within ~5 standard errors (se of sd ~ sd/sqrt(2n) = 3.5%)
    assert np.std(vals, ddof=1) == pytest.approx(expect, rel=0.18)
    assert abs(vals.mean() - exact) < 5 * expect / math.sqrt(Q)
    rho_spent, eps_spent = f.privacy_spent(1e-5)
    assert eps_spent == pytest.approx(eps, rel=1e-9)
    with pytest.raises(BudgetExhausted):
        f(th)


def test_site_refuses_out_of_box_query():
    _, _, _, f = _setup(math.inf, "local")
    with pytest.raises(ValueError):
        f(np.array([0.0, 3.5]))
