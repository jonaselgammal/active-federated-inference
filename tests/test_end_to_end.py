"""Non-private end-to-end check: federated GPry vs pooled NUTS (slow, ~40 s)."""
import math

import numpy as np
import pytest

from afi.data import synthetic_logistic
from afi.ground_truth import pooled_logistic_posterior
from afi.inference import run_gpry
from afi.metrics import compare
from afi.models import LogisticRegression
from afi.server import FederatedLogLike, build_sites


@pytest.mark.slow
def test_nonprivate_matches_pooled_posterior():
    bounds = np.array([[-3.0, 3.0]] * 2)
    parts = synthetic_logistic(2000, 4, [-0.5, 1.0], rng=0, site_shift=0.5)
    model = LogisticRegression(1, feature_norm_bound=3.0)
    ref, info = pooled_logistic_posterior(model, parts, bounds, num_samples=2000, seed=0)
    assert max(info["r_hat"]) < 1.01
    sites, rng = build_sites(parts, model, bounds, np.zeros(2), eps=math.inf, seed=0)
    fed = FederatedLogLike(sites, rng=rng)
    _, X, w = run_gpry(fed, bounds, max_queries=60, seed=0, verbose=0)
    res = compare(ref, X, w)
    assert len(fed.history) <= 60
    assert res["mahalanobis"] < 0.2
    assert all(0.8 < r < 1.25 for r in res["sd_ratio"])
