"""End-to-end run on synthetic federated logistic regression.

Pooled NUTS posterior (reference) vs GPry driven by federated log-likelihood-difference queries.
Saves samples, the query log and a corner plot of all parameters to runs/<tag>/.

  python scripts/run_synthetic.py --n-total 2000 --sites 4 --eps inf --max-queries 60
"""
import argparse
import json
import math
import os
import time

import numpy as np

from afi.data import synthetic_logistic
from afi.ground_truth import pooled_logistic_posterior
from afi.inference import run_gpry
from afi.metrics import compare
from afi.models import LogisticRegression
from afi.privacy import eps_to_rho
from afi.server import FederatedLogLike, build_sites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-total", type=int, default=2000)
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--theta-true", type=float, nargs="+", default=[-0.5, 1.0])
    ap.add_argument("--site-shift", type=float, default=0.5)
    ap.add_argument("--bound", type=float, default=3.0, help="prior box is [-bound, bound]^d")
    ap.add_argument("--feature-norm", type=float, default=3.0)
    ap.add_argument("--eps", type=float, default=math.inf)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--max-queries", type=int, default=60)
    ap.add_argument("--noise", choices=["local", "central"], default="local")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    d = len(a.theta_true)
    tag = f"N{a.n_total}_K{a.sites}_d{d}_eps{a.eps:g}_Q{a.max_queries}_{a.noise}_s{a.seed}"
    out = os.path.join(a.out, tag)
    os.makedirs(out, exist_ok=True)
    bounds = np.array([[-a.bound, a.bound]] * d)
    theta_ref = np.zeros(d)  # public, data-independent reference (DP pilot: not yet implemented)

    parts = synthetic_logistic(a.n_total, a.sites, a.theta_true, rng=a.seed, site_shift=a.site_shift)
    model = LogisticRegression(d - 1, feature_norm_bound=a.feature_norm)

    t0 = time.time()
    ref, ref_info = pooled_logistic_posterior(model, parts, bounds, seed=a.seed)
    t_ref = time.time() - t0

    sites, rng = build_sites(parts, model, bounds, theta_ref, eps=a.eps, delta=a.delta,
                             max_queries=a.max_queries, noise=a.noise, seed=a.seed)
    fed = FederatedLogLike(sites, noise=a.noise, rng=rng)
    t0 = time.time()
    runner, X, w = run_gpry(fed, bounds, a.max_queries, noise_sd=fed.noise_sd, seed=a.seed,
                            converge=math.isinf(a.eps))
    t_gpry = time.time() - t0

    res = compare(ref, X, w)
    rho_spent, eps_spent = fed.privacy_spent(a.delta)
    rho = eps_to_rho(a.eps, a.delta)
    summary = dict(args=vars(a), n_records=fed.n_records, n_queries=len(fed.history),
                   noise_sd_per_query=fed.noise_sd, rho_total=rho, N_rho=fed.n_records * rho,
                   rho_spent=rho_spent, eps_spent=eps_spent,
                   sensitivity_per_site=sites[0].sensitivity, nuts=ref_info,
                   time_nuts_s=t_ref, time_gpry_s=t_gpry, **res)
    with open(os.path.join(out, "result.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    np.save(os.path.join(out, "ref_samples.npy"), ref)
    np.savez(os.path.join(out, "gpry_samples.npz"), X=X, w=w)
    np.savez(os.path.join(out, "queries.npz"), theta=np.array([h[0] for h in fed.history]),
             value=np.array([h[1] for h in fed.history]))

    print(json.dumps({k: summary[k] for k in ("n_records", "n_queries", "noise_sd_per_query",
                                                "eps_spent", "mahalanobis", "sd_ratio", "kl_gauss",
                                                "mean_ref", "mean_approx", "time_gpry_s")},
                     indent=1, default=str))
    print("NUTS r_hat:", ref_info["r_hat"])

    if not a.no_plot:
        import getdist.plots as gdplt
        from getdist import MCSamples
        names = [f"theta{i}" for i in range(d)]
        s_ref = MCSamples(samples=ref, names=names, label="pooled NUTS (reference)")
        s_gp = MCSamples(samples=X, weights=w, names=names, label=f"federated GPry, eps={a.eps:g}")
        g = gdplt.get_subplot_plotter()
        g.triangle_plot([s_ref, s_gp], names, filled=[True, False],
                        contour_colors=["tab:blue", "tab:red"],
                        markers=dict(zip(names, a.theta_true)))
        g.export(os.path.join(out, "corner.png"))
    print("wrote", out)


if __name__ == "__main__":
    main()
