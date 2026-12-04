"""Attack demo: what a curious server learns from a small site's likelihood answers, with and
without DP noise. Writes runs/attack/{results.json, attack_demo.png}.

Site: 40 patients, 4 binary covariates, logistic regression, theta_ref = 0, box [-3, 3]^5, R = 3.
For each eps (per protocol run, delta = 1e-5) and each of `--trials` fresh datasets:
  1. snapshot     : 60 random queries in one run -> estimate the full covariate table.
  2. differencing : 20 identical queries in a run before and a run after one new patient joins
                    -> estimate the new patient's covariates and label.
  3. label test   : strongest adversary (knows everyone else and the new patient's covariates)
                    -> guess the label from 20 queries; compared with the zCDP bound.

  python scripts/attack_demo.py --trials 300
"""
import argparse
import json
import math
import os
import time

import numpy as np

from afi import attacks
from afi.data import synthetic_binary_logistic
from afi.models import LogisticRegression
from afi.privacy import eps_to_rho
from afi.server import build_sites

P_FEAT = 4
PROBS = [0.5, 0.3, 0.6, 0.2]
THETA_TRUE = [-0.5, 1.0, -1.0, 0.5, 0.8]
N_SITE = 40
M_SNAP, M_DIFF, M_LABEL = 60, 20, 20
DELTA = 1e-5


def run_eps(eps, trials, model, bounds, ref, seed):
    rng = np.random.default_rng(seed)
    pats = attacks.binary_patterns(P_FEAT)

    def site(X, y, M):
        return build_sites([(X, y)], model, bounds, ref, eps=eps, delta=DELTA, max_queries=M,
                           seed=int(rng.integers(1 << 31)))[0][0]

    snap_exact, snap_overlap, diff_label, diff_x, lab_ok, lab_pred = [], [], [], [], [], []
    sigma = {}
    for _ in range(trials):
        X, y = synthetic_binary_logistic(N_SITE + 1, THETA_TRUE, PROBS, rng)
        X0, y0, x_new, y_new = X[:-1], y[:-1], X[-1], int(y[-1])

        # 1. snapshot of the site before the new patient
        s = site(X0, y0, M_SNAP)
        sigma["snapshot"] = s.sigma
        th = attacks.random_box_queries(bounds, M_SNAP, rng)
        counts, _, _ = attacks.snapshot_attack([s.answer(t) for t in th], th, model, pats, ref)
        true = attacks.true_pattern_counts(X0, pats)
        snap_exact.append(bool(np.all(counts == true)))
        # multiset overlap |A n B| / |A u B| of reconstructed vs true patient covariate rows (1 = exact)
        snap_overlap.append(float(np.minimum(counts, true).sum() / np.maximum(counts, true).sum()))

        # 2. differencing: run before and run after the new patient, same queries
        before, after = site(X0, y0, M_DIFF), site(X, y, M_DIFF)
        sigma["differencing"] = before.sigma
        th = attacks.random_box_queries(bounds, M_DIFF, rng)
        delta = np.array([after.answer(t) - before.answer(t) for t in th])
        _, y_hat, x_hat = attacks.differencing_attack(delta, th, ref, n_starts=5, rng=rng)
        diff_label.append(y_hat == y_new)
        diff_x.append(bool(np.all(np.clip(np.rint(x_hat), 0, 1) == x_new)))

        # 3. strongest adversary: knows X0, y0 and x_new, tests y_new
        xt = model.preprocess(x_new[None])[0]
        th = attacks.label_test_queries(xt, bounds, ref, M_LABEL)
        exact = {lab: build_sites([(X, np.append(y0, lab))], model, bounds, ref)[0][0] for lab in (0, 1)}
        mu = {lab: np.array([exact[lab].answer(t) for t in th]) for lab in (0, 1)}
        s = site(X, y, M_LABEL)
        sigma["label"] = s.sigma
        ans = [s.answer(t) for t in th]
        lab_ok.append(attacks.label_test(ans, mu[1], mu[0]) == y_new)
        lab_pred.append(attacks.label_test_accuracy_predicted(mu[1], mu[0], s.sigma) if s.sigma > 0 else 1.0)

    rho = eps_to_rho(eps, DELTA)
    return dict(eps=eps, rho=rho, trials=trials, noise_sd=sigma,
                snapshot_table_exact=float(np.mean(snap_exact)),
                snapshot_overlap=float(np.mean(snap_overlap)),
                diff_label_correct=float(np.mean(diff_label)),
                diff_covariates_exact=float(np.mean(diff_x)),
                label_test_accuracy=float(np.mean(lab_ok)),
                label_test_accuracy_predicted=float(np.mean(lab_pred)),
                label_accuracy_dp_bound=attacks.label_accuracy_bound(rho))


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [math.log10(r["eps"]) if math.isfinite(r["eps"]) else 6.5 for r in res]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
    ax[0].plot(xs, [r["snapshot_table_exact"] for r in res], "o-", label="whole table exact")
    ax[0].plot(xs, [r["snapshot_overlap"] for r in res], "s--",
               label="overlap of reconstructed and true rows")
    ax[0].set_title(f"1. One run, {M_SNAP} queries:\nreconstruct the site's covariate table")
    ax[1].plot(xs, [r["diff_label_correct"] for r in res], "o-", label="label correct")
    ax[1].plot(xs, [r["diff_covariates_exact"] for r in res], "s--", label="all 4 covariates exact")
    ax[1].axhline(0.5, color="grey", lw=0.8, ls=":")
    ax[1].set_title(f"2. Two runs, {M_DIFF} queries each:\nnew patient's record by differencing")
    ax[2].plot(xs, [r["label_test_accuracy"] for r in res], "o", label="attack, empirical")
    ax[2].plot(xs, [r["label_test_accuracy_predicted"] for r in res], "-", label="attack, predicted Φ(μ/2)")
    ax[2].plot(xs, [r["label_accuracy_dp_bound"] for r in res], "k--", label="DP bound Φ(√(ρ/2)), any attack")
    ax[2].axhline(0.5, color="grey", lw=0.8, ls=":")
    ax[2].set_title(f"3. Strongest adversary, {M_LABEL} queries:\nguess one patient's label")
    ticks = [-1, 0, 1, 2, 3, 4, 5, 6.5]
    for a in ax:
        a.set_xticks(ticks, ["0.1", "1", "10", "100", "1e3", "1e4", "1e5", "no DP"])
        a.set_xlabel("ε per protocol run (δ = 1e-5)")
        a.set_ylim(-0.03, 1.03)
        a.legend(fontsize=8, loc="center left")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("attack success rate")
    fig.suptitle(f"Curious-server attacks on a {N_SITE}-patient site answering log-likelihood "
                 "queries (4 binary covariates, logistic regression)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--eps", type=float, nargs="+",
                    default=[0.1, 1, 3, 10, 30, 100, 300, 1e3, 1e4, 1e5, math.inf])
    ap.add_argument("--out", default="runs/attack")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = LogisticRegression(P_FEAT, feature_norm_bound=3.0)
    bounds = np.array([[-3.0, 3.0]] * (P_FEAT + 1))
    ref = np.zeros(P_FEAT + 1)
    res = []
    t0 = time.time()
    for i, eps in enumerate(a.eps):
        r = run_eps(eps, a.trials, model, bounds, ref, seed=a.seed * 1000 + i)
        res.append(r)
        print(f"eps={eps:<8g} sigma={r['noise_sd']['snapshot']:<8.3g} "
              f"table_exact={r['snapshot_table_exact']:.2f} overlap={r['snapshot_overlap']:.2f} "
              f"diff_label={r['diff_label_correct']:.2f} diff_x={r['diff_covariates_exact']:.2f} "
              f"label_acc={r['label_test_accuracy']:.3f} pred={r['label_test_accuracy_predicted']:.3f} "
              f"bound={r['label_accuracy_dp_bound']:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: None if isinstance(o, float) and math.isinf(o) else o)
    plot(res, os.path.join(a.out, "attack_demo.png"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
