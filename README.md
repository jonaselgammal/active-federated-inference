# active-federated-inference

Federated Bayesian posterior inference for low-dimensional models. Data-holding sites (e.g.
hospitals) never share records. They answer only scalar **log-likelihood-difference queries**,
`sum_i [l_i(theta) - l_i(theta_ref)]` at parameter points `theta` chosen by a server.
Optionally the answers carry differential-privacy noise. The server fits a Gaussian-process
surrogate of the summed log-likelihood with batch active learning
([GPry](https://github.com/jonaselgammal/GPry)) and samples the posterior from the surrogate.

Status: **research prototype, in-process simulation only.** Networking (e.g. Flower + mTLS) and
secure aggregation are not implemented.

Without DP, 60 federated queries over 4 simulated sites (2,000 records, 2-parameter logistic
regression) reproduce the pooled-data NUTS posterior (mean shift < 0.1 posterior sd, sd ratios
0.95–1.0):

![federated GPry vs pooled NUTS](docs/nonprivate_vs_nuts.png)

## What is (and is not) claimed
- This builds on existing work: GP-surrogate federated posteriors (de Souza et al., AISTATS 2022)
  and GP inference with noisy log-likelihoods (Järvenpää et al. 2021; Acerbi 2020). Its focus is
  engineering plus privacy accounting. It is not a new inference method.
- **DP is a utility–privacy trade-off, not a free feature.** With difference queries the DP
  noise relative to the posterior width shrinks like `1/sqrt(N * rho)`. In a 2-parameter toy, the
  posterior is recovered reliably only once `N * rho >~ 1e4` (e.g. N ~ 5e4 records at eps = 3).
  Small clinical datasets (~10^3 records) need eps of order 30.

## Privacy model
- Unit: add/remove one record at one site. Gaussian mechanism, zCDP accounting, converted to
  (eps, delta) with Bun & Steinke (2016), Prop. 1.3.
- Each site enforces its own budget. It computes the sensitivity itself as
  `R * max_{theta in box} ||theta - theta_ref||` (for logistic regression with clipped features
  `||x~|| <= R`). It charges an equal, pre-set `rho / max_queries` per query and refuses
  queries outside the public prior box and queries beyond its budget.
- `noise="local"`: every site adds its own noise. No trust in the server is needed, and the
  aggregate noise variance is `K sigma^2`.
- `noise="central"`: noise is added once to the aggregate. This models secure aggregation; in
  this simulation it is a **trusted** in-process aggregator.

## Why the privacy noise is needed: attack demo
`scripts/attack_demo.py` (`src/afi/attacks.py`) attacks a 40-patient site (4 binary covariates,
logistic regression) as a curious server. The server only uses the protocol interface: one
number per query, θ inside the public box. The demo uses 300 fresh datasets per ε.

For logistic regression, `sum_i l_i(θ) = -sum_j N_j softplus(-x~_j·θ) - b·θ`, where `N_j` counts
the patients with covariate pattern `j` and `b = sum over y=0 patients of x~_i`. So exact answers
reveal the whole covariate table, plus labels through `b`.

| Attack | No DP | ε = 10 | ε = 1 |
|---|---|---|---|
| 1. One run, 60 random queries → whole covariate table exact (least squares over the 16 patterns) | 100% | 0% | 0% |
| 2. Runs before/after one new patient joins, 20 queries each → new patient's label / all covariates | 100% / 100% | 50% / 7% (chance 50% / 6%) | 48% / 7% |
| 3. Strongest adversary (knows everyone else + the new patient's covariates) → label | 100% | 63 ± 3% (predicted 63%, DP bound 81%) | 54 ± 3% (pred. 52%, bound 54%) |

![attack success vs epsilon](docs/attack_demo.png)

Attack 3 is the DP threat model. A Gaussian likelihood-ratio test at the box corner that
maximises the label effect is optimal for this attacker. Its accuracy is `Φ(μ/2)`, and no attack can
exceed `Φ(√(ρ/2))` (derived from the per-query sensitivity; total μ ≤ √(2ρ)). A check with
40,000 independent trials matches the prediction to within 1.5 standard errors, so the noise is
calibrated as claimed.

Read this alongside the utility result: ε = 10 per run still lets a worst-case adversary guess
one patient's label 63–81% of the time, and useful posteriors on ~10³ records need ε ≈ 30.
Also, in attack 2 the existing patients take part in both runs, so their budget composes to 2ε.

```bash
python scripts/attack_demo.py --trials 300   # ~3 min; writes runs/attack/{results.json, attack_demo.png}
```

## Install and run
```bash
conda create -n afi python=3.11 && conda activate afi
pip install -e ".[test]"
pytest -m "not slow"                 # unit tests
pytest -m slow                       # non-private end-to-end vs pooled NUTS
python scripts/run_synthetic.py --n-total 2000 --sites 4 --eps inf --max-queries 60
```
Results go to `runs/<tag>/` (`result.json`, samples, query log, `corner.png`).

## Known limitations (open work)
- **Localisation:** when the posterior is much narrower than the prior box (e.g. N = 50,000
  with a ±3 box), GPry's initial design never lands near the peak and the run fails, with or
  without DP. A pilot stage that finds `theta_ref` and a query box, paid from the privacy
  budget, is the next step. The same box also sets the DP sensitivity.
- Homoscedastic DP noise only: GPry 4.1 cannot take per-point noise arrays (`gpr.py` applies
  Python `max` to an array; fix pending upstream).

## Licence
MIT. GPry is a dependency under LGPL-3.0 with additional conditions (see its `LICENSE`).
