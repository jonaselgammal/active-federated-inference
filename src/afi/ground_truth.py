"""Pooled-data reference posterior (what a centralised analysis would get), via NumPyro NUTS.

Only for benchmarking: it needs all data in one place, which the federated protocol avoids.
Prior: uniform on the same box GPry uses.
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


def pooled_logistic_posterior(model, partitions, bounds, num_samples=4000, num_warmup=1000,
                              num_chains=4, seed=0):
    """Return (samples (n, d), info dict) from the pooled logistic posterior."""
    Xt = np.concatenate([model.preprocess(X) for X, _ in partitions])
    y = np.concatenate([yk for _, yk in partitions])
    s = jnp.asarray(2 * y - 1)
    Xt = jnp.asarray(Xt)
    lo, hi = jnp.asarray(np.asarray(bounds)[:, 0]), jnp.asarray(np.asarray(bounds)[:, 1])

    def numpyro_model():
        theta = numpyro.sample("theta", dist.Uniform(lo, hi).to_event(1))
        numpyro.factor("loglike", -jnp.logaddexp(0.0, -(Xt @ theta) * s).sum())

    numpyro.set_host_device_count(num_chains)
    mcmc = MCMC(NUTS(numpyro_model), num_warmup=num_warmup, num_samples=num_samples,
                num_chains=num_chains, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed))
    samples = np.asarray(mcmc.get_samples()["theta"])
    summ = numpyro.diagnostics.summary(mcmc.get_samples(group_by_chain=True)["theta"])
    info = dict(r_hat=np.asarray(summ["Param:0"]["r_hat"]).tolist(),
                n_eff=np.asarray(summ["Param:0"]["n_eff"]).tolist())
    return samples, info
