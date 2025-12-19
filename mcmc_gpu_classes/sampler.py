"""NumPyro sampler wrapper for the class-based GPU MCMC project."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import jax.random as random

from .parameters import INIT_KEYS_ORDER
from .posterior import Posterior

__all__ = ["NumpyroSampler"]


@dataclass
class NumpyroSampler:
    posterior: Posterior
    num_warmup: int = 2000
    num_samples: int = 8000
    num_chains: int = 4

    def _build_model(self, data_local):
        posterior = self.posterior

        def model(data):
            dim = len(INIT_KEYS_ORDER)
            loc = jnp.zeros(dim)
            cov = jnp.eye(dim)
            base_dist = dist.MultivariateNormal(loc=loc, covariance_matrix=cov)
            theta = numpyro.sample("theta", base_dist)
            base_lp = base_dist.log_prob(theta)
            target_lp = posterior.logprob(theta, data)
            numpyro.factor("logprob_correction", target_lp - base_lp)

        return model

    def run(self, data, init_params: Optional[dict] = None, rng_key=None):
        if rng_key is None:
            rng_key = random.PRNGKey(2025)
        nuts_kernel = NUTS(self._build_model(data), dense_mass=False, target_accept_prob=0.9, max_tree_depth=6)
        num_chains = max(self.num_chains, 1)
        if num_chains == 1:
            chain_method = "sequential"
        else:
            n_devices = jax.local_device_count()
            chain_method = "parallel" if n_devices >= num_chains else "vectorized"
            if chain_method == "vectorized":
                print(
                    f"[warn] 只有 {n_devices} 个 XLA 设备，但请求 {num_chains} 条链，将使用 chain_method='vectorized' 在单设备上并行。"
                )
        mcmc = MCMC(
            nuts_kernel,
            num_warmup=max(self.num_warmup, 1),
            num_samples=max(self.num_samples, 1),
            num_chains=num_chains,
            chain_method=chain_method,
            progress_bar=True,
        )
        mcmc.run(rng_key, data, init_params=init_params)
        return mcmc

