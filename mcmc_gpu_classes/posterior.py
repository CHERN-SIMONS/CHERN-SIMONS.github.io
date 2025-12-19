"""Posterior assembly built from Prior + Likelihood classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import jax
import jax.numpy as jnp
import numpy as np

from .model import ForwardModel, LogLikelihood
from .parameters import INIT_KEYS_ORDER, IDX
from .prior import Prior
from .utils import load_init_center_from_json

__all__ = ["Posterior"]


@dataclass
class Posterior:
    prior: Prior
    forward_model: ForwardModel

    def __post_init__(self):
        self.loglike = LogLikelihood(self.forward_model)

    @jax.jit
    def logprob(self, theta, data):
        theta_j = jnp.asarray(theta, dtype=jnp.float64)
        lp = self.prior.logprior(theta_j)

        def _compute(th):
            return self.loglike(th, data)

        def _zero(th):
            return jnp.array(0.0, dtype=jnp.float64)

        ll = jax.lax.cond(jnp.isfinite(lp), _compute, _zero, theta_j)
        total = lp + ll
        finite = jnp.isfinite(lp) & jnp.isfinite(ll)
        return jnp.where(finite, total, -1e12)

    def logprob_batch(self, thetas, data):
        thetas = jnp.asarray(thetas, dtype=jnp.float64)
        if thetas.ndim == 1:
            return self.logprob(thetas, data)
        if thetas.ndim == 2:
            return jax.vmap(lambda th: self.logprob(th, data))(thetas)
        raise ValueError(f"logprob_batch: 不支持的 theta 形状 {thetas.shape}")

    def draw_init(
        self,
        nw: int,
        *,
        center=None,
        scale_mult: float = 1.0,
        rng: np.random.Generator | None = None,
        max_tries: int = 4000,
        batch: int = 256,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(2025)
        x0_default = np.array(
            [
                3.9923455478088044,
                7.97619238682685,
                -1.0497566453300,
                -0.530165006118091,
                0.077560138677869,
                0.21635720966661443,
                -0.5052623276529554,
                16.0,
                2018.3818,
                0.88,
                133.5770053287167,
                65.56563150907185,
                226.655846394187,
                -0.505262327652955,
                0.69,
                np.log(13.0),
            ],
            dtype=np.float64,
        )
        x0 = np.array(center if center is not None else x0_default, dtype=np.float64)
        base_scales = np.array(
            [
                0.02,
                0.02,
                0.04,
                0.04,
                0.01,
                0.01,
                0.08,
                0.1,
                0.005,
                0.005,
                0.5,
                0.4,
                0.4,
                0.1,
                0.005,
                0.005,
            ],
            dtype=np.float64,
        )
        scales = base_scales * float(scale_mult)
        if self.prior.voff_mode_for_prior == "none":
            scales[INIT_KEYS_ORDER.index("voff_kms")] = 1e-3
        pts_list = []
        tries = 0
        scale_up = 1.0
        while len(pts_list) < nw and tries < max_tries:
            cand = x0 + rng.normal(0.0, scales * scale_up, size=(batch, len(INIT_KEYS_ORDER)))
            cand = np.asarray(self.prior.apply_hard_bounds(cand), dtype=np.float64)
            if self.prior.voff_mode_for_prior == "none":
                j = INIT_KEYS_ORDER.index("voff_kms")
                cand[:, j] = rng.normal(0.0, scales[j], size=(batch,))
            mask = []
            for row in cand:
                lp = float(self.prior.logprior(row))
                mask.append(np.isfinite(lp))
            good = cand[np.asarray(mask, dtype=bool)]
            if good.size > 0:
                pts_list.append(good)
            if good.shape[0] < batch * 0.05:
                scale_up *= 1.25
            tries += batch
        if len(pts_list) == 0:
            raise RuntimeError("未能采到任何满足先验的初始化点，请放宽 scales 或先验边界。")
        pts = np.vstack(pts_list)[:nw].astype(np.float64, copy=False)
        pts += 1e-12 * rng.standard_normal(pts.shape)
        return pts

    def load_center(self, path: str):
        return load_init_center_from_json(path, INIT_KEYS_ORDER)

