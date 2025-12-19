"""Astrometric covariance helpers wrapped for reuse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg

__all__ = ["AstrometricCovariance", "chol_safe_jax", "gauss_ll_with_chol_jax"]


@jax.jit
def gauss_ll_with_chol_jax(res, L, *, lower=True):
    res = jnp.asarray(res, dtype=jnp.float64)
    if res.ndim == 1:
        res = res[:, None]
    L = jnp.asarray(L, dtype=jnp.float64)
    N = res.shape[0]
    y = jsp_linalg.solve_triangular(L, res, lower=lower)
    quad = jnp.sum(y * y)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
    const = -0.5 * (N * jnp.log(2.0 * jnp.pi) + logdet)
    return const - 0.5 * quad


@jax.jit
def chol_safe_jax(S, base_eps: float = 1e-12):
    S = jnp.asarray(S, dtype=jnp.float64)
    I = jnp.eye(S.shape[0], dtype=jnp.float64)
    S_sym = 0.5 * (S + S.T)
    evals = jnp.linalg.eigvalsh(S_sym)
    e_min = jnp.min(evals)
    jitter = jnp.where(e_min >= base_eps, 0.0, -e_min + base_eps)
    L = jnp.linalg.cholesky(S_sym + jitter * I)
    return L, jitter


@jax.jit
def _build_cov_from_d_jax(
    d_mas,
    sra_mas,
    sde_mas,
    p,
    Lambda_mas=None,
    *,
    kind: str = "exp",
    jitter2_ra: float = 0.0,
    jitter2_de: float = 0.0,
    return_rho: bool = True,
):
    d = jnp.asarray(d_mas, dtype=jnp.float64)
    N = d.shape[0]
    I = jnp.eye(N, dtype=jnp.float64)
    L = jnp.asarray(Lambda_mas if Lambda_mas is not None else 1.0, dtype=jnp.float64)
    L = jnp.maximum(L, 1e-6)
    if kind == "exp":
        K = jnp.exp(-d / L)
    elif kind == "se":
        K = jnp.exp(-(d / L) ** 2)
    else:
        raise ValueError(f"Unknown kernel kind: {kind}")
    p_val = jnp.asarray(p, dtype=jnp.float64)
    rho = (1.0 - p_val) * I + p_val * K
    sra = jnp.asarray(sra_mas, dtype=jnp.float64).reshape(-1, 1)
    sde = jnp.asarray(sde_mas, dtype=jnp.float64).reshape(-1, 1)
    jitter_ra = jnp.asarray(jitter2_ra, dtype=jnp.float64)
    jitter_de = jnp.asarray(jitter2_de, dtype=jnp.float64)
    Sa = (sra @ sra.T) * rho + jitter_ra * I
    Sd = (sde @ sde.T) * rho + jitter_de * I
    if return_rho:
        return Sa, Sd, rho
    return Sa, Sd


@dataclass
class AstrometricCovariance:
    kernel_kind: str = "exp"
    jitter2_ra: float = 0.0
    jitter2_de: float = 0.0

    def build(self, d_mas, sra, sde, p, L, *, return_rho: bool = False):
        return _build_cov_from_d_jax(
            d_mas,
            sra,
            sde,
            p,
            L,
            kind=self.kernel_kind,
            jitter2_ra=self.jitter2_ra,
            jitter2_de=self.jitter2_de,
            return_rho=return_rho,
        )

    def chol(self, cov):
        return chol_safe_jax(cov)

