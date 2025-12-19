"""Prior handling as a class."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .constants import VOFF_MODE_FOR_PRIOR
from .orbit import OrbitGeometry
from .parameters import IDX, INIT_KEYS_ORDER

__all__ = ["Prior"]


@dataclass
class Prior:
    voff_mode_for_prior: str = VOFF_MODE_FOR_PRIOR
    paper_priors: bool = True

    @jax.jit
    def logprior(self, theta):
        th = jnp.asarray(theta, dtype=jnp.float64)
        (
            MBH_1e6,
            R0_kpc,
            alpha0_BH,
            delta0_BH,
            vx0,
            vy0,
            vr0,
            P_yr,
            T0_yr,
            e,
            i_deg,
            om_deg,
            Om_deg,
            voff_kms,
            lnLambda,
            logit_p,
        ) = th
        p = 1.0 / (1.0 + jnp.exp(-logit_p))
        L = jnp.exp(lnLambda)
        bound = (
            (e >= 0.0)
            & (e < 0.97)
            & (P_yr >= 5.0)
            & (P_yr <= 40.0)
            & (p >= 1e-6)
            & (p <= 1.0 - 1e-6)
            & (L >= 1e-6)
            & (L <= 1e6)
        )
        lp = 0.0
        if self.paper_priors:
            bound = bound & (
                (MBH_1e6 >= 0.01)
                & (MBH_1e6 <= 100.0)
                & (R0_kpc >= 6.0)
                & (R0_kpc <= 10.0)
                & (alpha0_BH >= -10.0)
                & (alpha0_BH <= 10.0)
                & (delta0_BH >= -10.0)
                & (delta0_BH <= 10.0)
                & (vx0 >= -500.0)
                & (vx0 <= 500.0)
                & (vy0 >= -500.0)
                & (vy0 <= 500.0)
                & (vr0 >= -100.0)
                & (vr0 <= 100.0)
                & (T0_yr >= 2010.0)
                & (T0_yr <= 2030.0)
                & (i_deg >= 0.0)
                & (i_deg <= 180.0)
                & (om_deg >= 0.0)
                & (om_deg <= 360.0)
                & (Om_deg >= 0.0)
                & (Om_deg <= 360.0)
                & (lnLambda >= jnp.log(1.0))
                & (lnLambda <= jnp.log(100.0))
                & (logit_p >= -4.6)
                & (logit_p <= 4.6)
            )
            if self.voff_mode_for_prior != "none":
                bound = bound & (voff_kms >= -300.0) & (voff_kms <= 300.0)
        else:
            bound = bound & (
                (MBH_1e6 >= 3.0)
                & (MBH_1e6 <= 6.0)
                & (R0_kpc >= 7.0)
                & (R0_kpc <= 9.0)
                & (alpha0_BH >= -10.0)
                & (delta0_BH >= -10.0)
                & (vx0 >= -500.0)
                & (vx0 <= 500.0)
                & (vy0 >= -500.0)
                & (vy0 <= 500.0)
                & (vr0 >= -30.0)
                & (vr0 <= 30.0)
                & (T0_yr >= 2014.0)
                & (T0_yr <= 2021.0)
                & (i_deg >= 120.0)
                & (i_deg <= 150.0)
                & (om_deg >= 55.0)
                & (om_deg <= 75.0)
                & (Om_deg >= 210.0)
                & (Om_deg <= 235.0)
                & (lnLambda >= jnp.log(1.0))
                & (lnLambda <= jnp.log(100.0))
                & (logit_p >= -4.6)
                & (logit_p <= 4.6)
            )
            if self.voff_mode_for_prior != "none":
                bound = bound & (voff_kms >= -300.0) & (voff_kms <= 300.0)
        return jnp.where(bound, lp, -jnp.inf)

    @jax.jit
    def apply_hard_bounds(self, theta):
        th = jnp.asarray(theta, dtype=jnp.float64)
        th = th.at[..., IDX["e"]].set(jnp.clip(th[..., IDX["e"]], 1e-6, 0.9999))
        th = th.at[..., IDX["P_yr"]].set(jnp.clip(th[..., IDX["P_yr"]], 5.0, 40.0))
        i_w, w_w, Om_w = OrbitGeometry.wrap_angles_deg(
            th[..., IDX["i_deg"]], th[..., IDX["omega_deg"]], th[..., IDX["Omega_deg"]]
        )
        th = th.at[..., IDX["i_deg"]].set(i_w)
        th = th.at[..., IDX["omega_deg"]].set(w_w)
        th = th.at[..., IDX["Omega_deg"]].set(Om_w)
        lnL = th[..., IDX["lnLambda"]]
        th = th.at[..., IDX["lnLambda"]].set(jnp.clip(lnL, jnp.log(1e-6), jnp.log(1e6)))
        logit_p = th[..., IDX["logit_p"]]
        th = th.at[..., IDX["logit_p"]].set(jnp.clip(logit_p, -6.0, 6.0))
        if self.voff_mode_for_prior != "none":
            vmax = 300.0 if self.paper_priors else 150.0
            voff = th[..., IDX["voff_kms"]]
            th = th.at[..., IDX["voff_kms"]].set(jnp.clip(voff, -vmax, vmax))
        MBH = th[..., IDX["MBH_1e6"]]
        R0 = th[..., IDX["R0_kpc"]]
        if self.paper_priors:
            th = th.at[..., IDX["MBH_1e6"]].set(jnp.clip(MBH, 0.01, 100.0))
            th = th.at[..., IDX["R0_kpc"]].set(jnp.clip(R0, 6.0, 10.0))
        else:
            th = th.at[..., IDX["MBH_1e6"]].set(jnp.clip(MBH, 3.0, 6.0))
            th = th.at[..., IDX["R0_kpc"]].set(jnp.clip(R0, 7.0, 9.0))
        return th

