"""Forward model and likelihood as classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp

from .constants import G, c, kpc, M_sun, rad2mas, year, T_J2000
from .covariance import AstrometricCovariance, chol_safe_jax, gauss_ll_with_chol_jax
from .orbit import OrbitIntegrator

__all__ = ["ForwardModel", "LogLikelihood"]


@dataclass
class ForwardModel:
    rtol: float = 3e-8
    atol: float = 1e-10
    max_step_days: float = 5.0
    use_1pn_lighttime: bool = True
    tighten_e: bool = True

    def predict(self, theta, data):
        (
            MBH_1e6,
            R0_kpc,
            x0,
            y0,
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
        ) = theta
        MBH = MBH_1e6 * 1e6 * M_sun
        R0 = R0_kpc * kpc
        t_ast = jnp.asarray(data["t_ast"], dtype=jnp.float64)
        t_rv = jnp.asarray(data["t_rv"], dtype=jnp.float64)
        ra_obs = jnp.asarray(data["ra"], dtype=jnp.float64)
        de_obs = jnp.asarray(data["de"], dtype=jnp.float64)
        sra = jnp.asarray(data["sra"], dtype=jnp.float64)
        sde = jnp.asarray(data["sde"], dtype=jnp.float64)
        d_mas = jnp.asarray(data["d_mas"], dtype=jnp.float64)
        t_all = jnp.concatenate([t_ast, t_rv])

        integrator = OrbitIntegrator(
            MBH_SI=MBH,
            rtol=data.get("RTOL", self.rtol),
            atol=data.get("ATOL", self.atol),
            max_step_days=data.get("MAX_STEP_DAYS", self.max_step_days),
            tighten_step_for_high_e=data.get("TIGHTEN_E", self.tighten_e),
        )
        rv_fn = integrator.integrate(t_all, P_yr, T0_yr, e, i_deg, om_deg, Om_deg)
        use_lighttime = data.get("USE_1PN_LIGHTTIME", self.use_1pn_lighttime)

        if use_lighttime:
            tol_yr = 120.0 / year
            max_iter = int(data.get("TDELAY_MAX_ITER", 20))
            t_em_ast = integrator.solve_emission_times(
                t_ast,
                R_obs=R0,
                e=e,
                P_yr=P_yr,
                T0_yr=T0_yr,
                i_deg=i_deg,
                omega_deg=om_deg,
                Omega_deg=Om_deg,
                tol_yr=tol_yr,
                max_iter=max_iter,
            )
            r_ast, _ = rv_fn(t_em_ast)
            X, Y = r_ast[:, 1], r_ast[:, 0]
            alpha_m = (X / R0) * rad2mas + x0 + vx0 * (t_em_ast - T_J2000)
            delta_m = (Y / R0) * rad2mas + y0 + vy0 * (t_em_ast - T_J2000)

            t_em_rv = integrator.solve_emission_times(
                t_rv,
                R_obs=R0,
                e=e,
                P_yr=P_yr,
                T0_yr=T0_yr,
                i_deg=i_deg,
                omega_deg=om_deg,
                Omega_deg=Om_deg,
                tol_yr=tol_yr,
                max_iter=max_iter,
            )
            r_rv, v_rv = rv_fn(t_em_rv)
        else:
            romer_sign = data.get("ROMER_SIGN", -1.0)
            r1_ast, _ = rv_fn(t_ast)
            z1_ast = r1_ast[:, 2]
            t_em_ast = t_ast + romer_sign * z1_ast / c / year
            r_ast, _ = rv_fn(t_em_ast)
            X = r_ast[:, 1]
            Y = r_ast[:, 0]
            alpha_m = (Y / R0) * rad2mas + x0 + vx0 * (t_em_ast - T_J2000)
            delta_m = (X / R0) * rad2mas + y0 + vy0 * (t_em_ast - T_J2000)
            r1_rv, v1_rv = rv_fn(t_rv)
            z1_rv = r1_rv[:, 2]
            t_em_rv = t_rv + romer_sign * z1_rv / c / year
            r_rv, v_rv = rv_fn(t_em_rv)

        vx, vy, vz = v_rv[:, 1], v_rv[:, 0], v_rv[:, 2]
        rmag = jnp.linalg.norm(r_rv, axis=1)
        z_kin_ms = (vz * vz) / (2.0 * c)
        z_gr_ms = G * MBH / (rmag * c)
        vr_ms = vz + z_kin_ms + z_gr_ms

        mode = data.get("VOFF_MODE", "nirspec")
        if mode == "nirspec":
            is_ns = jnp.asarray(data["is_ns"], dtype=bool)
            dv_inst = jnp.where(is_ns, voff_kms, 0.0)
        elif mode == "all":
            dv_inst = jnp.asarray(voff_kms, dtype=jnp.float64)
        else:
            dv_inst = jnp.zeros_like(t_rv, dtype=jnp.float64)
        vr_m = vr_ms / 1000.0 + vr0 + dv_inst

        p_raw = 1.0 / (1.0 + jnp.exp(-logit_p))
        p = jnp.clip(p_raw, 1e-6, 1.0 - 1e-6)
        L = jnp.maximum(jnp.exp(lnLambda), 1e-6)
        kernel_kind = data.get("KERNEL_KIND", "exp")
        jitter2_ra = data.get("JITTER2_RA", 0.0)
        jitter2_de = data.get("JITTER2_DE", 0.0)
        cov_builder = AstrometricCovariance(kernel_kind=kernel_kind, jitter2_ra=jitter2_ra, jitter2_de=jitter2_de)
        out = cov_builder.build(d_mas, sra, sde, p, L, return_rho=data.get("RETURN_RHO", False))
        if data.get("RETURN_RHO", False):
            Sa, Sd, rho = out
        else:
            Sa, Sd = out
        Sa = 0.5 * (Sa + Sa.T)
        Sd = 0.5 * (Sd + Sd.T)
        return alpha_m, delta_m, vr_m, Sa, Sd, p, L


@dataclass
class LogLikelihood:
    forward_model: ForwardModel

    def __call__(self, theta, data):
        theta_j = jnp.asarray(theta, dtype=jnp.float64)
        alpha_m, delta_m, vr_m, Sa, Sd, p, L_corr = self.forward_model.predict(theta_j, data)
        ra_obs = jnp.asarray(data["ra"], dtype=jnp.float64)
        de_obs = jnp.asarray(data["de"], dtype=jnp.float64)
        dra = ra_obs - alpha_m
        dde = de_obs - delta_m
        La, _ = chol_safe_jax(Sa)
        Ld, _ = chol_safe_jax(Sd)
        ll_ast = gauss_ll_with_chol_jax(dra, La) + gauss_ll_with_chol_jax(dde, Ld)
        sig = jnp.maximum(jnp.asarray(data["srv"], dtype=jnp.float64), 1e-6)
        res = jnp.asarray(data["vr"], dtype=jnp.float64) - vr_m
        ll_rv = -0.5 * jnp.sum((res / sig) ** 2 + jnp.log(2.0 * jnp.pi * sig ** 2))
        return ll_ast + ll_rv
