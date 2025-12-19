"""JAX-based orbital dynamics wrapped in classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import diffrax as dfx
import jax
from jax import lax, jit
import jax.numpy as jnp

from .constants import G, c, kpc, rad2mas, year, T_J2000

__all__ = [
    "OrbitGeometry",
    "LightTimeSolver",
    "OrbitIntegrator",
]


class OrbitGeometry:
    """Static helpers for orbital geometry in JAX."""

    @staticmethod
    @jax.jit
    def Rz(angle):
        ca, sa = jnp.cos(angle), jnp.sin(angle)
        return jnp.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])

    @staticmethod
    @jax.jit
    def Rx(angle):
        ca, sa = jnp.cos(angle), jnp.sin(angle)
        return jnp.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])

    @staticmethod
    @jax.jit
    def wrap_angles_deg(i_deg, omega_deg, Omega_deg):
        i = jnp.mod(jnp.asarray(i_deg, dtype=jnp.float64), 360.0)
        w = jnp.mod(jnp.asarray(omega_deg, dtype=jnp.float64), 360.0)
        Om = jnp.mod(jnp.asarray(Omega_deg, dtype=jnp.float64), 360.0)
        i = jnp.where(i > 180.0, 360.0 - i, i)
        return i, w, Om

    @staticmethod
    @jax.jit
    def kepler_E(M, e, tol=1e-12, maxit=200):
        M = jnp.asarray(M, dtype=jnp.float64)
        e = jnp.clip(jnp.asarray(e, dtype=jnp.float64), 1e-12, 0.999999)
        E0 = jnp.where(e < 0.98, M, jnp.pi * jnp.ones_like(M))

        def body_fun(E, _):
            f = E - e * jnp.sin(E) - M
            fp = 1.0 - e * jnp.cos(E)
            fp = jnp.where(jnp.abs(fp) < 1e-14, jnp.sign(fp) * 1e-14, fp)
            dE = -f / fp
            return E + dE, None

        E_final, _ = lax.scan(body_fun, E0, xs=None, length=maxit)
        return E_final

    @staticmethod
    @jax.jit
    def elements_to_state(P_yr, T0_yr, e, i_deg, om_deg, Om_deg, mu, t_year):
        P_yr = jnp.asarray(P_yr, dtype=jnp.float64)
        T0_yr = jnp.asarray(T0_yr, dtype=jnp.float64)
        e = jnp.clip(jnp.asarray(e, dtype=jnp.float64), 1e-9, 0.999)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        t_year = jnp.asarray(t_year, dtype=jnp.float64)

        angles = jnp.asarray([i_deg, om_deg, Om_deg], dtype=jnp.float64) * (jnp.pi / 180.0)
        i, om, Om = angles
        R = OrbitGeometry.Rz(Om) @ OrbitGeometry.Rx(i) @ OrbitGeometry.Rz(om)

        P = P_yr * year
        phase = jnp.mod((t_year - T0_yr) / P_yr, 1.0)
        M = 2.0 * jnp.pi * phase
        E = OrbitGeometry.kepler_E(M, e)

        sin_f_num = jnp.sqrt(1.0 + e) * jnp.sin(E / 2.0)
        cos_f_den = jnp.sqrt(1.0 - e) * jnp.cos(E / 2.0)
        f = 2.0 * jnp.arctan2(sin_f_num, cos_f_den)

        a = (mu * (P / (2.0 * jnp.pi)) ** 2) ** (1.0 / 3.0)
        r = a * (1.0 - e * jnp.cos(E))

        r_pqw = jnp.stack([r * jnp.cos(f), r * jnp.sin(f), jnp.zeros_like(r)], axis=-1)
        h = jnp.sqrt(mu * a * (1.0 - e ** 2))
        v_pqw = (mu / h) * jnp.stack([-jnp.sin(f), e + jnp.cos(f), jnp.zeros_like(f)], axis=-1)

        r_ijk = (R @ r_pqw.T).T
        v_ijk = (R @ v_pqw.T).T
        return r_ijk, v_ijk


class LightTimeSolver:
    """Light-time delay solver including Shapiro delays."""

    @staticmethod
    @jax.jit
    def time_delay_geodesic_1pn(r_em, b, R_obs, MBH_SI):
        r_em = jnp.asarray(r_em, dtype=jnp.float64)
        b = jnp.asarray(b, dtype=jnp.float64)
        R_obs = jnp.asarray(R_obs, dtype=jnp.float64)
        MBH_SI = jnp.asarray(MBH_SI, dtype=jnp.float64)

        m = G * MBH_SI / c ** 2
        eps = 1e-12
        b = jnp.clip(b, eps * jnp.minimum(r_em, R_obs), (1.0 - eps) * jnp.minimum(r_em, R_obs))
        root_em = jnp.sqrt(jnp.maximum(r_em ** 2 - b ** 2, (eps * r_em) ** 2))
        root_obs = jnp.sqrt(jnp.maximum(R_obs ** 2 - b ** 2, (eps * R_obs) ** 2))
        geom = (root_em + b ** 2 / R_obs ** 2 / 2.0) / c
        shapiro = (2.0 * m / c) * jnp.log(((r_em + root_em) * (R_obs + root_obs)) / (b ** 2))
        return geom + shapiro + (2.0 * m / c) * r_em / root_em - (2.0 * m / c)

    @staticmethod
    def solve_tem_array(
        t_obs_arr,
        MBH_SI,
        R_obs,
        e,
        P_yr,
        T0_yr,
        i_deg,
        omega_deg,
        Omega_deg,
        tol_yr,
        max_iter: int = 20,
    ):
        t_obs_arr = jnp.asarray(t_obs_arr, dtype=jnp.float64)
        MBH_SI = jnp.asarray(MBH_SI, dtype=jnp.float64)
        R_obs = jnp.asarray(R_obs, dtype=jnp.float64)
        e = jnp.asarray(e, dtype=jnp.float64)
        P_yr = jnp.asarray(P_yr, dtype=jnp.float64)
        T0_yr = jnp.asarray(T0_yr, dtype=jnp.float64)
        tol_j = jnp.asarray(tol_yr, dtype=jnp.float64)

        i_rad = jnp.deg2rad(i_deg)
        om_rad = jnp.deg2rad(omega_deg)
        n = 2.0 * jnp.pi / P_yr
        P_SI = P_yr * year
        a = (G * MBH_SI * (P_SI / (2.0 * jnp.pi)) ** 2) ** (1.0 / 3.0)
        n_j = jnp.asarray(n)
        a_j = jnp.asarray(a)
        T0_j = jnp.asarray(T0_yr)
        R_obs_j = jnp.asarray(R_obs)

        def one_obs(t_obs):
            u0 = n_j * (t_obs - T0_j)
            u0 = jnp.mod(u0, 2.0 * jnp.pi)
            E0 = OrbitGeometry.kepler_E(u0, e)
            f0 = 2.0 * jnp.arctan2(
                jnp.sqrt(1.0 + e) * jnp.sin(E0 / 2.0),
                jnp.sqrt(1.0 - e) * jnp.cos(E0 / 2.0),
            )
            r0 = a_j * (1.0 - e * jnp.cos(E0))
            z0 = r0 * jnp.sin(i_rad) * jnp.sin(f0 + om_rad)
            t_em0 = t_obs - z0 / c / year

            def body_fun(state, _):
                t_em, converged = state
                M = n_j * (t_em - T0_j)
                u = OrbitGeometry.kepler_E(M, e)
                r_em = a_j * (1.0 - e * jnp.cos(u))
                num = (
                    jnp.sin(om_rad) * (jnp.cos(u) - e)
                    + jnp.cos(om_rad) * jnp.sqrt(1.0 - e ** 2) * jnp.sin(u)
                )
                sin_psi = jnp.sin(i_rad) * num / (1.0 - e * jnp.cos(u))
                sin_psi = jnp.clip(sin_psi, -1.0, 1.0)
                psi = jnp.arcsin(sin_psi)
                sin_psi_abs = jnp.abs(jnp.sin(psi))
                b = r_em * jnp.clip(sin_psi_abs, 1e-9, 1.0 - 1e-9)
                t_prop_sec = LightTimeSolver.time_delay_geodesic_1pn(r_em, b, R_obs_j, MBH_SI)
                t_new = t_obs - t_prop_sec / year
                diff = jnp.abs(t_new - t_em)
                new_converged = converged | (diff < tol_j)
                t_em_out = jnp.where(converged, t_em, t_new)
                return (t_em_out, new_converged), None

            (t_em_fin, _), _ = lax.scan(body_fun, (t_em0, False), xs=None, length=max_iter)
            return t_em_fin

        return jax.vmap(one_obs)(t_obs_arr)


def _make_accel_jax(MBH_SI):
    MBH_SI = jnp.asarray(MBH_SI, dtype=jnp.float64)
    rg = G * MBH_SI / c ** 2
    GM = G * MBH_SI

    @jax.jit
    def acc(r, v):
        r = jnp.asarray(r, dtype=jnp.float64)
        v = jnp.asarray(v, dtype=jnp.float64)
        R = jnp.maximum(jnp.linalg.norm(r), 1e-6 * rg)
        aN = -GM * r / (R ** 3)
        v2 = jnp.dot(v, v)
        rv = jnp.dot(r, v)
        a1 = aN * ((4.0 * GM) / (c ** 2 * R) - v2 / c ** 2) + (4.0 * GM / (c ** 2 * R ** 3)) * rv * v
        return aN + a1

    return acc


@dataclass
class OrbitIntegrator:
    MBH_SI: float
    rtol: float = 3e-8
    atol: float = 1e-10
    max_step_days: float = 5.0
    tighten_step_for_high_e: bool = True

    def integrate(
        self,
        t_year,
        P_yr,
        T0_yr,
        e,
        i_deg,
        om_deg,
        Om_deg,
    ) -> Callable[[jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]]:
        t_year_j = jnp.asarray(t_year, dtype=jnp.float64)
        tmin = jnp.min(t_year_j) - 2.0
        tmax = jnp.max(t_year_j) + 2.0
        T0_yr_j = jnp.asarray(T0_yr, dtype=jnp.float64)
        t0_sec = (tmin - T0_yr_j) * year
        t1_sec = (tmax - T0_yr_j) * year

        mu = G * jnp.asarray(self.MBH_SI, dtype=jnp.float64)
        r0_arr, v0_arr = OrbitGeometry.elements_to_state(P_yr, T0_yr, e, i_deg, om_deg, Om_deg, mu, jnp.array([tmin], dtype=jnp.float64))
        y0 = jnp.concatenate([r0_arr[0], v0_arr[0]]).astype(jnp.float64)

        acc = _make_accel_jax(self.MBH_SI)

        def orbit_rhs(t, y, args):
            r = y[:3]
            v = y[3:]
            a = acc(r, v)
            return jnp.concatenate([v, a])

        term = dfx.ODETerm(orbit_rhs)
        solver = dfx.Dopri8()
        ms_days = self.max_step_days
        cond = jnp.logical_and(bool(self.tighten_step_for_high_e), e > 0.98)
        ms_days_eff = jnp.where(cond, jnp.minimum(ms_days, 1.0), ms_days)
        dt0 = ms_days_eff * 86400.0
        stepsize_controller = dfx.PIDController(rtol=self.rtol, atol=self.atol)
        saveat = dfx.SaveAt(dense=True)
        total_T = jnp.abs(t1_sec - t0_sec)
        max_steps = 1_000_000
        sol = dfx.diffeqsolve(
            term,
            solver,
            t0=t0_sec,
            t1=t1_sec,
            dt0=dt0,
            y0=y0,
            args=None,
            saveat=saveat,
            stepsize_controller=stepsize_controller,
            max_steps=max_steps,
            throw=False,
        )

        def rv_fn(times_year):
            t_y = jnp.asarray(times_year, dtype=jnp.float64)
            tau = (t_y - T0_yr_j) * year

            def _eval_one(t_scalar):
                return sol.evaluate(t_scalar)

            y = jax.vmap(_eval_one)(tau)
            r = y[..., :3]
            v = y[..., 3:]
            return r, v

        return rv_fn

    def solve_emission_times(self, t_obs_arr, R_obs, e, P_yr, T0_yr, i_deg, omega_deg, Omega_deg, *, tol_yr, max_iter):
        return LightTimeSolver.solve_tem_array(
            t_obs_arr,
            MBH_SI=self.MBH_SI,
            R_obs=R_obs,
            e=e,
            P_yr=P_yr,
            T0_yr=T0_yr,
            i_deg=i_deg,
            omega_deg=omega_deg,
            Omega_deg=Omega_deg,
            tol_yr=tol_yr,
            max_iter=max_iter,
        )

