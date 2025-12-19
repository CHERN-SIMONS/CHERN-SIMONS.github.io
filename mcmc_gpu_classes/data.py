"""Data loading and preprocessing classes."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Iterable, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

__all__ = ["Observations", "inst_masks"]


@jax.jit
def _precompute_d_mas_jax(ra_obs: jnp.ndarray, de_obs: jnp.ndarray) -> jnp.ndarray:
    ra = jnp.asarray(ra_obs, dtype=jnp.float64).reshape(-1, 1)
    de = jnp.asarray(de_obs, dtype=jnp.float64).reshape(-1, 1)
    da = ra - ra.T
    dd = de - de.T
    return jnp.sqrt(da * da + dd * dd)


def inst_masks(inst: Iterable[str]) -> Tuple[np.ndarray, np.ndarray]:
    patt_ns = re.compile(r"(NIRS?PEC|NIR[- ]?SPEC|^NSPEC|S1[23]|S0?2|S22)", re.I)
    patt_os = re.compile(r"OSIRIS", re.I)
    inst_arr = np.asarray(list(inst), dtype=object)
    is_os = np.array([bool(patt_os.search(str(s))) for s in inst_arr], bool)
    is_ns = np.array([bool(patt_ns.search(str(s))) for s in inst_arr], bool)
    return is_os, is_ns


@dataclass
class Observations:
    t_ast: np.ndarray
    ra: np.ndarray
    de: np.ndarray
    sra: np.ndarray
    sde: np.ndarray
    d_mas: np.ndarray
    t_rv: np.ndarray
    vr: np.ndarray
    srv: np.ndarray
    inst: np.ndarray
    is_os: np.ndarray
    is_ns: np.ndarray

    @classmethod
    def load_astrometry(cls, path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        df = pd.read_csv(path, engine="python")

        def pick(*cand):
            for c in cand:
                if c in df.columns:
                    return c
            raise RuntimeError(f"{path} 缺列；现有列：{df.columns.tolist()}")

        t = df[pick("time_year", "t_year", "year", "date", "time")].to_numpy(float)
        ra = df[pick("ra_mas", "alpha_mas", "ra")].to_numpy(float)
        de = df[pick("dec_mas", "delta_mas", "dec")].to_numpy(float)
        sra = df[pick("sigma_ra_mas", "s_ra_mas", "ra_err", "ra_sigma")].to_numpy(float)
        sde = df[pick("sigma_dec_mas", "s_dec_mas", "dec_err", "dec_sigma")].to_numpy(float)
        return t, ra, de, sra, sde

    @classmethod
    def load_rv(cls, path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        df = pd.read_csv(path, engine="python")

        def pick(names, default=None):
            for n in names:
                if n in df.columns:
                    return n
            if default is not None:
                return default
            raise RuntimeError(f"{path} 缺列：{names}")

        t = df[pick(["time_year", "t_year", "year", "date", "time"])].to_numpy(float)
        v = df[pick(["vr_kms", "vz", "vlsr", "RVel", "RVlsr", "rv"])].to_numpy(float)
        e = df[pick(["sigma_vr_kms", "vzerr", "e_vr", "err_vr", "dv"])].to_numpy(float)
        inst_col = pick(["inst", "instrument", "INST", "Instrument"], default=None)
        if inst_col is None:
            inst = np.array(["UNKNOWN"] * len(v), dtype=object)
        else:
            inst = df[inst_col].fillna("UNKNOWN").astype(str).to_numpy()
        return t, v, e, inst

    @classmethod
    def from_files(
        cls,
        ast_path: str,
        rv_path: str,
        *,
        rtol: float = 3e-8,
        atol: float = 1e-10,
        max_step_days: float = 5.0,
        use_1pn_lighttime: bool = True,
        voff_mode: str = "nirspec",
        paper_priors: bool = True,
    ) -> "Observations":
        t_ast, ra, de, sra, sde = cls.load_astrometry(ast_path)
        t_rv, vr, srv, inst = cls.load_rv(rv_path)
        is_os, is_ns = inst_masks(inst)
        d_mas = np.asarray(_precompute_d_mas_jax(ra, de), dtype=np.float64)

        return cls(
            t_ast=t_ast,
            ra=ra,
            de=de,
            sra=sra,
            sde=sde,
            d_mas=d_mas,
            t_rv=t_rv,
            vr=vr,
            srv=srv,
            inst=inst,
            is_os=is_os,
            is_ns=is_ns,
        )

    def to_data_dict(self, *, rtol: float, atol: float, max_step_days: float, use_1pn_lighttime: bool, voff_mode: str, paper_priors: bool):
        return dict(
            t_ast=self.t_ast,
            ra=self.ra,
            de=self.de,
            sra=self.sra,
            sde=self.sde,
            d_mas=self.d_mas,
            t_rv=self.t_rv,
            vr=self.vr,
            srv=self.srv,
            inst=self.inst,
            is_os=self.is_os,
            is_ns=self.is_ns,
            RTOL=rtol,
            ATOL=atol,
            MAX_STEP_DAYS=max_step_days,
            VOFF_MODE=voff_mode,
            PAPER_PRIORS=paper_priors,
            USE_1PN_LIGHTTIME=use_1pn_lighttime,
            TIGHTEN_E=True,
        )

    def save_summary(self, path: str, summary: dict):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
