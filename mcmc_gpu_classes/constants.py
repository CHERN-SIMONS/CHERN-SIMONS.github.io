"""Physical constants and shared names."""

import numpy as np

__all__ = [
    "G",
    "c",
    "M_sun",
    "pc",
    "kpc",
    "rad2mas",
    "year",
    "T_J2000",
    "VOFF_MODE_FOR_PRIOR",
    "PAPER_NAMES",
    "SIGMA2D_LEVELS",
]

# ---------- physical constants ----------
G = 6.67430e-11
c = 2.99792458e8
M_sun = 1.98847e30
pc = 3.085677581491367e16
kpc = 1e3 * pc
rad2mas = (180.0 / np.pi) * 3600.0 * 1e3
year = 365.25 * 86400.0
T_J2000 = 2000.0

VOFF_MODE_FOR_PRIOR = "nirspec"
SIGMA2D_LEVELS = (0.393, 0.865, 0.989)

PAPER_NAMES = [
    "M_bh_1e6Msun",
    "R0_kpc",
    "alpha_BH_mas",
    "delta_BH_mas",
    "v_alpha_masyr",
    "v_delta_masyr",
    "vr0_kms",
    "rp_1e3pc",
    "vp_kms",
    "tp_yr",
    "I_deg",
    "omega_deg",
    "Omega_deg",
    "offset_kms",
    "p",
    "Lambda_mas",
]
