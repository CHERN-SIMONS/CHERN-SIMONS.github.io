"""Parameter ordering helpers."""

INIT_KEYS_ORDER = [
    "MBH_1e6",
    "R0_kpc",
    "x0_mas",
    "y0_mas",
    "vx0_masyr",
    "vy0_masyr",
    "vr0_kms",
    "P_yr",
    "T0_yr",
    "e",
    "i_deg",
    "omega_deg",
    "Omega_deg",
    "voff_kms",
    "lnLambda",
    "logit_p",
]

IDX = {k: i for i, k in enumerate(INIT_KEYS_ORDER)}
