"""Small utilities shared across the class-based API."""

from __future__ import annotations

import json
import numpy as np

__all__ = ["one_sided_upper", "q16_50_84", "format_row", "wrap_angle", "load_init_center_from_json"]


def one_sided_upper(x, cl: float = 0.95) -> float:
    return float(np.quantile(np.asarray(x, dtype=float), cl))


def q16_50_84(x):
    q16, q50, q84 = np.percentile(x, [16, 50, 84])
    return float(q50), float(q50 - q16), float(q84 - q50)


def format_row(name, prior_str, best, qmid, qlo, qhi):
    pm = f"{qmid:.3g} ± {max(qlo, qhi):.3g}"
    return f"{name:<12s} {prior_str:<14s} {best:>10.4g} {pm:>18s}"


def wrap_angle(x, unit: str = "deg"):
    arr = np.asarray(x, dtype=np.float64)
    if unit == "deg":
        return np.mod(arr, 360.0)
    if unit == "rad":
        return np.mod(arr, 2.0 * np.pi)
    raise ValueError("unit must be 'deg' or 'rad'")


def load_init_center_from_json(path: str, keys):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    missing = [k for k in keys if k not in obj]
    if missing:
        raise KeyError(f"init_json 中缺少键：{missing}")
    extra = [k for k in obj.keys() if k not in keys]
    if extra:
        print(f"[load_init_center_from_json] 警告：发现未使用的键：{extra}")

    return np.asarray([float(obj[k]) for k in keys], dtype=np.float64)
