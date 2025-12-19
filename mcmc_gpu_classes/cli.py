"""Command line interface for the class-based GPU MCMC project."""

from __future__ import annotations

import argparse
import os
from typing import Optional

import jax
import numpy as np

from .constants import PAPER_NAMES
from .data import Observations
from .environment import configure
from .model import ForwardModel
from .posterior import Posterior
from .prior import Prior
from .sampler import NumpyroSampler
from .utils import q16_50_84
from .parameters import INIT_KEYS_ORDER


def build_parser():
    ap = argparse.ArgumentParser(description="Class-based GPU MCMC runner (NumPyro + JAX)")
    ap.add_argument("--ast", required=True, help="天测 CSV")
    ap.add_argument("--rv", required=True, help="RV CSV")
    ap.add_argument("--nwalkers", type=int, default=4, help="NumPyro num_chains")
    ap.add_argument("--steps", type=int, default=8000, help="NumPyro num_samples")
    ap.add_argument("--burn", type=int, default=2000, help="NumPyro num_warmup")
    ap.add_argument("--thin", type=int, default=2, help="Thinning factor applied after sampling")
    ap.add_argument("--use_1pn_lighttime", action="store_true", help="Use 1PN light-time delays")
    ap.add_argument("--rtol", type=float, default=3e-8, help="1PN ODE relative tolerance")
    ap.add_argument("--atol", type=float, default=1e-10, help="1PN ODE absolute tolerance")
    ap.add_argument("--max_step_days", type=float, default=5.0, help="1PN ODE maximum step (days)")
    ap.add_argument("--init_json", type=str, default=None, help="JSON file providing initial center")
    ap.add_argument("--init_scale", type=float, default=1.0, help="Scale multiplier for initial cloud")
    ap.add_argument("--voff_mode", type=str, default="nirspec", choices=["nirspec", "all", "none"], help="v_off application mode")
    ap.add_argument("--paper_priors", action="store_true", help="Use wide paper priors")
    ap.add_argument("--out_summary", type=str, default="mcmc_summary.json", help="Path to write summary JSON")
    return ap


def build_data(args, obs: Observations):
    return obs.to_data_dict(
        rtol=args.rtol,
        atol=args.atol,
        max_step_days=args.max_step_days,
        use_1pn_lighttime=args.use_1pn_lighttime,
        voff_mode=args.voff_mode,
        paper_priors=args.paper_priors,
    )


def select_init_params(posterior: Posterior, args, center):
    p0 = posterior.draw_init(
        args.nwalkers,
        center=center,
        scale_mult=args.init_scale,
    )
    if args.nwalkers == 1:
        return {"theta": jax.numpy.asarray(p0[0], dtype=jax.numpy.float64)}
    return {"theta": jax.numpy.asarray(p0[: args.nwalkers, :], dtype=jax.numpy.float64)}


def summarize_chain(chain: np.ndarray):
    med = np.median(chain, axis=0)
    stats = {}
    for i, name in enumerate(INIT_KEYS_ORDER):
        _, lo, hi = q16_50_84(chain[:, i])
        stats[name] = {
            "median": float(med[i]),
            "err_lo": float(lo),
            "err_hi": float(hi),
        }
    return med, stats


def run(args):
    configure()
    obs = Observations.from_files(args.ast, args.rv)
    data = build_data(args, obs)
    prior = Prior(voff_mode_for_prior=args.voff_mode, paper_priors=args.paper_priors)
    forward = ForwardModel(
        rtol=args.rtol,
        atol=args.atol,
        max_step_days=args.max_step_days,
        use_1pn_lighttime=args.use_1pn_lighttime,
    )
    posterior = Posterior(prior=prior, forward_model=forward)
    center = None
    if args.init_json:
        try:
            center = posterior.load_center(args.init_json)
            print(f"[init] loaded center from {args.init_json}")
        except Exception as exc:
            print(f"[init] failed to read {args.init_json}: {exc}; using defaults")
    init_params = select_init_params(posterior, args, center)
    sampler = NumpyroSampler(
        posterior=posterior,
        num_warmup=args.burn,
        num_samples=args.steps,
        num_chains=args.nwalkers,
    )
    print("[mcmc] running NumPyro NUTS...")
    mcmc = sampler.run(data, init_params=init_params)
    samples_flat = mcmc.get_samples(group_by_chain=False)["theta"]
    chain = np.asarray(samples_flat, dtype=np.float64)
    if args.thin > 1:
        chain = chain[:: args.thin]
    med, stats = summarize_chain(chain)
    best_idx = int(np.argmax(np.asarray(posterior.logprob_batch(chain, data))))
    best = chain[best_idx]
    summary = {
        "names": INIT_KEYS_ORDER,
        "median": {k: float(v) for k, v in zip(INIT_KEYS_ORDER, med)},
        "best": {k: float(v) for k, v in zip(INIT_KEYS_ORDER, best)},
        "stats": stats,
        "steps": args.steps,
        "burn": args.burn,
        "thin": args.thin,
        "voff_mode": args.voff_mode,
        "paper_priors": args.paper_priors,
        "use_1pn_lighttime": args.use_1pn_lighttime,
    }
    os.makedirs(os.path.dirname(args.out_summary) or ".", exist_ok=True)
    with open(args.out_summary, "w", encoding="utf-8") as f:
        import json

        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[mcmc] summary written to {args.out_summary}")
    return summary


def main(argv: Optional[list[str]] = None):
    args = build_parser().parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
