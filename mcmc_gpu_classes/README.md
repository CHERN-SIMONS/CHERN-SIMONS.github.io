# GPU MCMC (class-based)

This folder rewrites the monolithic GPU MCMC script into a set of Python classes.
It keeps the original JAX/diffrax/NumPyro stack while exposing a cleaner API for
loading data, evaluating the forward model, and running MCMC sampling.

## Layout
- `environment.py` – applies GPU-friendly environment defaults.
- `constants.py` – physical constants and paper-specific labels.
- `data.py` – `Observations` dataclass for reading astrometry/RV CSVs and
  preparing the shared data dictionary.
- `orbit.py` – `OrbitIntegrator` and light-time helpers that JIT the
  relativistic orbit integration.
- `covariance.py` – covariance construction and stable Cholesky routines.
- `model.py` – `ForwardModel` and `LogLikelihood` that map parameters to
  predictions and likelihoods.
- `prior.py` – encapsulated prior with boundary projection.
- `posterior.py` – wraps prior + likelihood into a posterior with convenience
  initialisation helpers.
- `sampler.py` – small wrapper around NumPyro NUTS.
- `cli.py` – reference command line entry point.

## Quick start
```
python -m mcmc_gpu_classes.cli --ast path/to/ast.csv --rv path/to/rv.csv \
    --use_1pn_lighttime --steps 4000 --burn 1000 --thin 2
```

Use `--init_json` to warm start from a previous run. Results are written to
`mcmc_summary.json` by default.
