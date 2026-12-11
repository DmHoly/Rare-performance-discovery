# Rare Performance Discovery (RPD)

An experimental framework for discovering interpretable, reproducible signatures of exceptional device performance.

**Goal:** move from rare outcomes to candidate physical mechanisms and targeted experiments, rather than discarding outliers.

## Quick start

```bash
python -m venv .venv
# Activate .venv (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
python -m pytest -q
python run_benchmark.py
streamlit run app.py
```

## Features

| Stage | Implementation |
|---|---|
| 0.1 | Synthetic planted mechanisms, interpretable two-predicate baseline |
| 0.2 | Group-disjoint discovery/validation, frozen thresholds, cluster bootstrap, within-group enrichment |
| 0.3 | Beam search over up to four predictors; high or low performance tails |
| 0.4 | Analytical thin-film optics benchmark with fabrication variability |
| 0.5 | Defensive Gaussian-mixture importance sampling, separate pilot, bounded-weight absolute error certificate |
| 1.0 prototype | Streamlit playground, synthetic/optical/CSV inputs, downloadable validation reports |

See [scientific methodology](docs/methodology.md) for estimands, assumptions and limitations.

## Python API

```python
from rpd import synthetic, FEATURES
from discovery import analyze

result = analyze(synthetic(), FEATURES, "eqe", "wafer",
                 quantile=.99, depth=3)
print(result["report"])
```

Pass a numeric target, explicit numeric predictors, and the column defining independent experimental groups. For low performance use direction="low"; use threshold=... to freeze an engineering specification instead of a training quantile. Reserve an independent campaign for final confirmation.

## Reproducible benchmarks

- `python rpd.py`: original synthetic baseline (historical output in benchmark.txt; rerun to reproduce current environment).
- `python run_benchmark.py`: three seeds for planted, null, confounded and optical scenarios.
- `python adaptive.py`: nominal Monte Carlo vs adaptive importance sampling for an optical loss event.
- `python -m pytest -q`: baseline and extension regression tests.

## Project structure

- rpd.py — original generator and rule baseline.
- discovery.py — general grouped discovery and validation.
- optics.py — lossless normal-incidence single-film model.
- adaptive.py — Gaussian-mixture importance sampling.
- run_benchmark.py — repeated scenarios.
- app.py — local interactive playground.
- docs/methodology.md — scientific protocol and caveats.
- test_rpd.py, test_extended.py — automated tests.

## Status

Research prototype, not a production or causal inference system. The model is not RCWA or calibrated microLED physics. Bootstrap intervals are exploratory and pointwise, especially with few groups. The importance-sampling guarantee is for absolute error under the specified simulator law only, not for retrospective experimental data or relative error. No proprietary data are included. Full industrial validation, measurement uncertainty, spatial effects, multiplicity control and prospective DOE remain open. No license has been selected yet.

## Hero-guided wafer split optimizer notebook

[Open the Jupyter playground](notebooks/hero_split_playground.ipynb). One fixed recipe per wafer, spatially non-uniform material states, sparse/noncolocated/missing metrology, ABC microLED model, uncertainty-aware within-wafer hero ranking, recipe-to-material mapping, and targeted metrology planning.

The hard benchmark explicitly separates inter-recipe effects from independent wafer-to-wafer repeatability. A simulator-only calibration uses 16 recipes × 24 wafers to visualize overlapping wafer-average EQE distributions. Five optimizers compete: random search, quadratic response surface, GP expected improvement, GP upper confidence bound, and hero-guided BO-UCB. Each gets the same 24-wafer initial DOE, 12 additional optimization wafers and 12 independent confirmation wafers. Four campaign seeds and two metrology regimes are evaluated. Oracle maps are used only for evaluation; no industrial data are included. Results are exploratory, not proof of superiority.

To run locally:

```bash
pip install -r requirements-notebook.txt
jupyter lab notebooks/hero_split_playground.ipynb
```

### Second-generation RPD

The executed first benchmark found a near-zero mean improvement over BO-UCB with 15 metrology sites (+0.015 EQE percentage points) and a loss with five sites (-0.521 points), across four campaigns. The notebook retains these negative/neutral results. Section 7 adds recipe-blocked cross-validation of the physical trend, a fallback to standard BO-UCB when predictive benefit is insufficient, and an all-device spatial model as an information-matched comparator. Seven methods are evaluated on eight fresh campaign seeds under both metrology regimes. The gate is heuristic; the small number of campaigns and simplified device physics do not justify industrial performance claims.

### V3 — Inverse recipe mapping from IV and IQE

[Open the new playground](notebooks/hero_inverse_v3.ipynb). The coupled electro-optical compact model (`led_inverse.py`) uses ABC recombination, area-normalized series/shunt resistances, effective idealities and a separate parasitic current branch. IQE is evaluated at fixed active current; injection efficiency is separate. One recipe per wafer, six recipe knobs, spatial local variations, independent wafer offsets, sparse noncolocated and missing metrology. Two rare mechanisms coexist: recipe-aligned physical perturbation and recipe-independent favorable defect fluctuation. No oracle labels are used by the optimizer.

The inverse score tests compatibility between a hero's within-wafer IV/metrology signature and recipe interpolations in the initial DOE convex hull, downweights unreliable features using recipe-blocked prediction, and abstains if evidence is weak. It is not a calibrated probability or causal identification. Six optimizers compete at the same 36-wafer optimization budget, followed by 12 independent confirmation wafers; mechanism controls and held-out diagnostic labels are included. Run `python -m pytest -q tests_v3.py` after installing notebook dependencies plus pytest, and `jupyter lab notebooks/hero_inverse_v3.ipynb`. [CI](../../actions/workflows/inverse-v3.yml) exports the executed notebook and CSV results. All physics and process coefficients are synthetic; the notebook checks rather than assumes strong repeatability noise and mechanism separability.
