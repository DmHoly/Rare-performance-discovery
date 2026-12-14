# Rare Performance Discovery (RPD)

An experimental framework for discovering interpretable, reproducible signatures of exceptional device performance.

**Goal:** move from rare outcomes to candidate physical mechanisms and targeted experiments, rather than discarding outliers.

## V7 — Can a recipe reproduce one exceptional device?

[Findings and methods](docs/v7.md) · [Replay a split](notebooks/hero_inverse_v7.ipynb) · [Protocol](docs/v7_protocol.md) · [Results](results/v7/)

V7 reconstructs one two-knob recipe from ten measured metrics and tests it in the fourth slot of Metric BO. Across 1,280 synthetic campaigns, the early difference versus Metric BO is −0.00182 (95% interval −0.00663 to +0.00299). Of 12,800 inversion proposals, 92.9% move closer to the target, but only 27.4% improve the anchor's median. A separate simulator intervention tests whether the target itself would be valuable if it were reachable.

![V7 results](results/v7/overview.png)

## V6 — What do exceptional devices add?

[Results and reproduction](docs/v6.md) · [Frozen protocol](docs/v6_protocol.md) · [Raw campaigns](results/v6/campaigns.csv.gz)

Nine policies compete on eight synthetic scenarios, with 32 paired seeds and a fixed 280-wafer budget. An independent simulator bank evaluates the recipe each optimizer actually selects. At split 20, the explicit hero term improves on its matched physical gradient by +0.00062 (95% CI −0.00762 to +0.00886), an inconclusive result. Bayesian optimization using predicted physical metrics has the highest observed mean at splits 20 and 50. These exploratory results require independent validation.

![V6 performance trajectories and hero versus gradient effects](results/v6/overview.png)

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

### V4 — Performance-informed hybrid recipe optimization

[Open the V4 notebook](notebooks/hero_hybrid_v4.ipynb). The new module `hybrid_v4.py` learns peak EQE from five observable IV descriptors, comparing univariate, multivariate linear and quadratic models with recipe-blocked cross-validation, including within-wafer R². Peak EQE is calculated over a common terminal-current grid with constant extraction efficiency; the earlier intrinsic IQE model remains available in V3.

The optimizer separately learns recipe-to-metric distributions from replicated wafer means and empirical local/wafer residuals. It retains multiple validated hero signatures instead of inventing coordinate-wise optima, searches convex mixtures of historical recipes, and scores whole-wafer proximity to the targets alongside predicted mean EQE. Optional sparse metrology is uncertainty-weighted. An exploratory predictive gate falls back to BO-UCB when evidence is insufficient. Neither oracle mechanism labels nor latent coefficients enter the optimizer.

The notebook includes a prospective virtual hybrid split, overlapping wafer-mean boxplots, eight equal-budget optimizer baselines (including a metric-mediated comparator without the hero-target objective), sparse metrology ablations and hidden-mechanism controls. Four main campaign seeds and two ablation seeds are exploratory; no performance superiority is assumed. The forward model is linear and its distributional uncertainty approximate. Convex interpolation does not guarantee physically feasible process settings or causal reproduction of heroes.

```bash
pip install -r requirements-notebook.txt pytest
python -m pytest -q tests_v4.py
jupyter lab notebooks/hero_hybrid_v4.ipynb
```


### V5 — Generic synthetic RPD and experimental efficiency

[Scientific protocol, results and reproducibility instructions](docs/v5_synthetic_benchmark.md). V5 removes the LED-specific physics: 24 recipe parameters, ten noisy physical metrics, 50 devices per wafer, and sparse noncolocated metrology. The benchmark compares direct and mediated gradients, RPD, GP-EI/UCB and a hybrid, diagnoses candidate quality vs exploration/selection, and studies step size and time-to-target. Across 40 paired synthetic campaigns with sparse metrology, step-0.5 RPD obtains a confirmed mean of 0.6500 versus 0.6243 for the matched direct gradient and 0.6441 for EI. The exploratory mean improvement threshold +0.02 is crossed at 39 vs 50 optimization wafers for RPD and EI. BO differences are statistically inconclusive; no industrial validation or universal superiority is claimed. Run the scripts linked in the protocol to regenerate raw results and plots.


### V5 extension — 50-split convergence and reference selection

[Full research log, protocol, results and limitations](docs/v5_long_horizon_reference.md). [Reproduction script](benchmarks/rpd_reference.py) and [all 51 mean checkpoints](benchmarks/reference_trajectories.csv).

32 paired synthetic campaigns (20 DOE splits + 50 optimization splits, four wafers per split). Recent-hero, differential, physical-gradient and active-metrology variants did not show a sustained advantage over Bayesian optimization. Selecting the RPD anchor by GP posterior mean reduces reference error, but its final advantage is inconclusive. A privileged independent 128-wafer oracle reference diagnostic reaches a 5% median gain at 8 versus 14 post-DOE splits and improves the final archive median by 0.00853 (paired pointwise 95% CI 0.00526–0.01180). This oracle is nondeployable; it identifies a research bottleneck, not operational superiority. RPD improves its oracle-selected anchor in only 18% of proposals, so proposal quality remains a separate problem.

```bash
pip install numpy scipy pandas
python benchmarks/rpd_reference.py --seeds 32 --workers 4
```
