# Rare Performance Discovery (RPD)

Discover interpretable, reproducible signatures of exceptional performance in experimental device populations.

## Run

```bash
python -m venv .venv
# activate the environment
pip install -r requirements.txt
python rpd.py
python -m pytest -q
```

## Benchmark

30,000 synthetic devices, 30 wafers. Two artificially planted performance mechanisms: high diameter with low density, and low active thickness with high voltage. The numeric values and units are illustrative, not calibrated device physics; the `radius` feature is a synthetic nuisance covariate, not a physical radial coordinate. The truth columns are excluded from rule search. The first 20 wafers are used for discovery and the last 10 for validation. The 99th percentile threshold is determined only on discovery wafers and frozen. Candidate rules combine up to two quantile-based predicates and are ranked by weighted relative accuracy (WRAcc). Near duplicates are filtered by Jaccard similarity on training masks only. The validation report gives coverage, event count, event rate, lift, recall and WRAcc. Rules may overlap.

## Limitations and next steps

This is a proof of concept, not a validated physical model. Holdout results are descriptive: no uncertainty intervals or significance claims are made. Rule search is limited to pairs of simple predicates. Next: repeat across random seeds and mechanisms (including null, confounding, and multimodal cases); grouped bootstrap intervals and external replication; adjustment for wafer/lot/position with cross-fitted residuals or stratification; continuous-target comparisons; separate controllable process variables and diagnostic measurements; optional simulator-based adaptive importance sampling. A causal conclusion requires targeted DOE and independent measurement.

For real datasets, replace the synthetic generator with a table with device ID, split, wafer/lot, target and covariates, and reserve independent groups before discovery. Set thresholds from engineering specifications or discovery data. Never use target-derived features as predictors.
