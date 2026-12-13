# RPD V5 — Long-horizon optimization and reference-selection diagnostic

Date: 2026-12-13. Research log, synthetic benchmark only. This extends [V5](v5_synthetic_benchmark.md), not the LED-specific V1–V4 models.

## Scientific objective

The central hypothesis is that local device-to-device variability constitutes an inadvertent physical experiment: an exceptional device (hero) may reveal a material state that can be reproduced by a global recipe. The target is to move the distribution of performance, not merely discover outliers. The hero of today should become an ordinary device tomorrow, if its favorable state is reproducible. A hero can also arise from a hidden physical variable, a non-controllable perturbation, or noise. High measured performance alone is not a causal signature.

RPD proposes a synthetic recipe (an untested hypothesis), which is fabricated in the simulation. Only its actual observed wafer median enters the Bayesian model. No hero score is entered as a fabricated wafer label. Both RPD and BO learn from the four actual experimental outcomes after each batch.

Primary research objective: improve the confirmed wafer median faster **per split**, while also tracking P98. A higher final score alone is not sufficient. Compare area under cumulative gain, early slopes, first crossing of a target, and new-record frequency.

## Simulation and experimental budget

- 32 paired worlds, seeds 200–231. 20 initial splits (80 recipes uniformly sampled in [-1,1]^24), then 50 optimization splits of four wafers each (200 new wafers; 280 total).
- 24 recipe knobs, 10 physical metrics, 50 spatially correlated devices per wafer (10×5 grid). One fixed recipe for an entire wafer. Optimization proposals change at most two coordinates relative to a previously fabricated anchor; DOE itself is unrestricted.
- Nominal metric vector g(r)=rA+0.5 sin(2rB), with seeded Gaussian coefficients scaled by 1/sqrt(24); columns 5–9 scaled by 0.8 (weaker control, not strictly uncontrollable).
- Physical state K=g(r)+0.35 wafer offset+0.55 local spatial perturbation. Local perturbation mixes a spatially correlated component (0.65) and an independent component (0.35). Spatial covariance exp(-squared distance/0.35), with correlated metrics via a random mixing matrix.
- Synthetic device response f(K)=1/(1+weighted squared deviation from seeded optimum+0.125(z0+z1)^2); two metrics have zero main-effect weight. Physical performance disturbance has SD 0.2; independent measurement disturbances have SD 0.05 for performance and 0.15 for each metric. This is a dimensionless, noisy score, NOT EQE; P98 may exceed 1.
- 100 physical readings per wafer. Targeted metrology: measure all 10 metrics on 2 of the 5 weakest, 6 of the middle 40, and 2 of the 5 strongest devices, sampled without replacement after measuring performance on all 50. Inverse inclusion weights 2.5, 40/6, 2.5 correct stratum representation. This assumes performance is available before physical characterization and equal cost per reading.
- Same initial DOE, world and exogenous wafer seeds across methods. Each batch is chosen before observing any of its four wafers. No proprietary data.

## Algorithm

RPD learns wafer-mean metrics from recipe using standardized ridge regression (alpha 10). At a candidate reference, fit a weighted, locally centered quadratic physical response using within-wafer feature and performance contrasts; penalize linear coefficients by 10 and quadratic terms by 30. Weight historical wafers by metric-space proximity (bandwidth 0.85). The gradient in metric space is mapped into recipe space by the fitted linear mapping. Enumerate the 276 pairs of recipe coordinates, take a normalized step of length 0.5 along the projected gradient, clip to bounds, and rank the candidates by the learned quadratic physical score. Exclude historical duplicates where possible. This is a heuristic gradient, not a causal or uncertainty-calibrated estimator.

BO uses fixed Matérn-5/2 covariance with length scale 3, normalized response and nugget 0.3. Candidate pool: 384 random perturbations of the five best measured recipes, two changed knobs, radii 0.25/0.5/1/2. Sequential within-batch expected improvement with predictive variance reduced conditional on proposed points; no artificial median labels. Minimum candidate separation 0.15 where possible. This is a fixed, finite-candidate baseline, not an exhaustive or hyperparameter-optimized BO.

Three policies:
1. BO: four BO proposals.
2. Global hybrid: one RPD proposal from the previously fabricated recipe with highest GP posterior mean, then three BO proposals.
3. Oracle hybrid: identical to global hybrid, except RPD reference is chosen by a privileged simulator bank of 128 wafers per previously fabricated recipe. BO is unchanged, including its candidate anchors; no oracle values enter regression or EI. The oracle is intentionally nondeployable. It is a near-perfect finite Monte Carlo ranking, not the exact population optimum or a universal upper bound.

Evaluation uses a **separate** bank of 128 virtual wafers per recipe, common random numbers within each world, independent of both fabrication and oracle selection. Compute mean of per-wafer medians M(r), and mean of per-wafer 98th percentiles H(r). Archive at split t selects the best discovered recipe by evaluation M(r). Report its M and H (not necessarily the highest H ever discovered). Separate hero_record tracks max H among all discovered recipes. Archive is a retrospective discovery metric: an operator does not have access to this ranking. Finite-bank selection may cause optimistic absolute values; a third independent confirmation of the selected archive would reduce this bias. Virtual evaluation and oracle wafers are excluded from fabrication budget, but oracle selection is not free in reality.

## Research history and negative results

Earlier V5 uses a pooled top-5% hero target and sparse uncolocated measurements. It shows useful candidate information but no robust superiority over BO. The long-horizon variants below were explored on the same worlds; repeated reuse means this is development data, not a fresh prospective test. Numbers from archived local runs, restricted to seeds 200–231; final confirmed archive median/P98. Earlier variants are summarized here; the new reference-selection script does not reproduce every historical variant.

| Variant | Median at split 50 | P98 at split 50 |
|---|---:|---:|
| BO | .740519 | 1.147253 |
| Historical RPD alone | .722731 | 1.129330 |
| Historical hybrid | .738766 | 1.145627 |
| Recent heroes RPD | .721007 | 1.127630 |
| Recent heroes filtered RPD | .723040 | 1.129901 |
| Recent heroes hybrid | .738932 | 1.146071 |
| Recent heroes filtered hybrid | .737346 | 1.144171 |
| Differential RPD | .709438 | 1.115346 |
| Differential hybrid | .737704 | 1.144676 |
| Physical-gradient RPD | .720234 | 1.126431 |
| Physical-gradient hybrid | .738608 | 1.145258 |
| Active-metrology independent hybrid | .738825 | 1.145139 |
| Active-metrology colocated hybrid | .739743 | 1.146093 |
| Active-metrology targeted hybrid (raw reference) | .738007 | 1.144320 |
| Targeted global hybrid (GP reference) | .741305 | 1.147634 |
| Targeted oracle hybrid | .749046 | 1.155347 |

Interpretation:
- Recent heroes: four-split recency weighting and heuristic explainability filtering did not maintain a clear advantage. Keep long-term data to learn physical relationships; recent examples alone need not define a coherent reachable target.
- Differential hero approach: learn hero-minus-wafer contrasts rather than absolute hero states; no sustained acceleration.
- Within-wafer gradient: physical contrasts reduce recipe-level confounding but sparse/noisy metrics and model misspecification impair direction estimation. Perfect metric information is not equivalent to perfect gradient information.
- Spatial reconstruction/kriging, co-location and targeted metrology are promising information-quality interventions, but initial reconstruction tests and gradient alignment do not establish end-to-end speed improvement. Targeted sampling improves local recipe success while raw reference selection frequently starts from a suboptimal recipe.
- Hidden heroes: a cross-validated large positive residual after accounting for observed physical metrics, confirmed by repeat performance measurement, may indicate missing metrology, model misspecification, or noise. It is a characterization target, not proof of a latent mechanism. Do not equate unexplained heroes with controllable states. This diagnostic is not integrated into the current optimizer.
- A GP posterior-mean reference reduces reference-selection error but does not eliminate it. The oracle isolates the value of improving reference choice.

## Latest results — selection diagnostic

Common baseline M0=.690261, H0=1.097112.

| Metric | BO | Global | Oracle |
|---|---:|---:|---:|
| M at split 5 | .711141 | .711455 | .719240 |
| M at split 10 | .719910 | .723098 | .730171 |
| M at split 20 | .732468 | .729354 | .739955 |
| M at split 50 | .740519 | .741305 | .749046 |
| H at split 50 | 1.147253 | 1.147634 | 1.155347 |
| First mean trajectory crossing +2% relative M | 3 | 3 | 2 |
| First mean trajectory crossing +5% relative M | 14 | 14 | 8 |
| +10% relative M | not reached | not reached | not reached |
| Fraction of campaigns individually at +5% by split 10 | 37.5% | 56.25% | 62.5% |
| Fraction individually at +5% by split 50 | 81.25% | 87.5% | 84.375% |
| Integral of cumulative M gain (trapezoid, splits 0–50) | 1.985694 | 1.941585 | 2.375898 |
| Splits with new M record | 12.8125% | 16.8125% | 18.5625% |
| Individual RPD proposals with new M record | N/A | 10.750% | 13.875% |
| RPD proposals improving own reference | N/A | 74.8125% | 18.000% |
| Mean RPD M change vs reference | N/A | +.007901 | -.006093 |
| Mean reference gap (before proposal) | N/A | .024664 | .000813 |
| Reference matches evaluation-bank best | N/A | 5.375% | 63.4375% |

The low oracle local-improvement rate is essential: a near-optimal anchor is much harder to improve. Oracle helps the campaign while exposing a residual proposal-quality problem. Never confuse local improvement with new historical record.

### Slopes

Absolute performance gain per split, times 1000, computed from mean trajectories (not regression slopes).

| Interval | BO M | Global M | Oracle M | BO H | Global H | Oracle H |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 4.176 | 4.239 | 5.796 | 4.371 | 4.315 | 5.779 |
| 5–10 | 1.754 | 2.329 | 2.186 | 1.699 | 2.197 | 2.234 |
| 10–20 | 1.256 | .626 | .978 | 1.236 | .682 | .932 |
| 20–50 | .268 | .398 | .303 | .248 | .371 | .295 |

Oracle reaches +5% with 6 fewer optimization splits (24 fewer optimization wafers; 43% fewer post-DOE splits, 18% fewer total splits including DOE). Initial median slope is 39% higher. It is not uniformly steeper: BO has a larger slope over splits 10–20. Global hybrid is operational but lacks a sustained speed advantage.

### Paired uncertainty

Pointwise exploratory 95% Student-t intervals across 32 paired worlds, comparing archive M to BO (not 1600 independent observations; splits within a campaign are correlated).

| Split | Global difference [95% CI] | Oracle difference [95% CI] |
|---|---|---|
| 5 | +.000314 [-.006686,.007314] | +.008099 [.000659,.015539] |
| 10 | +.003188 [-.003587,.009963] | +.010261 [.004390,.016133] |
| 20 | -.003115 [-.009458,.003228] | +.007487 [.002089,.012885] |
| 50 | +.000786 [-.003951,.005524] | +.008527 [.005260,.011795] |

No multiple-testing or adaptive-development correction. Oracle effect is positive on this synthetic development set; this is not proof of industrial superiority. The deployable global variant is inconclusive.

## Reproduction

Self-contained consolidated source: [benchmarks/rpd_reference.py](../benchmarks/rpd_reference.py). It combines the historical BO, active-metrology RPD and global/oracle reference-selection routines. The reported oracle was executed with the original modular local scripts; BO and global rows come from matching archived runs. The consolidated script can regenerate the three arms together; it has not yet been rerun as an exact committed file. [Mean trajectories](../benchmarks/reference_trajectories.csv) contain all 51 checkpoints for both endpoints.

```bash
pip install numpy scipy pandas
python benchmarks/rpd_reference.py --seeds 32 --workers 4 --out reference_results.csv
```

Rows should total 32×3×51=4896. Seed is the independent paired unit. Columns archive_median, archive_hero and hero_record are retrospective; median and hero correspond to selected reference; rpd_gain, ref_gap, rpd_record and ref_hit at split t describe the preceding batch's RPD proposal/reference (undefined at t=0 or for BO). current_gap is evaluated at current t.

## Next experimental stage (not implemented)

1. Select the reference under uncertainty: GP posterior over latent recipe performance, estimated observation/repeatability noise, and ranking probabilities. Consider remeasuring a small set of plausible incumbents; count each confirmation wafer against the same split budget.
2. Compare four BO vs three BO + one RPD, and an adaptive confirmation policy; match metrology and fabrication budgets. Include random/shuffled-hero and metric-only controls to isolate the specific information contributed by rare outcomes.
3. For RPD, improve proposal quality near the incumbent: uncertainty-aware physical gradient, reachable-state filtering, local nonlinear recipe mapping, step-size adaptation, and abstention if expected incremental gain is weak. No oracle input.
4. Freeze methods and primary early endpoint before testing new worlds; vary noise, metrology missingness, hidden mechanisms, control strength, and nonlinearity. Report per-campaign first passage (censoring explicitly), AUC, paired uncertainty, selected-incumbent confirmation on an independent third bank, and P98 tradeoffs. Stronger BO baseline with calibrated noise and tuned acquisition needed.
5. Eventually validate on independent real wafer campaigns, with metrology feasibility and process constraints.

Conclusion: the information advantage of rare local states is a hypothesis worth testing. The oracle demonstrates that accurate reference selection can materially improve convergence under this simulator, but does not demonstrate a deployable method or near-systematic new records. Improving information quality and choosing a reliable anchor are separate from improving the actual proposed recipe.
