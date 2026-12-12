# V5 — Generic rare-performance-guided optimization

## Scientific question

Can local, accidentally favorable device states guide the global recipe toward a better wafer faster than performance-only optimization? V5 is a generic synthetic proof of concept, not a calibrated LED model.

## Experimental design

One recipe per wafer: 24 bounded scalar recipe parameters, 50 spatially distributed devices, ten latent physical metrics. The recipe determines nominal metrics through linear and tunable sinusoidal terms. Independent wafer shifts and spatially correlated local variations perturb these metrics before performance is computed. Some channels are nuisance variables or weakly controllable. Performance has a nonlinear optimum and independent residual variability. Measurement noise and per-channel random sampling masks are applied only afterward. Sparse metrology observes ten of 50 sites per channel (not necessarily colocated); all 50 noisy performances are visible. Dense metrology observes all metrics. Hidden states and confirmation draws are never available to an optimizer.

The main extended experiments use a shared initial DOE of 32 wafers and 24 sequential additional wafers per method. At every checkpoint, the incumbent (highest observed wafer median) is evaluated on 24 independent virtual wafers, with common random numbers across methods and checkpoints for paired evaluation. This is evaluation only, not an experimentally available stopping criterion. The final score is confirmed mean device performance, not the observed maximum. The hero endpoint is confirmed wafer P98.

RPD uses the upper 5% of observed devices, channelwise observed hero signatures, Ridge models and a sensitivity-weighted target distance. Missing metrics are imputed with wafer means for model fitting; the hero target uses measured values only. The direct and mediated gradients use the same normalized projected step. GP-EI and GP-UCB use Matérn 5/2 plus white noise, with 2,048 candidate recipes. The hybrid replaces 768 candidates with RPD-oriented candidates while keeping the EI acquisition function.

## Results from the recorded runs

### Original 20 seeds (100–119), fixed RPD step 0.25

| Method | Sparse | Dense |
|---|---:|---:|
| Direct gradient | 0.61478 | 0.61478 |
| Metric-mediated gradient | 0.61286 | 0.61399 |
| RPD | 0.63306 | 0.63814 |
| GP-UCB | 0.62219 | 0.62219 |
| GP-EI | 0.64796 | 0.64796 |
| Hybrid RPD + EI | 0.63392 | not run |

The hybrid selected guided candidates in 45 of 480 decisions (9.375%). It did not outperform standalone EI.

A counterfactual diagnostic on the hybrid's shared histories compares the EI-selected candidate in the RPD-oriented pool to the best EI candidate of the original unguided pool. Independent 64-wafer evaluations are used only afterward. Across 480 decisions, RPD-guided proposals average 0.63069 vs 0.61712, win 75% of decisions and have a positive average difference in 17 of 20 campaigns. This is a candidate-pool comparison, not proof that a standalone RPD trajectory must beat EI. At the first split the corresponding comparison was favorable in 18/20 campaigns.

A separate independent-trajectory diagnostic estimates each explored recipe's true average using 256 virtual wafers. EI finds an oracle-best recipe averaging 0.68650 vs 0.67292 for RPD at step 0.25; last proposals average 0.62843 vs 0.64634 respectively. Selection loss and exploration loss are distinct.

### Gradient step sensitivity

| Fixed RPD step | Seeds 100–119 | Seeds 120–139 |
|---|---:|---:|
| 0.25 | 0.63306 | 0.64203 |
| 0.5 | 0.64474 | 0.65533 |
| 1.0 | 0.64582 | 0.65228 |
| 2.0 | 0.62814 | 0.61920 |
| Adaptive | 0.64008 | 0.64762 |

Step 0.5 was retained as a practical compromise after exploratory tuning. These 40 seeds are pooled for descriptive reporting; the first 20 participated in tuning, so the pooled comparison is not a fully prospective test.

### Final paired 40-seed comparison, sparse metrology

| Method | Confirmed mean after 56 wafers | First crossing of mean improvement +0.02 |
|---|---:|---:|
| RPD, step 0.5 | 0.650036 | 39 |
| GP-EI | 0.644099 | 50 |
| GP-UCB | 0.640259 | 51 |
| Direct gradient, step 0.5 | 0.624253 | not reached by 56 |

Paired mean differences (exploratory 95% Student t intervals):
- RPD minus direct: +0.025783 [0.011116, 0.040449], +4.13% relative.
- RPD minus EI: +0.005937 [-0.012592, 0.024467].
- RPD minus UCB: +0.009777 [-0.009619, 0.029173].

The final difference vs BO is inconclusive; lack of significance does not establish equivalence. The time-to-target endpoint is the first crossing of the **mean** confirmed improvement trajectory relative to each seed's common DOE, not the mean individual hitting time. At 40 wafers, 20/40 RPD campaigns had hit the target at least once, versus 7/40 EI, 5/40 UCB and 8/40 direct. 39 vs 50 wafers is 22% fewer total optimization wafers, or 61% fewer post-DOE splits (7 vs 18). The target was selected retrospectively. Virtual confirmation wafers are excluded from optimization budgets and cannot be treated as free in a prospective industrial experiment. For harder targets the advantage is not universal.

## Reproduce

Install numpy, pandas, scipy, scikit-learn, matplotlib and pytest. Use a single BLAS thread per process where possible.

    python synthetic_rpd_v5.py --test
    python synthetic_rpd_v5.py --quick --seeds 3
    python run_extended_v5.py 100 120 sparse dense
    python benchmark_bo_v5.py --start 100 --stop 120 --out bo_initial.csv
    python benchmark_hybrid_bo_v5.py --start 100 --stop 120
    python diagnose_hybrid_v5.py
    python diagnose_full_v5.py
    python diagnose_selection_v5.py 100 120
    python benchmark_step_v5.py --start 100 --stop 120 --out step_v5.csv
    python benchmark_step_v5.py --start 120 --stop 140 --out step_v5_validation.csv
    python benchmark_bo_v5.py --start 120 --stop 140 --out bo_validation_v5.csv
    python summarize_v5.py --bo-initial bo_initial.csv

The scripts regenerate raw outputs. The hybrid diagnostic implementation is consolidated into shared candidate-pool/acquisition functions; the originally run diagnostics used separate but equivalent formulas. The simulator's self-tests pass locally. Further verification of the consolidated scripts on GitHub is recommended.

## Limits and next steps

A synthetic numerical proof of concept supports the hypothesis that rare local states can inform faster global optimization. The simulator embeds a metric-to-performance mechanism, which makes it a favorable setting for the hypothesis; broader controls with nuisance/no-information metrics, different response shapes, noise, control rank, and missingness are required. Device observations are clustered; only campaign-level paired statistics support uncertainty claims. RPD uses additional metric measurements vs performance-only BO; cost-matched metric-aware BO remains an important baseline. The top 5% targets can mix multiple mechanisms, and a mean-imputed signature may not correspond to any feasible device. No industrial validation, general superiority, or prospective stopping guarantee has been established.
