# Optical importance-sampling example

Executed locally using the same optical and sampling equations as the repository, seed 42, event T < 0.85, 30,000 nominal pilot samples, 50,000 fresh importance samples, defensive nominal mixture weight 0.25, and 50,000 independent nominal comparison samples.

| Metric | Nominal Monte Carlo | Adaptive importance sampling |
|---|---:|---:|
| Probability estimate | 0.003940 | 0.00377607 |
| Estimated standard error | 0.00028016 | 0.00012235 |
| Observed events in evaluation | 197 | 19,113 |

Pilot events: 103. Estimated standard-error ratio: 2.29, estimated variance ratio: 5.24 at equal evaluation sample size. The adaptive method also requires the 30,000-sample pilot, so this is not an equal-total-cost comparison. Results are one seeded run and do not establish universal efficiency. The bounded-weight Hoeffding absolute error radius is approximately 0.02429 (95%), much wider than the estimated probability; the method does not certify 10% relative precision.

The initial illustrative threshold T < 0.80 yielded no pilot hits for this seed, so the benchmark was changed to 0.85. This design adjustment is explicit and the result is not an independent confirmatory experiment.

Reproduce with python adaptive.py. No experimental data or calibrated device model is involved.
