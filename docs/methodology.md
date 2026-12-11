# Rare Performance Discovery — methodology

## Estimand
For a frozen threshold t and a high tail E={Y>t}, the enrichment of a subgroup A is L=P(E|A)/P(E). Bayes gives L=P(A|E)/P(A). For low performance reverse the inequality. A population lift is descriptive, not a causal effect. Rank discovery rules by WRAcc=P(A)[P(E|A)-P(E)], trading precision against coverage. Recall=P(A|E).

## Experimental protocol
1. Define the independent sampling unit (wafer, lot, campaign); choose predictors before inspecting validation outcomes. Exclude target-derived variables, measurement leakage and identifiers.
2. Hold out entire groups. Estimate the event threshold on training groups alone, or freeze a predeclared engineering specification.
3. Build quantile predicates on training data. Beam search combines up to four distinct predictors, filters low support and overlapping rules, then freezes the ranking. The search is heuristic, not exhaustive.
4. Evaluate fixed rules on untouched groups. Report event count, prevalence, lift, recall, coverage and cluster bootstrap percentile intervals. Bootstrap resamples entire held-out groups and is conditional on discovery. Fewer than five held-out groups or too many zero-denominator replicates suppress intervals; even five groups may be far too few. Intervals are pointwise, not corrected for multiplicity, and not a certification.
5. Compare observed hits with sum_g n(A,g)*n(E,g)/n(g). This within-group lift is an exploratory diagnostic for group confounding, not a general adjustment or causal estimator. Repeat on independently acquired campaigns.
6. Confirm candidate mechanisms with a physical model, controlled measurement and a prospective DOE. Split variables may be diagnostic rather than controllable.

## Physical benchmark
Lossless, normal-incidence single film between air (n0=1) and a substrate (ns=2.4), at 450 nm. The film index and thickness vary lognormally around the quarter-wave antireflection optimum. r=(r01+r12 exp(2i delta))/(1+r01*r12 exp(2i delta)), delta=2 pi n d/lambda. T=1-|r|^2. The simulator is an analytical Fresnel model, not an LED EQE model, RCWA or a calibrated manufacturing process. The optical population includes group shifts; the separate importance-sampling example uses independent standard Gaussian latent variables.

## Adaptive simulation
For the simulator event T<0.85, fit up to two shifted normal components from an independent nominal pilot. Freeze q=alpha p+(1-alpha)mean_j N(mu_j,I). Evaluate on fresh draws from q with weights p/q. The sample mean of weighted indicators is unbiased conditional on the pilot, assuming exact densities and deterministic event evaluation. Weights are bounded by 1/alpha, hence a two-sided Hoeffding absolute error radius sqrt(log(2/delta)/(2n))/alpha. This is generally conservative and not a relative-error certificate. Report pilot cost separately; nominal Monte Carlo uses the same evaluation count, not the same total cost. No variance reduction is guaranteed. Never use these weights to fabricate observations from an already measured split.

## Validation and limitations
The repeated benchmark includes planted mechanisms, null outcomes, group confounding and a thin-film simulation. Do not select or tune models on reported validation seeds. For industrial data, reserve an additional independent campaign, quantify selection uncertainty and multiplicity, account for spatial dependence and measurement error, and validate causal claims via targeted experiments. No real device data or proprietary process parameters are included.
