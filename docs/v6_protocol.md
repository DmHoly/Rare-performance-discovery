# V6 prospective synthetic protocol

Frozen before the 6000–6031 run. Seed 42 is a smoke test only. This is an internal development benchmark, with no external preregistration. The reference population weights the eight cells equally.

**Primary contrast** is hero minus gradient in the confirmed score of the recipe actually selected after 20 optimization splits. These arms differ only in the explicit within-wafer tail term. Two-sided paired Student 95% interval across 32 seed averages (eight related cells per seed). A positive lower limit supports incremental benefit in this simulator. An interval spanning zero is inconclusive.

**Secondary diagnostics** include all arm comparisons against BO, hero versus shuffled labels and uniform acquisition, adaptive repeats with and without heroes, selected P98, selected score at split 50, mean gain over splits 1–50, retrospective archive and cell-specific effects. Intervals are pointwise exploratory. First passage is the first confirmed selected score at least 5% above the same campaign's initial selected score. Report fraction reached and mean time capped at 50, including non-crossers. Scores can regress after crossing.

- 32 seeds × (aligned vs hidden event) × (strong vs weak control) × (low vs high noise) × 9 arms. Each seed shares coefficients and exogenous draws across its eight cells. No selection using privileged performance.
- DOE of 64 distinct recipes plus 16 repeat wafers. 50 batches of four. 50 performance readings and ten sites × ten physical readings per wafer, including BO arms which ignore physical readings. One adaptive repeat at most per batch, charged against four slots.
- Independent retrospective screen bank of 32 wafers and confirmation bank of 128, shared across arms per world. Neither drives the policies. All comparisons use confirmation scores.
- Fixed settings and methods in rpd_v6. No parameter tuning or early stopping on these seeds. If a correctness defect requires a change, document the change and use fresh seeds for any revised claim.
