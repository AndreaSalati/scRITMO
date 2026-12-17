# Open points

Known issues that were left alone during the cleanup of December 2026 (branch
`refactor-simulations`). Fixing the first three changes results, so each needs a decision.

## Would change results

### 1. The phase prior of the published fits was stronger than `k_beta` says (code fixed)
- **What it was:** in `Scritmo.forward` the log prior on the gene phases was multiplied by the
  number of grid points (`n_theta`) and added once per minibatch, while each cell counts once.
  The effective concentration was about 290 to 6,900 instead of 2 in the paper fits.
- **Now:** the prior counts once over all cells, for any `n_theta` and batch size.
- **To reproduce the paper:** `Scritmo.legacy_phase_prior = True` before the fit. The scripts of
  `context_repo/experiments` need this line. Models saved before the fix keep the old strength.
- **To decide:** the manuscript gives κ = 2 (`2_results.tex`, `3_method.tex`) and κ = 5 for
  smFISH (`3_method.tex`). Either the text describes the real strength, or the fits are redone.

### 2. Benjamini-Hochberg correction without the monotone step
- **Where:** `benjamini_hochberg_correction` in `src/scritmo/glm.py`.
- **What:** adjusted p values are `p * n / rank`, without the running minimum from the largest
  p value down.
- **Effect:** some adjusted p values are too large, so fewer genes can pass a threshold than
  with the standard method. Never more.
- **To decide:** whether to fix it. The column is `pvalue_correctedBH`; in `context_repo` it
  is used by `nb/MAMMAL/params_g_loop.py` and `nb/_FIGURES_marimo/TABLE_genes.py`, among others.

### 3. The batch prior is ignored in the final phase posterior
- **Where:** `Scritmo._phase_posteriors` in `src/scritmo/ml/model/scritmo.py`.
- **What:** with `batch`, training uses a phase prior per batch, but the final posterior of each
  cell is the likelihood alone.
- **Effect:** none without `batch`. With it, the reported phases do not use the prior the model
  was trained with.

## Limits to know about

### 4. A panel sum that the library size check cannot see
- **Where:** `src/scritmo/library_size.py`.
- **What:** if the sum over a larger panel is passed by hand (say 200 genes, of which 15 are
  modelled), the modelled genes hold a small share of it and the fit accepts it.
- **What to do:** always pass the genome wide depth.

### 5. Small errors in saved gene tables
- The `phase` column of a `Beta` table comes from a grid of 1000 points, so it is off by up to
  0.006 rad (0.02 h) from `arctan2(b_1, a_1)`. `Scritmo.from_params_g` starts from that column.
- With the default `log_amp_fn="logit"` the starting amplitude cannot be below 0.01.

### 6. Parts without tests against published results
TEMPO comparison, unspliced analyses, smFISH grid results, figure notebooks, the other depths
and conditions of Fig. 1, and the Drosophila gene tables (no published file to compare with).

### 7. Not cleaned yet
`simulations/plot.py`, `simulations/simulation_plot.py`, and `desync/estimate.py`, where one long
function handles all the estimators. The code in `ml/misc/svi/` does not run.

## Bayesian engines (`engine="svi"`, `"nuts"`)

- **NUTS needs longer runs on difficult gene sets.** With gene parameters drawn from the
  priors (many genes almost flat), 11 of 16 fits with the default settings gave fewer than
  100 effective draws and 6 gave R-hat above 1.05. The fit warns when this happens.
- **SVI intervals are too narrow with few cells.** Same simulations, 300 cells, depth 3,000:
  the 95% intervals contain the true amplitude 82% of the time and the true phase 87%
  (NUTS: 93% and 97%). With 2,000 cells, depth 10,000: 90% and 86% (NUTS: 93% and 86%,
  8 data sets only).
- The sigma_bio interval holds the uncertainty of the gene parameters, not the sampling
  noise of having few cells.
- Not supported: unspliced data, known cell phases, `entropy_factor`.
