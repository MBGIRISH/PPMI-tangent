# Deviations from `FROZEN_SETTINGS.md` (PPMI Adaptation)

Because `/Users/mbgirish/Downloads/ppmi` provides pre-extracted `.mat` ROI time series without CC200, without raw 4D NIfTIs, without clinical/site metadata, and with only 15 Healthy Controls (`113 PD vs 15 HC`), the following pre-specified deviations from `FROZEN_SETTINGS.md` apply to Step 3:

1. **Atlases (`schaefer100` & `AAL116` instead of `cc200`):**
   - `cc200` cannot be extracted because no 4D NIfTI volumes are available.
   - `schaefer100` (100 functional ROIs -> `5,050` tangent / `4,950` Pearson features) stands in as the primary functional parcellation, alongside `AAL116` (116 ROIs -> `6,786` tangent / `6,670` Pearson features), matching an atlas also evaluated in ABIDE.
   - Connectivity is still computed strictly from `*_features_timeseries.mat` via `np.corrcoef(ts.T)` + `make_spd(..., shrink=0.01)` (the stored Ledoit-Wolf `*_correlation_matrix.mat` files are ignored).

2. **Outer CV Scheme (`RepeatedStratifiedKFold(5, 20, random_state=41)` instead of single 10-fold `StratifiedKFold(10, 0)`):**
   - With only `15` HC subjects, 10-fold CV leaves only 1–2 HC per test fold. Repeated stratified 5-fold CV (20 repeats = 100 splits, `seed=41`) gives 3 HC per test fold on PD vs HC (`22–23` PD + `3` HC = `25–26` test subjects per split) and averages across 20 random partitions.
   - Stratification is by `label` only (no `site` metadata exists).
   - Splits are saved to `data/splits_pd_hc.json` (and `data/splits_pd_prodromal.json` for secondary task).

3. **Inner CV (`StratifiedKFold(3, 0)` instead of `StratifiedKFold(5, 0)`):**
   - Each 5-fold training split contains only `12` HC subjects (`90` PD). Using 3 inner folds gives `4` HC per inner validation fold while keeping `SEED=0` from `FROZEN_SETTINGS.md`.

4. **Sensitivity Analysis (`class_weight="balanced"`):**
   - Primary models A–D keep frozen `class_weight=None`. Because PD vs HC has a `7.53:1` class imbalance (`113` vs `15`), models A–D are additionally run with `class_weight="balanced"` and explicitly reported as a sensitivity deviation.

5. **Primary Metrics & Statistical Notes:**
   - Emphasizes threshold-free probability **AUC**, **balanced accuracy**, **sensitivity** (PD recall), and **specificity** (HC/prodromal recall), reported as mean and empirical 95% interval (`[2.5th, 97.5th]` percentile across the 100 splits), alongside the all-PD majority baseline (`balanced_accuracy = 50.0%`, `AUC = 50.0%`).
   - Paired differences (`A vs B`, `A vs C`) report mean diff, fraction of wins across 100 splits, and *descriptive* paired `t`-test / Wilcoxon `p`-values (not valid inferential `p`-values due to overlapping repeated-CV splits).
   - Formal statistical significance for Model A is tested via a **200-permutation label-randomization test** using the exact same 100 repeated-CV splits.

6. **Secondary Task:**
   - Evaluates **PD (`1`, N=113) vs Prodromal (`0`, N=53)** (`N=166`) using the identical four models A–D, shrinkage, scaler, `C_GRID`, and `5×20` repeated stratified CV (`seed=41`).
