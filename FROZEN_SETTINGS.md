# Frozen ABIDE-I Settings (Copied Verbatim from `/Users/mbgirish/BrainPromptPlus-new`)

These settings are frozen from the ABIDE-I CC200 tangent-space logistic regression pipeline (Part 1 reference: **70.66% ± 5.27% ACC / 77.63% ± 5.95% AUC** on N=962; Part 2 `A02_Tangent_LR_trainval`: **70.56% ± 5.66% ACC / 77.37% ± 5.99% AUC**). **No retuning on PPMI.**

---

## 1. Source Files Read
- `/Users/mbgirish/BrainPromptPlus-new/scripts/run_atlas_comparison_962.py` (exact script that produced `70.66% / 77.63%` in `summary_atlas_comparison_962.csv`)
- `/Users/mbgirish/BrainPromptPlus-new/linear_baselines.py` (`make_spd`, `C_GRID`, `SEED`, fold construction, pipeline definitions)
- `/Users/mbgirish/BrainPromptPlus-new/part2/features.py` (per-fold Riemannian feature extraction)
- `/Users/mbgirish/BrainPromptPlus-new/part2/linear_branch.py` (`fit_tangent_lr` with `Pipeline` + `upper(T)`)
- `/Users/mbgirish/BrainPromptPlus-new/scripts/map_cc200_and_generate_roi_prompts.py` (CC200 atlas source)

---

## 2. Exact Frozen Protocol & Hyperparameters

| Component | Exact ABIDE Setting |
|---|---|
| **ROI Atlas** | Craddock 2012 `cc200` (200 ROIs): `nilearn.datasets.fetch_atlas_craddock_2012()` -> `tcorr05_2level_all.nii.gz`, volume index `19` (`[…, 19]`, parcels `1..200`, matching `/Users/mbgirish/BrainPromptPlus-new/data/cc200_coordinates.csv`). *(For cross-atlas check only: AAL116 = `nilearn.datasets.fetch_atlas_aal()`.)* |
| **Preprocessing philosophy (ABIDE reference)** | Band-pass filtered (`0.01–0.1 Hz`), **no global signal regression (no GSR)** (C-PAC `filt_noglobal`). |
| **Correlation matrix** | Per-subject ROI time series `ts` shape `(T, 200)` -> `C = np.corrcoef(ts.T)`, `np.nan_to_num(C)`, `np.fill_diagonal(C, 1.0)`, `float64` `(200, 200)`. |
| **SPD shrinkage** | `make_spd(mats, shrink=0.01)`: `(1.0 - 0.01) * mats + 0.01 * np.eye(n_rois)[None]`. |
| **Tangent space** | `pyriemann.tangentspace.TangentSpace(metric="riemann")` (AIRM Riemannian Fréchet mean `C_ref` + log map `T_i = logm(C_ref^{-1/2} S_i C_ref^{-1/2})`). |
| **Split used for tangent `C_ref` & `StandardScaler`** | **Part 1 protocol (`70.66% / 77.63%`)**: `C_ref` and `StandardScaler` fitted on **outer `train + val` split only** (90% of data per fold; `test` split strictly unseen). *(Note: in `run_atlas_comparison_962.py`, `TangentSpace` and `StandardScaler` are fitted once on `train+val` outside `GridSearchCV`; in `linear_baselines.py` / `part2/linear_branch.py`, `StandardScaler`—and optionally `TangentSpace`—are inside `Pipeline` within `GridSearchCV`.)* |
| **Vectorization** | Upper triangle **including main diagonal** with `sqrt(2)` off-diagonal weighting (`pyriemann.tangentspace.TangentSpace.transform` / `pyriemann.utils.tangentspace.upper`): `200 * 201 / 2 = 20,100` features (`6,786` for AAL116). |
| **Pearson baseline (comparison)** | Strict upper triangle (`k=1`, excluding diagonal) + Fisher *z*: `np.arctanh(np.clip(v, -0.999999, 0.999999))` -> `19,900` features for CC200, followed by `StandardScaler` + same L2 LR + same `C_GRID`. |
| **Scaler** | `sklearn.preprocessing.StandardScaler()` (zero mean, unit variance, default params). |
| **Classifier** | `sklearn.linear_model.LogisticRegression(penalty="l2", max_iter=5000, solver="liblinear")` |
| **Class weights** | `None` (default unweighted binary cross-entropy). |
| **Regularization `C` grid** | `C_GRID = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1.0]` (11 values). |
| **Inner CV (tuning `C`)** | `GridSearchCV(..., scoring="roc_auc", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0))`. |
| **Outer CV folds** | 10-fold stratified CV (`n_splits=10, shuffle=True, random_state=0`), stratified by `site + label` (`SITE_ID_label`, merging strata with `< 10` subjects into `small_<label>`). |
| **Random seeds** | `SEED = 0` (`StratifiedKFold` outer split + inner 5-fold CV). |
| **Prediction & Metrics** | Probability `p = clf.predict_proba(X_test)[:, 1]`, hard prediction `(p >= 0.5).astype(int)`. Metrics per fold (reported as 10-fold `mean ± SD`): `acc`, `bal_acc`, `auc` (`roc_auc_score(y, p)`), `f1` (binary, `pos_label=1`, `zero_division=0`), `best_C`. Paired comparison (`Tangent LR` vs `Pearson LR`): paired `t`-test + Wilcoxon signed-rank over the 10 folds. |

---

## 3. Environment Versions Verified on Machine
- `numpy == 2.0.2`
- `scipy == 1.13.1`
- `scikit-learn == 1.6.1`
- `pyriemann == 0.11`
- `nilearn == 0.12.1`
- `pandas == 2.3.3`
