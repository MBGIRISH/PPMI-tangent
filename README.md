# PPMI: Does Tangent-Space Connectivity Generalize Beyond ABIDE?

## Conclusion
**Underpowered and inconclusive — NOT evidence against the ABIDE finding.** Applying the frozen ABIDE-I tangent-space logistic regression pipeline (adapted cleanly for the available atlases and sample size) to PPMI (`113` PD vs `15` HC) yields `61.03%` mean AUC (`[25.94%, 91.12%]` 95% split interval) for **Model A** (`Schaefer-100 Tangent + LR`), which is indistinguishable from the 200-permutation null (`p_perm = 0.1642` AUC, `p_perm = 0.1542` balanced accuracy). Neither Tangent LR nor Pearson LR separates cleanly on either PD vs HC or the secondary PD vs Prodromal (`113` vs `53`) task.

### Why Inconclusive
- **Only 15 Healthy Controls (~3 per test fold):** Severe `7.53:1` imbalance (`113` PD vs `15` HC) yields `~26–91%` 95% AUC intervals across the 100 repeated 5-fold splits and leaves Model A indistinguishable from chance (`p_perm = 0.16`).
- **No metadata for confound checks:** The dataset release includes no `age`, `sex`, `site/scanner`, `visit`, or `TR` metadata, preventing site/confound verification.
- **Schaefer-100 standing in for CC200:** `cc200` is absent from the release and raw 4D NIfTI volumes are not available, so `schaefer100` (`100` ROIs) stands in as the functional atlas alongside `AAL116` (`116` ROIs).
- **Preprocessing defined by the source benchmark:** Connectivity was computed from the benchmark's pre-extracted `*_features_timeseries.mat` (`np.corrcoef` + `shrink=0.01`; ignoring stored Ledoit-Wolf `*_correlation_matrix.mat`) rather than directly from raw BOLD scans.

---

## Summary Results (100 Splits = Repeated Stratified 5-Fold × 20, `seed=41`)

| Task | Model | AUC [95% interval] | Balanced Acc [95% interval] | Sensitivity | Specificity |
|---|---|---|---|---:|---:|
| PD vs HC (113 vs 15, frozen) | Majority (all PD) | 50.00% [50.00, 50.00] | 50.00% [50.00, 50.00] | 100.00% | 0.00% |
| PD vs HC (113 vs 15, frozen) | **A**: Tangent LR (Schaefer-100) | 61.03% [25.94, 91.12] | 58.67% [24.89, 86.36] | 56.67% | 60.67% |
| PD vs HC (113 vs 15, frozen) | **B**: Pearson LR (Schaefer-100) | 61.60% [33.81, 81.82] | 61.75% [31.78, 82.61] | 49.83% | 73.67% |
| PD vs HC (113 vs 15, frozen) | **C**: Tangent LR (AAL-116) | 59.54% [26.50, 88.92] | 57.10% [27.81, 82.23] | 57.86% | 56.33% |
| PD vs HC (113 vs 15, frozen) | **D**: Pearson LR (AAL-116) | 59.98% [35.33, 78.64] | 62.19% [37.26, 80.43] | 46.38% | 78.00% |
| PD vs HC (`class_weight="balanced"`, dev.) | **A_bal**: Tangent LR (Schaefer-100) | 61.12% [26.50, 91.12] | 58.92% [24.89, 86.36] | 54.17% | 63.67% |
| PD vs HC (`class_weight="balanced"`, dev.) | **B_bal**: Pearson LR (Schaefer-100) | 63.45% [31.88, 84.13] | 63.31% [34.06, 82.23] | 48.95% | 77.67% |
| PD vs Prodromal (113 vs 53, frozen) | **A**: Tangent LR (Schaefer-100) | 60.34% [43.68, 76.09] | 57.66% [42.27, 72.73] | 64.85% | 50.47% |
| PD vs Prodromal (113 vs 53, frozen) | **B**: Pearson LR (Schaefer-100) | 62.04% [43.91, 77.78] | 55.20% [40.66, 68.18] | 56.92% | 53.48% |

Full tables, paired split comparisons, sensitivity models (`C_bal`, `D_bal`, secondary `C`, `D`), and 200-permutation stats: [results/ppmi_summary.md](results/ppmi_summary.md).

---

## Repository Structure
- [FROZEN_SETTINGS.md](FROZEN_SETTINGS.md) — frozen ABIDE-I pipeline parameters copied from `BrainPromptPlus-new`
- [DATA_SOURCE.md](DATA_SOURCE.md) — provenance and file inventory of `/Users/mbgirish/Downloads/ppmi`
- [DEVIATIONS.md](DEVIATIONS.md) — pre-specified adaptations for PPMI (`schaefer100`, 5×20 CV, inner 3-fold CV, `balanced` sensitivity)
- `scripts/` — `01_inventory_ppmi.py`, `02_build_cohort.py`, `03_prepare_splits_and_features.py`, `04_run_ppmi_tangent.py`
- `results/` — `ppmi_summary.md`, `summary_ppmi.csv`, `summary_ppmi_comparisons.csv`, `summary_ppmi_permutation.csv`
- `cohort/`, `data/` — local gitignored PPMI cohort tables, splits, and correlation caches (never committed per DUA)

---

## Data Source Citation
Preprocessed multi-atlas PPMI time-series dataset (`ppmi_v2.zip`, University of Auckland Figshare item `49014367`), published with:
- Xu et al., *NeurIPS 2023 Datasets & Benchmarks* ([Paper PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/44e3a3115ca26e5127851acd0cedd0d9-Paper-Datasets_and_Benchmarks.pdf)), and linked from [BrainPrompt+](https://github.com/AngusMonroe/BrainPromptPlus).
