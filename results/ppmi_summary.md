# PPMI Generalization Report (`results/ppmi_summary.md`)

## Conclusion

**Underpowered and inconclusive — NOT evidence against the ABIDE finding.** On this PPMI cohort (`113` PD vs `15` HC), Model A (`Schaefer-100 Tangent + LR`) reaches `61.03%` mean AUC (`[25.94%, 91.12%]` 95% split interval) and is statistically indistinguishable from the 200-permutation null (`p_perm = 0.1642` for AUC, `p_perm = 0.1542` for balanced accuracy). In paired comparisons over the 100 splits, Tangent LR does not outperform Pearson LR on either task, and all linear models show wide uncertainty intervals.

### Why Inconclusive
- **Only 15 Healthy Controls (~3 HC per test fold):** With `113` PD vs `15` HC (`7.53:1` imbalance), each 5-fold test split has only `3` HC subjects, producing `~26–91%` 95% AUC intervals across splits (`0–100%` specificity swings) and severely limiting statistical power (`p_perm = 0.16`).
- **No metadata for confound checks:** The dataset release contains no clinical, demographic, or acquisition CSVs (`age`, `sex`, `site/scanner`, `visit`, `TR` are absent), making it impossible to verify whether diagnosis groups are balanced or confounded by site/scanner or demographics.
- **Schaefer-100 standing in for CC200:** The frozen ABIDE atlas (`cc200`) is absent and raw 4D NIfTI volumes are not provided, so `schaefer100` (`100` functional ROIs) was used as a stand-in alongside `AAL116`.
- **Preprocessing defined by the source benchmark:** Time series (`*_features_timeseries.mat`) were pre-extracted upstream with fixed choices outside our control, rather than matching our C-PAC (`filt_noglobal`, band-pass, no GSR) ABIDE pipeline directly from raw BOLD scans.

---

## Protocol & Deviations Summary
- **Data source:** Preprocessed `.mat` ROI time series from `/Users/mbgirish/Downloads/ppmi` (`*_features_timeseries.mat`, sample Pearson correlation + `shrink=0.01`, matching [FROZEN_SETTINGS.md](../FROZEN_SETTINGS.md); stored Ledoit-Wolf `*_correlation_matrix.mat` ignored).
- **Evaluation:** Repeated stratified 5-fold CV × 20 repeats (**100 splits**, `seed=41`, saved in `data/splits_pd_hc.json`); tangent reference, `StandardScaler`, and `C` (inner 3-fold stratified CV, `seed=0`) fitted on training splits only. Intervals show empirical 95% intervals (`[2.5th, 97.5th]` percentiles across the 100 splits).
- **Deviations (see [DEVIATIONS.md](../DEVIATIONS.md)):** Schaefer-100 replaces CC200; 5-fold × 20 repeats replaces 10-fold CV; inner 3-fold replaces 5-fold CV; sensitivity analysis tests `class_weight="balanced"`.

---

## 1. Primary Task: PD (1, N=113) vs HC (0, N=15) — Frozen (`class_weight=None`)

| Model | AUC [95% interval] | Balanced Acc [95% interval] | Sensitivity [95% interval] | Specificity [95% interval] | Acc (mean) |
|---|---|---|---|---|---:|
| Majority_All_PD | 50.00% [50.00, 50.00] | 50.00% [50.00, 50.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 88.28% |
| A_Tangent_LR_Schaefer100 | 61.03% [25.94, 91.12] | 58.67% [24.89, 86.36] | 56.67% [39.13, 75.68] | 60.67% [0.00, 100.00] | 57.15% |
| B_Pearson_LR_Schaefer100 | 61.60% [33.81, 81.82] | 61.75% [31.78, 82.61] | 49.83% [30.43, 68.91] | 73.67% [33.33, 100.00] | 52.62% |
| C_Tangent_LR_AAL116 | 59.54% [26.50, 88.92] | 57.10% [27.81, 82.23] | 57.86% [34.78, 78.26] | 56.33% [0.00, 100.00] | 57.70% |
| D_Pearson_LR_AAL116 | 59.98% [35.33, 78.64] | 62.19% [37.26, 80.43] | 46.38% [30.43, 65.22] | 78.00% [33.33, 100.00] | 50.09% |

### Paired Comparisons Over 100 Splits (Primary PD vs HC, Unweighted)
> *Note: `p_ttest` and `p_wilcoxon` below are **descriptive only** because the 100 splits from repeated CV are overlapping and not independent.*

| Comparison | Metric | Mean Diff (A − other) | Wins (`A > other`) | Ties | `p_t` (descriptive) | `p_W` (descriptive) |
|---|---|---:|---:|---:|---:|---:|
| A_vs_B (unweighted) | auc | -0.57% | 45/100 (45.0%) | 3 | 0.7121 | 0.6399 |
| A_vs_B (unweighted) | bal_acc | -3.08% | 43/100 (43.0%) | 6 | 0.0833 | 0.1388 |
| A_vs_B (unweighted) | sensitivity | +6.84% | 63/100 (63.0%) | 20 | 0.0000 | 0.0000 |
| A_vs_B (unweighted) | specificity | -13.00% | 14/100 (14.0%) | 43 | 0.0001 | 0.0000 |
| A_vs_C (unweighted) | auc | +1.50% | 48/100 (48.0%) | 2 | 0.2939 | 0.3970 |
| A_vs_C (unweighted) | bal_acc | +1.57% | 57/100 (57.0%) | 5 | 0.2574 | 0.2277 |
| A_vs_C (unweighted) | sensitivity | -1.19% | 45/100 (45.0%) | 9 | 0.3721 | 0.4996 |
| A_vs_C (unweighted) | specificity | +4.33% | 26/100 (26.0%) | 55 | 0.1017 | 0.1851 |

### Label-Permutation Test for Model A (200 Permutations, Same 100 Repeated-CV Splits)
- **AUC:** Observed = **61.03%** vs Null = 50.97 ± 10.59% (95th pct = 68.26%, max = 77.00%), **`p_perm = 0.1642`**
- **Balanced Accuracy:** Observed = **58.67%** vs Null = 50.90 ± 7.78% (95th pct = 63.47%, max = 73.65%), **`p_perm = 0.1542`**
- **Exact SVD equivalence check:** `max|AUC_full - AUC_svd| = 0.000e+00`, `max|BAL_full - BAL_svd| = 0.000e+00`.

---

## 2. Sensitivity Analysis (Deviation): PD vs HC with `class_weight="balanced"`

| Model | AUC [95% interval] | Balanced Acc [95% interval] | Sensitivity [95% interval] | Specificity [95% interval] | Acc (mean) |
|---|---|---|---|---|---:|
| A_Tangent_LR_Schaefer100_balanced | 61.12% [26.50, 91.12] | 58.92% [24.89, 86.36] | 54.17% [34.78, 75.68] | 63.67% [0.00, 100.00] | 55.28% |
| B_Pearson_LR_Schaefer100_balanced | 63.45% [31.88, 84.13] | 63.31% [34.06, 82.23] | 48.95% [28.77, 68.18] | 77.67% [33.33, 100.00] | 52.32% |
| C_Tangent_LR_AAL116_balanced | 59.25% [26.50, 89.64] | 57.69% [28.87, 81.82] | 54.71% [33.23, 77.79] | 60.67% [0.00, 100.00] | 55.42% |
| D_Pearson_LR_AAL116_balanced | 60.40% [33.33, 82.61] | 63.69% [35.09, 80.01] | 46.04% [28.15, 66.77] | 81.33% [33.33, 100.00] | 50.18% |

| Comparison | Metric | Mean Diff (A − other) | Wins (`A > other`) | Ties | `p_t` (descriptive) | `p_W` (descriptive) |
|---|---|---:|---:|---:|---:|---:|
| A_vs_B (balanced) | auc | -2.33% | 42/100 (42.0%) | 3 | 0.1127 | 0.1005 |
| A_vs_B (balanced) | bal_acc | -4.39% | 37/100 (37.0%) | 3 | 0.0074 | 0.0085 |
| A_vs_B (balanced) | sensitivity | +5.21% | 55/100 (55.0%) | 14 | 0.0002 | 0.0002 |
| A_vs_B (balanced) | specificity | -14.00% | 12/100 (12.0%) | 43 | 0.0000 | 0.0000 |
| A_vs_C (balanced) | auc | +1.87% | 52/100 (52.0%) | 2 | 0.1912 | 0.2693 |
| A_vs_C (balanced) | bal_acc | +1.23% | 52/100 (52.0%) | 7 | 0.4159 | 0.2356 |
| A_vs_C (balanced) | sensitivity | -0.54% | 42/100 (42.0%) | 15 | 0.6903 | 0.9563 |
| A_vs_C (balanced) | specificity | +3.00% | 29/100 (29.0%) | 48 | 0.2945 | 0.4543 |

---

## 3. Secondary Task: PD (1, N=113) vs Prodromal (0, N=53) — Frozen (`class_weight=None`)

| Model | AUC [95% interval] | Balanced Acc [95% interval] | Sensitivity [95% interval] | Specificity [95% interval] | Acc (mean) |
|---|---|---|---|---|---:|
| Majority_All_PD | 50.00% [50.00, 50.00] | 50.00% [50.00, 50.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 68.07% |
| A_Tangent_LR_Schaefer100 | 60.34% [43.68, 76.09] | 57.66% [42.27, 72.73] | 64.85% [39.98, 86.67] | 50.47% [20.00, 80.00] | 60.31% |
| B_Pearson_LR_Schaefer100 | 62.04% [43.91, 77.78] | 55.20% [40.66, 68.18] | 56.92% [40.91, 73.91] | 53.48% [23.45, 72.73] | 55.82% |
| C_Tangent_LR_AAL116 | 61.13% [43.83, 79.26] | 58.20% [45.24, 72.73] | 67.48% [46.58, 84.89] | 48.91% [20.00, 80.00] | 61.59% |
| D_Pearson_LR_AAL116 | 61.74% [41.61, 78.92] | 55.71% [43.18, 70.81] | 59.10% [44.42, 78.26] | 52.32% [27.27, 72.73] | 56.99% |

| Comparison | Metric | Mean Diff (A − other) | Wins (`A > other`) | Ties | `p_t` (descriptive) | `p_W` (descriptive) |
|---|---|---:|---:|---:|---:|---:|
| A_vs_B (unweighted) | auc | -1.70% | 38/100 (38.0%) | 2 | 0.0192 | 0.0153 |
| A_vs_B (unweighted) | bal_acc | +2.46% | 51/100 (51.0%) | 7 | 0.0051 | 0.0213 |
| A_vs_B (unweighted) | sensitivity | +7.93% | 69/100 (69.0%) | 10 | 0.0000 | 0.0000 |
| A_vs_B (unweighted) | specificity | -3.01% | 37/100 (37.0%) | 13 | 0.0540 | 0.0288 |
| A_vs_C (unweighted) | auc | -0.79% | 47/100 (47.0%) | 0 | 0.1890 | 0.3723 |
| A_vs_C (unweighted) | bal_acc | -0.54% | 44/100 (44.0%) | 7 | 0.4879 | 0.7566 |
| A_vs_C (unweighted) | sensitivity | -2.63% | 34/100 (34.0%) | 14 | 0.0191 | 0.0112 |
| A_vs_C (unweighted) | specificity | +1.56% | 42/100 (42.0%) | 30 | 0.1667 | 0.2151 |

---

## 4. Data Source Citation
- **Benchmark paper:** Xu et al., *NeurIPS 2023 Datasets & Benchmarks* ([Paper PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/44e3a3115ca26e5127851acd0cedd0d9-Paper-Datasets_and_Benchmarks.pdf)), also linked from [BrainPrompt+](https://github.com/AngusMonroe/BrainPromptPlus).
- **Distribution archive:** University of Auckland Figshare item `49014367` (`ppmi_v2.zip`).
