"""Step 3: Run frozen ABIDE Tangent/Pearson LR evaluation on PPMI (Primary PD vs HC,
balanced sensitivity deviation, 200-permutation test on Model A, Secondary PD vs Prodromal).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
import warnings

warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
from pyriemann.tangentspace import TangentSpace
from scipy.stats import ttest_rel, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Frozen settings from FROZEN_SETTINGS.md
SHRINK = 0.01
INNER_SEED = 0
INNER_FOLDS = 3  # Adapted from 5 -> 3 per DEVIATIONS.md due to 15 HC (12 in train split)
C_GRID = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1.0]


def make_spd(mats: np.ndarray, shrink: float = SHRINK) -> np.ndarray:
    n = mats.shape[1]
    return (1.0 - shrink) * mats + shrink * np.eye(n, dtype=np.float64)[None]


def pearson_vec(mats: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(mats.shape[1], k=1)
    v = mats[:, iu[0], iu[1]]
    return np.arctanh(np.clip(v, -0.999999, 0.999999))


def prepare_split_representations(
    corr_mats: np.ndarray,
    splits: list[dict],
    mode: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Precompute leak-free `(X_tr_scaled, X_te_scaled)` fitted strictly on each split's train set."""
    if mode == "tangent":
        spd_mats = make_spd(corr_mats, shrink=SHRINK)
        reps = []
        for sp in splits:
            tr, te = sp["train"], sp["test"]
            ts_model = TangentSpace(metric="riemann")
            X_tr_raw = ts_model.fit_transform(spd_mats[tr])
            X_te_raw = ts_model.transform(spd_mats[te])
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr_raw)
            X_te = scaler.transform(X_te_raw)
            reps.append((X_tr, X_te))
        return reps
    if mode == "pearson":
        p_all = pearson_vec(corr_mats)
        reps = []
        for sp in splits:
            tr, te = sp["train"], sp["test"]
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(p_all[tr])
            X_te = scaler.transform(p_all[te])
            reps.append((X_tr, X_te))
        return reps
    raise ValueError(f"Unknown mode: {mode}")


def eval_models_on_reps(
    reps: list[tuple[np.ndarray, np.ndarray]],
    splits: list[dict],
    y: np.ndarray,
    class_weight: str | None = None,
) -> pd.DataFrame:
    """Run inner-CV C selection + LR evaluation on each split using frozen settings."""
    rows = []
    for sp, (X_tr, X_te) in zip(splits, reps):
        tr, te = sp["train"], sp["test"]
        search = GridSearchCV(
            LogisticRegression(penalty="l2", max_iter=5000, solver="liblinear", class_weight=class_weight),
            {"C": C_GRID},
            scoring="roc_auc",
            cv=StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=INNER_SEED),
            n_jobs=1,
        )
        search.fit(X_tr, y[tr])
        p = search.predict_proba(X_te)[:, 1]
        pred = (p >= 0.5).astype(int)
        y_te = y[te]
        rows.append({
            "split_id": sp["split_id"],
            "repeat": sp["repeat"],
            "fold": sp["fold"],
            "auc": float(roc_auc_score(y_te, p) * 100.0),
            "bal_acc": float(balanced_accuracy_score(y_te, pred) * 100.0),
            "sensitivity": float(recall_score(y_te, pred, pos_label=1, zero_division=0) * 100.0),
            "specificity": float(recall_score(y_te, pred, pos_label=0, zero_division=0) * 100.0),
            "acc": float(accuracy_score(y_te, pred) * 100.0),
            "f1": float(f1_score(y_te, pred, pos_label=1, zero_division=0) * 100.0),
            "best_C": float(search.best_params_["C"]),
        })
    return pd.DataFrame(rows)


def compute_majority_baseline(splits: list[dict], y: np.ndarray) -> pd.DataFrame:
    """All-PD majority baseline per split."""
    rows = []
    for sp in splits:
        y_te = y[sp["test"]]
        pred = np.ones_like(y_te)
        p = np.ones(len(y_te), dtype=np.float64)
        rows.append({
            "split_id": sp["split_id"],
            "repeat": sp["repeat"],
            "fold": sp["fold"],
            "auc": float(roc_auc_score(y_te, p) * 100.0),
            "bal_acc": float(balanced_accuracy_score(y_te, pred) * 100.0),
            "sensitivity": float(recall_score(y_te, pred, pos_label=1, zero_division=0) * 100.0),
            "specificity": float(recall_score(y_te, pred, pos_label=0, zero_division=0) * 100.0),
            "acc": float(accuracy_score(y_te, pred) * 100.0),
            "f1": float(f1_score(y_te, pred, pos_label=1, zero_division=0) * 100.0),
            "best_C": np.nan,
        })
    return pd.DataFrame(rows)


def summarize_df(df: pd.DataFrame, task: str, model: str, class_weight_label: str) -> dict:
    """Summarize metrics across splits with mean, SD, and empirical 95% interval [p2.5, p97.5]."""
    out = {
        "task": task,
        "model": model,
        "class_weight": class_weight_label,
        "n_splits": int(len(df)),
    }
    for col in ("auc", "bal_acc", "sensitivity", "specificity", "acc", "f1"):
        v = df[col].to_numpy(dtype=np.float64)
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[f"{col}_mean"] = float(np.mean(v))
        out[f"{col}_std"] = float(np.std(v, ddof=1))
        out[f"{col}_ci95_lo"] = float(lo)
        out[f"{col}_ci95_hi"] = float(hi)
    return out


def compare_pair(df_a: pd.DataFrame, df_b: pd.DataFrame, task: str, label: str) -> list[dict]:
    """Paired differences across the 100 splits (p-values explicitly descriptive only)."""
    rows = []
    for metric in ("auc", "bal_acc", "sensitivity", "specificity"):
        a = df_a[metric].to_numpy(dtype=np.float64)
        b = df_b[metric].to_numpy(dtype=np.float64)
        diff = a - b
        wins = int(np.sum(diff > 1e-12))
        ties = int(np.sum(np.abs(diff) <= 1e-12))
        if np.allclose(diff, 0.0, atol=1e-12):
            p_t, p_w = 1.0, 1.0
        else:
            _, p_t = ttest_rel(a, b)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    _, p_w = wilcoxon(a, b, zero_method="wilcox")
                except ValueError:
                    p_w = 1.0
        rows.append({
            "task": task,
            "comparison": label,
            "metric": metric,
            "mean_diff": float(np.mean(diff)),
            "win_frac": float(wins / len(diff)),
            "wins": wins,
            "ties": ties,
            "n_splits": int(len(diff)),
            "p_ttest_descriptive": float(p_t),
            "p_wilcoxon_descriptive": float(p_w),
        })
    return rows


# Globals for worker processes during 200-permutation test
_PERM_SVD_REPS: list[tuple[np.ndarray, np.ndarray]] | None = None
_PERM_SPLITS: list[dict] | None = None
_PERM_Y_BASE: np.ndarray | None = None


def _init_perm_worker(svd_reps, splits, y_base):
    global _PERM_SVD_REPS, _PERM_SPLITS, _PERM_Y_BASE
    _PERM_SVD_REPS = svd_reps
    _PERM_SPLITS = splits
    _PERM_Y_BASE = y_base


def _run_one_permutation(perm_id: int) -> dict:
    rng = np.random.default_rng(41 + perm_id)
    y_perm = rng.permutation(_PERM_Y_BASE)
    aucs = []
    bals = []
    n_valid = 0
    for sp, (Z_tr, Z_te) in zip(_PERM_SPLITS, _PERM_SVD_REPS):
        tr, te = sp["train"], sp["test"]
        y_tr = y_perm[tr]
        y_te = y_perm[te]

        if len(np.unique(y_te)) < 2 or min(np.bincount(y_tr, minlength=2)) < 2:
            continue

        n_inner = min(INNER_FOLDS, int(min(np.bincount(y_tr, minlength=2))))
        cv = StratifiedKFold(n_inner, shuffle=True, random_state=INNER_SEED)
        inner_folds = [
            (in_tr, in_va)
            for in_tr, in_va in cv.split(Z_tr, y_tr)
            if len(np.unique(y_tr[in_va])) == 2 and len(np.unique(y_tr[in_tr])) == 2
        ]
        if not inner_folds:
            continue

        mean_scores = []
        for c in C_GRID:
            fold_scores = []
            for in_tr, in_va in inner_folds:
                clf = LogisticRegression(C=c, penalty="l2", max_iter=5000, solver="liblinear")
                clf.fit(Z_tr[in_tr], y_tr[in_tr])
                p_va = clf.predict_proba(Z_tr[in_va])[:, 1]
                fold_scores.append(roc_auc_score(y_tr[in_va], p_va))
            mean_scores.append(float(np.mean(fold_scores)))
        best_c = C_GRID[int(np.argmax(mean_scores))]

        clf_full = LogisticRegression(C=best_c, penalty="l2", max_iter=5000, solver="liblinear")
        clf_full.fit(Z_tr, y_tr)
        p_te = clf_full.predict_proba(Z_te)[:, 1]
        pred_te = (p_te >= 0.5).astype(int)
        aucs.append(roc_auc_score(y_te, p_te) * 100.0)
        bals.append(balanced_accuracy_score(y_te, pred_te) * 100.0)
        n_valid += 1
    return {
        "perm_id": perm_id,
        "n_valid_splits": n_valid,
        "mean_auc": float(np.mean(aucs)),
        "mean_bal_acc": float(np.mean(bals)),
    }


def run_task(
    task_name: str,
    splits: list[dict],
    schaefer_corr: np.ndarray,
    aal_corr: np.ndarray,
    y: np.ndarray,
    include_balanced: bool = False,
) -> tuple[list[dict], list[dict], dict[str, pd.DataFrame], list[tuple[np.ndarray, np.ndarray]]]:
    """Run all 4 models A–D (and optional balanced sensitivity) on a task."""
    t0 = time.time()
    print(f"\n=== Preparing representations for {task_name} (N={len(y)}, splits={len(splits)}) ===")
    reps_map = {
        "A_Tangent_LR_Schaefer100": prepare_split_representations(schaefer_corr, splits, "tangent"),
        "B_Pearson_LR_Schaefer100": prepare_split_representations(schaefer_corr, splits, "pearson"),
        "C_Tangent_LR_AAL116": prepare_split_representations(aal_corr, splits, "tangent"),
        "D_Pearson_LR_AAL116": prepare_split_representations(aal_corr, splits, "pearson"),
    }
    print(f"Representations ready in {time.time() - t0:.2f}s")

    summary_rows = []
    comp_rows = []
    per_split_dfs: dict[str, pd.DataFrame] = {}

    # Majority-class baseline
    df_maj = compute_majority_baseline(splits, y)
    per_split_dfs["Majority_All_PD"] = df_maj
    summary_rows.append(summarize_df(df_maj, task_name, "Majority_All_PD", "majority"))

    data_dir = os.path.join(REPO_ROOT, "data")
    for m_name, reps in reps_map.items():
        t_m = time.time()
        df_m = eval_models_on_reps(reps, splits, y, class_weight=None)
        df_m.to_csv(os.path.join(data_dir, f"per_split_{task_name}_{m_name}.csv"), index=False)
        per_split_dfs[m_name] = df_m
        s_row = summarize_df(df_m, task_name, m_name, "none")
        summary_rows.append(s_row)
        print(
            f"[{task_name}] {m_name:26s}: "
            f"AUC={s_row['auc_mean']:.2f}% [{s_row['auc_ci95_lo']:.2f}, {s_row['auc_ci95_hi']:.2f}] | "
            f"BAL={s_row['bal_acc_mean']:.2f}% [{s_row['bal_acc_ci95_lo']:.2f}, {s_row['bal_acc_ci95_hi']:.2f}] | "
            f"SENS={s_row['sensitivity_mean']:.2f}% | SPEC={s_row['specificity_mean']:.2f}% "
            f"({time.time() - t_m:.1f}s)"
        )

    comp_rows.extend(compare_pair(
        per_split_dfs["A_Tangent_LR_Schaefer100"], per_split_dfs["B_Pearson_LR_Schaefer100"], task_name, "A_vs_B (unweighted)"
    ))
    comp_rows.extend(compare_pair(
        per_split_dfs["A_Tangent_LR_Schaefer100"], per_split_dfs["C_Tangent_LR_AAL116"], task_name, "A_vs_C (unweighted)"
    ))

    if include_balanced:
        bal_dfs = {}
        for m_name, reps in reps_map.items():
            t_m = time.time()
            b_name = f"{m_name}_balanced"
            df_b = eval_models_on_reps(reps, splits, y, class_weight="balanced")
            df_b.to_csv(os.path.join(data_dir, f"per_split_{task_name}_{b_name}.csv"), index=False)
            bal_dfs[m_name] = df_b
            s_row = summarize_df(df_b, f"{task_name}_sensitivity_balanced", b_name, "balanced")
            summary_rows.append(s_row)
            print(
                f"[{task_name} BAL] {b_name:26s}: "
                f"AUC={s_row['auc_mean']:.2f}% [{s_row['auc_ci95_lo']:.2f}, {s_row['auc_ci95_hi']:.2f}] | "
                f"BAL={s_row['bal_acc_mean']:.2f}% [{s_row['bal_acc_ci95_lo']:.2f}, {s_row['bal_acc_ci95_hi']:.2f}] | "
                f"SENS={s_row['sensitivity_mean']:.2f}% | SPEC={s_row['specificity_mean']:.2f}% "
                f"({time.time() - t_m:.1f}s)"
            )
        comp_rows.extend(compare_pair(
            bal_dfs["A_Tangent_LR_Schaefer100"], bal_dfs["B_Pearson_LR_Schaefer100"],
            f"{task_name}_sensitivity_balanced", "A_vs_B (balanced)"
        ))
        comp_rows.extend(compare_pair(
            bal_dfs["A_Tangent_LR_Schaefer100"], bal_dfs["C_Tangent_LR_AAL116"],
            f"{task_name}_sensitivity_balanced", "A_vs_C (balanced)"
        ))

    return summary_rows, comp_rows, per_split_dfs, reps_map["A_Tangent_LR_Schaefer100"]


def format_ci(row: dict, prefix: str) -> str:
    return (
        f"{row[f'{prefix}_mean']:.2f}% "
        f"[{row[f'{prefix}_ci95_lo']:.2f}, {row[f'{prefix}_ci95_hi']:.2f}]"
    )


def main() -> None:
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(res_dir, exist_ok=True)

    # Load primary PD vs HC data
    with open(os.path.join(data_dir, "splits_pd_hc.json")) as f:
        splits_p1 = json.load(f)
    schaefer_p1 = np.load(os.path.join(data_dir, "pd_hc_schaefer100_corr.npy"))
    aal_p1 = np.load(os.path.join(data_dir, "pd_hc_aal116_corr.npy"))
    y_p1 = np.load(os.path.join(data_dir, "pd_hc_labels.npy"))

    sum_p1, cmp_p1, dfs_p1, model_a_reps = run_task(
        "PD_vs_HC", splits_p1, schaefer_p1, aal_p1, y_p1, include_balanced=True
    )

    # Load secondary PD vs Prodromal data
    with open(os.path.join(data_dir, "splits_pd_prodromal.json")) as f:
        splits_p2 = json.load(f)
    schaefer_p2 = np.load(os.path.join(data_dir, "pd_prodromal_schaefer100_corr.npy"))
    aal_p2 = np.load(os.path.join(data_dir, "pd_prodromal_aal116_corr.npy"))
    y_p2 = np.load(os.path.join(data_dir, "pd_prodromal_labels.npy"))

    sum_p2, cmp_p2, dfs_p2, _ = run_task(
        "PD_vs_Prodromal", splits_p2, schaefer_p2, aal_p2, y_p2, include_balanced=False
    )

    # 200-permutation test for Model A (PD vs HC, unweighted) using exact thin-SVD invariance
    print("\n=== Running 200-permutation test for Model A (PD vs HC, Schaefer-100 Tangent LR) ===")
    t_svd0 = time.time()
    svd_reps = []
    for X_tr, X_te in model_a_reps:
        U, S, Vt = np.linalg.svd(X_tr, full_matrices=False)
        svd_reps.append((U * S, X_te @ Vt.T))
    print(f"Computed exact thin-SVD basis for all 100 splits in {time.time() - t_svd0:.2f}s")

    # Verify SVD vs full GridSearchCV equivalence on the unpermuted Model A
    df_a_obs = dfs_p1["A_Tangent_LR_Schaefer100"]
    svd_obs_aucs = []
    svd_obs_bals = []
    for sp, (Z_tr, Z_te) in zip(splits_p1, svd_reps):
        tr, te = sp["train"], sp["test"]
        cv = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=INNER_SEED)
        inner_folds = list(cv.split(Z_tr, y_p1[tr]))
        mean_scores = []
        for c in C_GRID:
            fold_scores = []
            for in_tr, in_va in inner_folds:
                clf = LogisticRegression(C=c, penalty="l2", max_iter=5000, solver="liblinear")
                clf.fit(Z_tr[in_tr], y_p1[tr][in_tr])
                fold_scores.append(roc_auc_score(y_p1[tr][in_va], clf.predict_proba(Z_tr[in_va])[:, 1]))
            mean_scores.append(float(np.mean(fold_scores)))
        best_c = C_GRID[int(np.argmax(mean_scores))]
        clf_f = LogisticRegression(C=best_c, penalty="l2", max_iter=5000, solver="liblinear").fit(Z_tr, y_p1[tr])
        p_te = clf_f.predict_proba(Z_te)[:, 1]
        pred_te = (p_te >= 0.5).astype(int)
        svd_obs_aucs.append(roc_auc_score(y_p1[te], p_te) * 100.0)
        svd_obs_bals.append(balanced_accuracy_score(y_p1[te], pred_te) * 100.0)

    max_auc_diff = float(np.max(np.abs(df_a_obs["auc"].to_numpy() - np.array(svd_obs_aucs))))
    max_bal_diff = float(np.max(np.abs(df_a_obs["bal_acc"].to_numpy() - np.array(svd_obs_bals))))
    print(f"SVD equivalence check vs full GridSearchCV: max|AUC diff|={max_auc_diff:.3e}, max|BAL diff|={max_bal_diff:.3e}")
    assert max_auc_diff < 1e-8 and max_bal_diff < 1e-8

    t_perm0 = time.time()
    n_perms = 200
    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_perm_worker,
        initargs=(svd_reps, splits_p1, y_p1),
    ) as ex:
        perm_results = list(ex.map(_run_one_permutation, range(n_perms)))

    df_perm = pd.DataFrame(perm_results)
    df_perm.to_csv(os.path.join(data_dir, "perm_modelA_200.csv"), index=False)

    obs_auc = float(df_a_obs["auc"].mean())
    obs_bal = float(df_a_obs["bal_acc"].mean())
    perm_aucs = df_perm["mean_auc"].to_numpy()
    perm_bals = df_perm["mean_bal_acc"].to_numpy()
    p_perm_auc = float((1 + np.sum(perm_aucs >= obs_auc)) / (n_perms + 1))
    p_perm_bal = float((1 + np.sum(perm_bals >= obs_bal)) / (n_perms + 1))
    print(
        f"200 permutations completed in {time.time() - t_perm0:.1f}s ({n_workers} workers):\n"
        f"  Model A obs AUC={obs_auc:.2f}% vs perm null={perm_aucs.mean():.2f}±{perm_aucs.std(ddof=1):.2f}% "
        f"(p95={np.percentile(perm_aucs, 95):.2f}%, max={perm_aucs.max():.2f}%), p_perm={p_perm_auc:.4f}\n"
        f"  Model A obs BAL={obs_bal:.2f}% vs perm null={perm_bals.mean():.2f}±{perm_bals.std(ddof=1):.2f}% "
        f"(p95={np.percentile(perm_bals, 95):.2f}%, max={perm_bals.max():.2f}%), p_perm={p_perm_bal:.4f}"
    )

    # Save summary CSVs
    all_summary = sum_p1 + sum_p2
    all_comps = cmp_p1 + cmp_p2
    df_summary = pd.DataFrame(all_summary)
    df_comps = pd.DataFrame(all_comps)
    df_perm_summary = pd.DataFrame([{
        "model": "A_Tangent_LR_Schaefer100",
        "task": "PD_vs_HC",
        "n_permutations": n_perms,
        "obs_auc_mean": obs_auc,
        "perm_auc_mean": float(perm_aucs.mean()),
        "perm_auc_std": float(perm_aucs.std(ddof=1)),
        "perm_auc_p95": float(np.percentile(perm_aucs, 95)),
        "perm_auc_max": float(perm_aucs.max()),
        "p_perm_auc": p_perm_auc,
        "obs_bal_acc_mean": obs_bal,
        "perm_bal_mean": float(perm_bals.mean()),
        "perm_bal_std": float(perm_bals.std(ddof=1)),
        "perm_bal_p95": float(np.percentile(perm_bals, 95)),
        "perm_bal_max": float(perm_bals.max()),
        "p_perm_bal_acc": p_perm_bal,
        "svd_max_auc_diff": max_auc_diff,
        "svd_max_bal_diff": max_bal_diff,
    }])

    df_summary.to_csv(os.path.join(res_dir, "summary_ppmi.csv"), index=False)
    df_comps.to_csv(os.path.join(res_dir, "summary_ppmi_comparisons.csv"), index=False)
    df_perm_summary.to_csv(os.path.join(res_dir, "summary_ppmi_permutation.csv"), index=False)

    # Write results/summary_ppmi.md
    md_lines = [
        "# PPMI Generalization Report (Step 3 — Adapted Design)",
        "",
        "## Protocol & Deviations Summary",
        "- **Data source:** `/Users/mbgirish/Downloads/ppmi` (`features_timeseries.mat`, sample Pearson correlation + `shrink=0.01`, matching `FROZEN_SETTINGS.md`; stored Ledoit-Wolf `correlation_matrix.mat` ignored).",
        "- **Evaluation:** Repeated stratified 5-fold CV × 20 repeats (**100 splits**, `seed=41`); tangent reference, `StandardScaler`, and `C` (inner 3-fold stratified CV, `seed=0`) fitted on training splits only. Intervals show empirical 95% intervals (`[2.5th, 97.5th]` percentiles across the 100 splits).",
        "- **Deviations (see [DEVIATIONS.md](../DEVIATIONS.md)):** Schaefer-100 replaces CC200 (absent); 5-fold × 20 repeats replaces 10-fold CV (15 HC); inner 3-fold replaces 5-fold CV; sensitivity analysis tests `class_weight=\"balanced\"`.",
        "",
        "## 1. Primary Task: PD (1, N=113) vs HC (0, N=15) — Frozen (`class_weight=None`)",
        "",
        "| Model | AUC [95% interval] | Balanced Acc [95% interval] | Sensitivity [95% interval] | Specificity [95% interval] | Acc (mean) |",
        "|---|---|---|---|---|---:|",
    ]
    for r in sum_p1:
        if r["task"] == "PD_vs_HC":
            md_lines.append(
                f"| {r['model']} | {format_ci(r, 'auc')} | {format_ci(r, 'bal_acc')} | "
                f"{format_ci(r, 'sensitivity')} | {format_ci(r, 'specificity')} | {r['acc_mean']:.2f}% |"
            )

    md_lines.extend([
        "",
        "### Paired Comparisons Over 100 Splits (Primary PD vs HC, Unweighted)",
        "> *Note: `p_ttest` and `p_wilcoxon` below are **descriptive only** because the 100 splits from repeated CV are overlapping and not independent.*",
        "",
        "| Comparison | Metric | Mean Diff (A − other) | Wins (`A > other`) | Ties | `p_t` (descriptive) | `p_W` (descriptive) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for c in cmp_p1:
        if c["task"] == "PD_vs_HC":
            md_lines.append(
                f"| {c['comparison']} | {c['metric']} | {c['mean_diff']:+.2f}% | "
                f"{c['wins']}/{c['n_splits']} ({c['win_frac']*100:.1f}%) | {c['ties']} | "
                f"{c['p_ttest_descriptive']:.4f} | {c['p_wilcoxon_descriptive']:.4f} |"
            )

    md_lines.extend([
        "",
        "### Label-Permutation Test for Model A (200 Permutations, Same 100 Repeated-CV Splits)",
        f"- **AUC:** Observed = **{obs_auc:.2f}%** vs Null = {perm_aucs.mean():.2f} ± {perm_aucs.std(ddof=1):.2f}% "
        f"(95th pct = {np.percentile(perm_aucs, 95):.2f}%, max = {perm_aucs.max():.2f}%), **`p_perm = {p_perm_auc:.4f}`**",
        f"- **Balanced Accuracy:** Observed = **{obs_bal:.2f}%** vs Null = {perm_bals.mean():.2f} ± {perm_bals.std(ddof=1):.2f}% "
        f"(95th pct = {np.percentile(perm_bals, 95):.2f}%, max = {perm_bals.max():.2f}%), **`p_perm = {p_perm_bal:.4f}`**",
        f"- **Exact SVD equivalence check:** `max|AUC_full - AUC_svd| = {max_auc_diff:.3e}`, `max|BAL_full - BAL_svd| = {max_bal_diff:.3e}`.",
        "",
        "## 2. Sensitivity Analysis (Deviation): PD vs HC with `class_weight=\"balanced\"`",
        "",
        "| Model | AUC [95% interval] | Balanced Acc [95% interval] | Sensitivity [95% interval] | Specificity [95% interval] | Acc (mean) |",
        "|---|---|---|---|---|---:|",
    ])
    for r in sum_p1:
        if r["task"] == "PD_vs_HC_sensitivity_balanced":
            md_lines.append(
                f"| {r['model']} | {format_ci(r, 'auc')} | {format_ci(r, 'bal_acc')} | "
                f"{format_ci(r, 'sensitivity')} | {format_ci(r, 'specificity')} | {r['acc_mean']:.2f}% |"
            )

    md_lines.extend([
        "",
        "| Comparison | Metric | Mean Diff (A − other) | Wins (`A > other`) | Ties | `p_t` (descriptive) | `p_W` (descriptive) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for c in cmp_p1:
        if c["task"] == "PD_vs_HC_sensitivity_balanced":
            md_lines.append(
                f"| {c['comparison']} | {c['metric']} | {c['mean_diff']:+.2f}% | "
                f"{c['wins']}/{c['n_splits']} ({c['win_frac']*100:.1f}%) | {c['ties']} | "
                f"{c['p_ttest_descriptive']:.4f} | {c['p_wilcoxon_descriptive']:.4f} |"
            )

    md_lines.extend([
        "",
        "## 3. Secondary Task: PD (1, N=113) vs Prodromal (0, N=53) — Frozen (`class_weight=None`)",
        "",
        "| Model | AUC [95% interval] | Balanced Acc [95% interval] | Sensitivity [95% interval] | Specificity [95% interval] | Acc (mean) |",
        "|---|---|---|---|---|---:|",
    ])
    for r in sum_p2:
        md_lines.append(
            f"| {r['model']} | {format_ci(r, 'auc')} | {format_ci(r, 'bal_acc')} | "
            f"{format_ci(r, 'sensitivity')} | {format_ci(r, 'specificity')} | {r['acc_mean']:.2f}% |"
        )

    md_lines.extend([
        "",
        "| Comparison | Metric | Mean Diff (A − other) | Wins (`A > other`) | Ties | `p_t` (descriptive) | `p_W` (descriptive) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for c in cmp_p2:
        md_lines.append(
            f"| {c['comparison']} | {c['metric']} | {c['mean_diff']:+.2f}% | "
            f"{c['wins']}/{c['n_splits']} ({c['win_frac']*100:.1f}%) | {c['ties']} | "
            f"{c['p_ttest_descriptive']:.4f} | {c['p_wilcoxon_descriptive']:.4f} |"
        )

    with open(os.path.join(res_dir, "summary_ppmi.md"), "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nSaved results/summary_ppmi.csv, summary_ppmi_comparisons.csv, summary_ppmi_permutation.csv, summary_ppmi.md")


if __name__ == "__main__":
    main()
