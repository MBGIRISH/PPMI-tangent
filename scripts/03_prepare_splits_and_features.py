"""Step 3 prep: Load Schaefer-100 and AAL-116 time series from /Users/mbgirish/Downloads/ppmi,
compute Pearson correlation matrices strictly per FROZEN_SETTINGS.md (no stored LW matrices),
verify sanity checks, and generate repeated stratified 5-fold x 20 splits (seed=41).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.model_selection import RepeatedStratifiedKFold

PPMI_ROOT = "/Users/mbgirish/Downloads/ppmi"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_atlas_corr(subject_ids: list[str], atlas: str, n_rois: int) -> tuple[np.ndarray, np.ndarray]:
    """Load `*_features_timeseries.mat` and compute sample Pearson correlations (`np.corrcoef`)."""
    n_sub = len(subject_ids)
    mats = np.zeros((n_sub, n_rois, n_rois), dtype=np.float64)
    n_vols = np.zeros(n_sub, dtype=np.int64)
    for i, sid in enumerate(subject_ids):
        fp = os.path.join(PPMI_ROOT, sid, f"{sid}_{atlas}_features_timeseries.mat")
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Missing time series file: {fp}")
        ts = np.asarray(sio.loadmat(fp)["data"], dtype=np.float64)
        if ts.ndim != 2 or ts.shape[1] != n_rois:
            raise ValueError(f"Unexpected shape {ts.shape} in {fp}, expected (*, {n_rois})")
        if ts.shape[0] < 100:
            raise ValueError(f"Scan {sid} has < 100 volumes: {ts.shape[0]}")
        c = np.corrcoef(ts.T)
        c = np.nan_to_num(c)
        np.fill_diagonal(c, 1.0)
        if not np.isfinite(c).all():
            raise ValueError(f"Non-finite correlation entries for {sid} ({atlas})")
        if not np.allclose(c, c.T, atol=1e-7) or not np.allclose(np.diag(c), 1.0, atol=1e-7):
            raise ValueError(f"Invalid correlation matrix for {sid} ({atlas})")
        mats[i] = c
        n_vols[i] = ts.shape[0]
    return mats, n_vols


def make_repeated_splits(y: np.ndarray, n_splits: int = 5, n_repeats: int = 20, seed: int = 41) -> list[dict]:
    """Generate RepeatedStratifiedKFold splits and verify zero train/test leakage."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = []
    for split_id, (tr_idx, te_idx) in enumerate(rskf.split(np.zeros(len(y)), y)):
        if set(tr_idx.tolist()) & set(te_idx.tolist()):
            raise RuntimeError(f"Train/test overlap in split {split_id}")
        repeat_idx = split_id // n_splits
        fold_idx = split_id % n_splits
        splits.append({
            "split_id": int(split_id),
            "repeat": int(repeat_idx),
            "fold": int(fold_idx),
            "train": tr_idx.tolist(),
            "test": te_idx.tolist(),
        })
    if len(splits) != n_splits * n_repeats:
        raise RuntimeError(f"Expected {n_splits * n_repeats} splits, got {len(splits)}")
    return splits


def main() -> None:
    data_dir = os.path.join(REPO_ROOT, "data")
    os.makedirs(data_dir, exist_ok=True)

    # 1. Primary task: PD (1) vs HC (0) from cohort/ppmi_cohort.csv
    df_pd_hc = pd.read_csv(os.path.join(REPO_ROOT, "cohort", "ppmi_cohort.csv"))
    sids_primary = df_pd_hc["subject_id"].tolist()
    y_primary = df_pd_hc["label"].to_numpy(dtype=np.int64)
    assert len(sids_primary) == 128 and int((y_primary == 1).sum()) == 113 and int((y_primary == 0).sum()) == 15

    splits_primary = make_repeated_splits(y_primary, n_splits=5, n_repeats=20, seed=41)
    with open(os.path.join(data_dir, "splits_pd_hc.json"), "w") as f:
        json.dump(splits_primary, f, indent=2)

    schaefer_primary, vols_s = load_atlas_corr(sids_primary, "schaefer100", 100)
    aal_primary, vols_a = load_atlas_corr(sids_primary, "AAL116", 116)
    assert np.array_equal(vols_s, vols_a)

    np.save(os.path.join(data_dir, "pd_hc_schaefer100_corr.npy"), schaefer_primary)
    np.save(os.path.join(data_dir, "pd_hc_aal116_corr.npy"), aal_primary)
    np.save(os.path.join(data_dir, "pd_hc_labels.npy"), y_primary)
    np.save(os.path.join(data_dir, "pd_hc_subject_ids.npy"), np.array(sids_primary))

    # 2. Secondary task: PD (1) vs Prodromal (0)
    prod_dirs = sorted(
        d for d in os.listdir(PPMI_ROOT)
        if os.path.isdir(os.path.join(PPMI_ROOT, d)) and d.startswith("sub-prodromal")
    )
    pd_dirs = [sid for sid, lbl in zip(sids_primary, y_primary) if lbl == 1]
    sids_secondary = pd_dirs + prod_dirs
    y_secondary = np.array([1] * len(pd_dirs) + [0] * len(prod_dirs), dtype=np.int64)
    assert len(sids_secondary) == 166 and int((y_secondary == 1).sum()) == 113 and int((y_secondary == 0).sum()) == 53

    splits_secondary = make_repeated_splits(y_secondary, n_splits=5, n_repeats=20, seed=41)
    with open(os.path.join(data_dir, "splits_pd_prodromal.json"), "w") as f:
        json.dump(splits_secondary, f, indent=2)

    schaefer_secondary, vols_s2 = load_atlas_corr(sids_secondary, "schaefer100", 100)
    aal_secondary, vols_a2 = load_atlas_corr(sids_secondary, "AAL116", 116)
    assert np.array_equal(vols_s2, vols_a2)

    np.save(os.path.join(data_dir, "pd_prodromal_schaefer100_corr.npy"), schaefer_secondary)
    np.save(os.path.join(data_dir, "pd_prodromal_aal116_corr.npy"), aal_secondary)
    np.save(os.path.join(data_dir, "pd_prodromal_labels.npy"), y_secondary)
    np.save(os.path.join(data_dir, "pd_prodromal_subject_ids.npy"), np.array(sids_secondary))

    print(f"Primary PD vs HC: N={len(y_primary)} (PD={int(y_primary.sum())}, HC={int((1 - y_primary).sum())}), "
          f"splits={len(splits_primary)} saved to data/splits_pd_hc.json")
    print(f"  Schaefer-100 corr: {schaefer_primary.shape}, AAL-116 corr: {aal_primary.shape}")
    print(f"Secondary PD vs Prodromal: N={len(y_secondary)} (PD={int(y_secondary.sum())}, Prodromal={int((1 - y_secondary).sum())}), "
          f"splits={len(splits_secondary)} saved to data/splits_pd_prodromal.json")
    print(f"  Schaefer-100 corr: {schaefer_secondary.shape}, AAL-116 corr: {aal_secondary.shape}")


if __name__ == "__main__":
    main()
