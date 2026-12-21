"""Step 2: Build cohort/ppmi_cohort.csv and cohort/exclusions.csv from /Users/mbgirish/Downloads/ppmi."""

from __future__ import annotations

import collections
import os
import re

import numpy as np
import pandas as pd
import scipy.io as sio

PPMI_ROOT = "/Users/mbgirish/Downloads/ppmi"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    cohort_rows = []
    exclusion_rows = []

    corr_diffs = []
    ts_diag_info = []
    group_counts = collections.Counter()

    entries = sorted(os.listdir(PPMI_ROOT))
    for d in entries:
        dp = os.path.join(PPMI_ROOT, d)
        if not os.path.isdir(dp):
            continue

        m = re.match(r"^sub-([a-zA-Z]+)(.+)$", d)
        if not m:
            exclusion_rows.append({
                "subject_id": d,
                "group": "unknown",
                "n_volumes": np.nan,
                "scan_path": dp,
                "reason": "unrecognized_subject_directory_name",
            })
            continue

        grp = m.group(1).lower()
        group_counts[grp] += 1

        ts_path = os.path.join(dp, f"{d}_AAL116_features_timeseries.mat")
        corr_path = os.path.join(dp, f"{d}_AAL116_correlation_matrix.mat")
        n_vol = np.nan
        if os.path.exists(ts_path):
            ts = np.asarray(sio.loadmat(ts_path)["data"], dtype=np.float64)
            n_vol = int(ts.shape[0])
            if os.path.exists(corr_path):
                cm = np.asarray(sio.loadmat(corr_path)["data"], dtype=np.float64)
                c_recomp = np.nan_to_num(np.corrcoef(ts.T))
                np.fill_diagonal(c_recomp, 1.0)
                corr_diffs.append(float(np.max(np.abs(c_recomp - cm))))
                ts_diag_info.append((float(np.min(np.diag(cm))), float(np.max(np.diag(cm)))))

        if grp not in ("patient", "control"):
            exclusion_rows.append({
                "subject_id": d,
                "group": grp,
                "n_volumes": n_vol,
                "scan_path": ts_path if os.path.exists(ts_path) else dp,
                "reason": f"non_target_cohort_group_{grp}",
            })
            continue

        if not os.path.exists(ts_path):
            exclusion_rows.append({
                "subject_id": d,
                "group": grp,
                "n_volumes": np.nan,
                "scan_path": dp,
                "reason": "missing_rs_fmri_file",
            })
            continue

        if n_vol < 100:
            exclusion_rows.append({
                "subject_id": d,
                "group": grp,
                "n_volumes": n_vol,
                "scan_path": ts_path,
                "reason": f"fewer_than_100_volumes ({n_vol} < 100)",
            })
            continue

        label = 1 if grp == "patient" else 0
        cohort_rows.append({
            "subject_id": d,
            "label": label,
            "visit": "NA",
            "scan_path": ts_path,
            "site_scanner": "NA",
            "age": "NA",
            "sex": "NA",
            "TR": "NA",
            "n_volumes": n_vol,
        })

    df_cohort = pd.DataFrame(cohort_rows)
    df_excl = pd.DataFrame(exclusion_rows)

    cohort_dir = os.path.join(REPO_ROOT, "cohort")
    os.makedirs(cohort_dir, exist_ok=True)
    cohort_csv = os.path.join(cohort_dir, "ppmi_cohort.csv")
    excl_csv = os.path.join(cohort_dir, "exclusions.csv")
    df_cohort.to_csv(cohort_csv, index=False)
    df_excl.to_csv(excl_csv, index=False)

    n_total = len(df_cohort)
    n_pd = int((df_cohort["label"] == 1).sum())
    n_hc = int((df_cohort["label"] == 0).sum())

    print("=== PPMI COHORT SUMMARY ===")
    print(f"All subject folders inspected: {sum(group_counts.values())} -> {dict(group_counts)}")
    print(f"Saved cohort: {cohort_csv} (total N={n_total}, PD(label=1)={n_pd}, HC(label=0)={n_hc})")
    print(f"Saved exclusions: {excl_csv} (total excluded={len(df_excl)})")
    if len(df_excl) > 0:
        print("Exclusion counts by reason:")
        for r, c in df_excl["reason"].value_counts().items():
            print(f"  {r}: {c}")
    print("\nVolumes distribution in included PD+HC:")
    for lbl_val, name in [(1, "PD"), (0, "HC")]:
        sub = df_cohort[df_cohort["label"] == lbl_val]
        vc = dict(sub["n_volumes"].value_counts().sort_index())
        print(f"  {name} (N={len(sub)}): n_volumes counts={vc}")
    print("\nMetadata availability in source .mat directory:")
    print("  site/scanner: NA (not present in /Users/mbgirish/Downloads/ppmi)")
    print("  age:          NA (not present in /Users/mbgirish/Downloads/ppmi)")
    print("  sex:          NA (not present in /Users/mbgirish/Downloads/ppmi)")
    print("  visit / TR:   NA (only single pre-extracted session per subject, no JSON/NIfTI headers)")
    if corr_diffs:
        print(
            f"\nSanity check (AAL116): max|corrcoef(ts.T) - stored correlation_matrix| across 195 subjects = "
            f"{max(corr_diffs):.3e} (mean={np.mean(corr_diffs):.3e}), "
            f"stored diag range=[{min(x[0] for x in ts_diag_info):.4f}, {max(x[1] for x in ts_diag_info):.4f}]"
        )


if __name__ == "__main__":
    main()
