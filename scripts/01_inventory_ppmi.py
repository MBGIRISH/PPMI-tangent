"""Step 1 inventory: inspect /Users/mbgirish/Downloads/ppmi read-only without modifying anything."""

from __future__ import annotations

import collections
import os
import re
import scipy.io as sio
import numpy as np

PPMI_ROOT = "/Users/mbgirish/Downloads/ppmi"


def main() -> None:
    entries = sorted(os.listdir(PPMI_ROOT))
    print(f"PPMI_ROOT: {PPMI_ROOT}")
    print(f"Top-level entries count: {len(entries)}")

    dirs = [e for e in entries if os.path.isdir(os.path.join(PPMI_ROOT, e))]
    files = [e for e in entries if not os.path.isdir(os.path.join(PPMI_ROOT, e))]
    print(f"Directories: {len(dirs)}, Non-directory files at root: {files}")

    prefixes = collections.Counter()
    for d in dirs:
        m = re.match(r"^(sub-[a-zA-Z]+)", d)
        prefixes[m.group(1) if m else d] += 1
    print(f"Subject directory prefixes: {dict(prefixes)}")

    all_exts = collections.Counter()
    atlases_per_subj = collections.Counter()
    non_mat_files = []
    sub_dirs_inside = []
    ts_shapes = collections.defaultdict(list)
    corr_shapes = collections.defaultdict(list)
    sample_inspected = 0
    mat_keys_seen = collections.defaultdict(set)
    lt100 = collections.defaultdict(list)
    nan_subjects = collections.defaultdict(list)

    for d in dirs:
        dp = os.path.join(PPMI_ROOT, d)
        inner = sorted(os.listdir(dp))
        sub_atlases = []
        for fn in inner:
            fp = os.path.join(dp, fn)
            if os.path.isdir(fp):
                sub_dirs_inside.append(fp)
                continue
            ext = os.path.splitext(fn)[1].lower()
            all_exts[ext] += 1
            if ext != ".mat":
                non_mat_files.append(fp)
                continue
            m = re.match(rf"^{re.escape(d)}_([^_]+)_(correlation_matrix|features_timeseries)\.mat$", fn)
            if not m:
                print(f"Unexpected .mat filename pattern: {fp}")
                continue
            atlas, kind = m.group(1), m.group(2)
            sub_atlases.append((atlas, kind))
            mat = sio.loadmat(fp)
            data_keys = [k for k in mat.keys() if not k.startswith("__")]
            mat_keys_seen[(atlas, kind)].update(data_keys)
            if sample_inspected < 5:
                print(f"\n[Sample .mat #{sample_inspected+1}] {fp}")
                for k in data_keys:
                    arr = mat[k]
                    print(f"  key={k!r}: type={type(arr).__name__}, shape={getattr(arr, 'shape', None)}, dtype={getattr(arr, 'dtype', None)}")
                sample_inspected += 1

            # Inspect primary array
            if len(data_keys) == 1:
                arr = np.asarray(mat[data_keys[0]])
                if not np.isfinite(arr).all():
                    nan_subjects[(atlas, kind)].append(d)
                if kind == "features_timeseries":
                    ts_shapes[atlas].append(arr.shape)
                    n_t = arr.shape[0] if arr.shape[1] in (48, 100, 116, 200) else arr.shape[1]
                    if n_t < 100:
                        lt100[atlas].append((d, arr.shape))
                else:
                    corr_shapes[atlas].append(arr.shape)

        atlases_per_subj[tuple(sorted(sub_atlases))] += 1

    print(f"\nFile extensions across all subject dirs: {dict(all_exts)}")
    print(f"Subdirectories inside subject dirs: {len(sub_dirs_inside)} -> {sub_dirs_inside[:10]}")
    print(f"Non-.mat files inside subject dirs: {len(non_mat_files)} -> {non_mat_files[:20]}")
    print(f"Unique (atlas, kind) sets across subjects: {len(atlases_per_subj)}")
    for k, v in atlases_per_subj.items():
        print(f"  count={v}: {[f'{a}:{kd}' for a, kd in k]}")
    print("\nMAT keys seen per (atlas, kind):")
    for k, v in sorted(mat_keys_seen.items()):
        print(f"  {k}: {sorted(v)}")
    print("\nTime-series shapes summary:")
    for atlas, shapes in sorted(ts_shapes.items()):
        print(f"  {atlas}: N={len(shapes)}, unique_shapes={collections.Counter(shapes)}")
    print("\nCorrelation matrix shapes summary:")
    for atlas, shapes in sorted(corr_shapes.items()):
        print(f"  {atlas}: N={len(shapes)}, unique_shapes={collections.Counter(shapes)}")
    print("\nScans with < 100 timepoints:")
    for atlas, items in sorted(lt100.items()):
        print(f"  {atlas}: {len(items)} -> {items}")
    print("\nNon-finite arrays:")
    for k, items in sorted(nan_subjects.items()):
        print(f"  {k}: {len(items)} -> {items[:10]}")


if __name__ == "__main__":
    main()
