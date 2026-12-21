# PPMI Data Source & Provenance

- **Local data path (read-only):** `/Users/mbgirish/Downloads/ppmi`
- **Download URL / archive:** `ppmi_v2.zip` (`https://objectext.auckland.ac.nz/figshare/49014367/ppmi_v2.zip`, University of Auckland Figshare item `49014367`; macOS quarantine attribute indicates Safari download).
- **Paper / distribution match:** Matches the preprocessed multi-atlas neuroimaging benchmark referenced in `/Users/mbgirish/BrainPromptPlus-new/README.md` (`https://proceedings.neurips.cc/paper_files/paper/2023/file/44e3a3115ca26e5127851acd0cedd0d9-Paper-Datasets_and_Benchmarks.pdf`, Xu et al., *NeurIPS 2023 Datasets & Benchmarks*).
- **Contents observed on disk:**
  - `195` subject directories, `0` non-directory files, `0` CSV/TSV/JSON/README files, `0` NIfTI/DICOM files.
  - Subject groups encoded exclusively in folder names:
    - `sub-patient*` (Parkinson's Disease, `label=1`): **113**
    - `sub-control*` (Healthy Control, `label=0`): **15**
    - `sub-prodromal*` (Prodromal): **53**
    - `sub-swedd*` (SWEDD): **14**
  - Atlases present per subject (`10` `.mat` files/subject = `1,950` total): `AAL116` (`116` ROIs), `schaefer100` (`100` ROIs), `kmeans100` (`100` ROIs), `ward100` (`100` ROIs), `harvard48` (`48` ROIs). **CC200 is not present.**
  - Inside each `.mat` (`key='data'`, `dtype=float32`):
    - `*_features_timeseries.mat`: standardized `(T, n_rois)` ROI BOLD time series (`mean ≈ 0`, `std ≈ 1.0`; `T=210` for 182 subjects, `T=240` for 12 subjects, `T=112` for 1 subject `sub-patient3111`; `0` NaNs).
    - `*_correlation_matrix.mat`: Ledoit-Wolf regularized correlation matrices (`max |stored - LW_corr(ts)| = 3.77e-07` on `sub-control100890`; **not used**, since connectivity is recomputed via sample Pearson `corrcoef(ts.T)` + `shrink=0.01` per `FROZEN_SETTINGS.md`).
  - **Missing metadata:** `age`, `sex`, `site/scanner`, `visit/session`, `TR`, and voxel size are absent from `/Users/mbgirish/Downloads/ppmi`.
