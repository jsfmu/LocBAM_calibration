# Documentation

| File | What it is |
|---|---|
| `Final_Report.pdf` | Final report paper. |
| `../Src/Analyses/Calibration/benchmarks.ipynb` | Every number, table and figure in the report, read from the files below (runs from git alone). |
| `RESULT.md` | Full write-up of the calibration study: setup, confirmation result, exploratory results, limitations, how to reproduce. |
| `CONFIRMATION_PLAN.md` | Pre-registration, committed (57c308d) before the confirmation run. |
| `results/confirmation/` | Confirmation run on 316 unused cases: `metrics.json`, reliability diagrams, threshold sweeps. |
| `results/exploratory_isotonic/` | Isotonic calibrator, 49 test patients (exploratory). |
| `results/exploratory_usefulness/` | Is the confidence useful: flag-for-review and per-patient quality estimates (exploratory). |
| `results/exploratory_confident_misses/` | Where the confidently wrong voxels are (49 test patients), with per-patient counts. `confident_misses.py`. |
| `results/calibrator_selection/` | 5-fold CV selection table, method × dilation. `selection_table.py`. |
| `results/tradeoff/` | Raw vs calibrated tumor detection on the 316 confirmation cases: precision–recall curve, cut-off mapping, best Dice. `tradeoff_check.ipynb`. |
| `results/calibrated_vs_raw/` | Calibrated vs original UNet head-to-head (316 confirmation + 49 exploratory): calibration metrics, argmax Dice, the tradeoff at fixed cut-off vs matched recall, per-patient wins/losses, reliability, usefulness, scorecard; `screenshots/` holds 3D-viewer raw vs calibrated panels; `cases/` holds per-case original vs calibrated figures at a fixed cut-off (`case_tradeoff.py`). `calibrated_vs_raw.ipynb` (built by `build_calibrated_vs_raw_nb.py`), `viewer_screenshots.py`. |
| `results/one_patient/` | Training on one patient, with and without label smoothing: run log and figures. `one_patient_tradeoff.ipynb`. |
| `results/figures/` | Case figures from the frozen checkpoint: three-plane overlay and raw vs calibrated confidence, for a typical case (case_00281) and the worst confident-miss case (case_00531). `case_figures.py`. `viewer3d_<case>.png` (cropped) and `viewer3d_<case>_full.png` are screenshots of the 3D viewer (TP green, FP red, FN yellow), taken with headless Chrome from `Data/cache/851c43ca5339/viewer3d/index.html#<case>`. |

`Src/Analyses/Mask_extraction_visualization/ct_prediction_overlay_kits.pdf` predates this study (it shows an
older prediction, with the Axial and Sagittal titles swapped); use `results/figures/overlay_*.png` instead.

**Paths in `CONFIRMATION_PLAN.md` are from before the folders were reorganised.** The file is a frozen
pre-registration, so it is kept unedited. Its `Analyses/Calibration/` is now `Src/Analyses/Calibration/`,
its `data/` is now `Data/`, and the frozen files it lists are also committed under `Data/checkpoint/`
and `Data/calibrators/` with the same hashes.
