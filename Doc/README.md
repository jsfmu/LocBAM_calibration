# Documentation

| File | What it is |
|---|---|
| `Final_Report.pdf` | Final report paper. |
| `RESULT.md` | Full write-up of the calibration study: setup, confirmation result, exploratory results, limitations, how to reproduce. |
| `CONFIRMATION_PLAN.md` | Pre-registration, committed (57c308d) before the confirmation run. |
| `results/confirmation/` | Confirmation run on 316 unused cases: `metrics.json`, reliability diagrams, threshold sweeps. |
| `results/exploratory_isotonic/` | Isotonic calibrator, 49 test patients (exploratory). |
| `results/exploratory_usefulness/` | Is the confidence useful: flag-for-review and per-patient quality estimates (exploratory). |

**Paths in `CONFIRMATION_PLAN.md` are from before the folders were reorganised.** The file is a frozen
pre-registration, so it is kept unedited. Its `Analyses/Calibration/` is now `Src/Analyses/Calibration/`,
its `data/` is now `Data/`, and the frozen files it lists are also committed under `Data/checkpoint/`
and `Data/calibrators/` with the same hashes.
