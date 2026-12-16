# Data

Only the small files needed to check and reproduce the calibration results are in git. The full working
folder is about 95 GB (CT images, cached model outputs, training runs) and stays local; see `.gitignore`.

## Tracked here

| Path | What it is |
|---|---|
| `splits/kits_fold0_case_ids.json` | Which KiTS23 cases were used for what (seed 0, fold 0): model training 64, model selection 8, calibration 48, exploratory test 49, confirmation 316, excluded as corrupted 4. Case IDs only. |
| `checkpoint/best_metric_model.pth` | The trained LocBAM model (`BasicUnetLocBAMs2`, 5.75 M parameters, PyTorch `state_dict`). |
| `checkpoint/run_metadata.json` | Its training configuration and environment. |
| `calibrators/calib_pred8_predclass.json` | The selected calibrator: one temperature per predicted class, inside the predicted organ grown by 8 voxels. |
| `calibrators/temperature.json` | The originally planned single global temperature (T = 0.947). |
| `calibrators/calib_pred4_isotonic.json` | The exploratory isotonic calibrator. |
| `calibrators/calibrator_selection*.json` | 5-fold cross-validation results used to choose the calibrator. |

The checkpoint and the two calibrators compared in the confirmation run are byte-identical to the
files frozen in `Doc/CONFIRMATION_PLAN.md` (sha256):

```
851c43ca53399ca5de7eacff8eae1b46cbe44111116f92b82de57d53ae0308d1  checkpoint/best_metric_model.pth
f9dd5cd1247e175bf95a3815ada26a136a7c766c20ee1633a8015b82baeb5d8f  calibrators/calib_pred8_predclass.json
0afe9f58e7846b07af1df59a64b6d28a0fa7ade73d38375701cbebf4b7b1d3b5  calibrators/temperature.json
```

Check with `shasum -a 256 Data/checkpoint/*.pth Data/calibrators/*.json`.

## Not tracked (rebuild locally)

1. **KiTS23 images** (~49 GB). Download with the official tool into `Data/kits23/`:
   ```bash
   git clone https://github.com/neheller/kits23 Data/kits23
   cd Data/kits23 && pip install -e . && kits23_download_data
   ```
   The images are not redistributed here; see the kits23 repository for the data license.
2. **Split files with local paths**: `python Src/Analyses/Calibration/make_kits_local_split.py`
   writes `Data/kits_json/`. It reproduces the case IDs in `splits/kits_fold0_case_ids.json`.
   The file hashes differ from the plan because the files contain absolute paths.
3. **Cached model outputs** (~45 GB): `Src/Analyses/Calibration/cache_logits.py`. See `Doc/RESULT.md`, section 6.
