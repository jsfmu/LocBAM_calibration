# Calibrator selection (5-fold patient-level CV on the 48 calibration patients)

Change in NLL versus the raw model on held-out folds, mean (sd over 5 folds). More negative is better.
Columns: dilation (voxels) of the raw predicted organ inside which the calibrator is applied.

## Whole-volume NLL (selection criterion), x 10^-3

| method | 0 | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| one temperature | -0.49 (0.43) | -0.65 (0.46) | -0.77 (0.46) | -0.88 (0.40) | -0.91 (0.35) | -0.88 (0.41) | -0.79 (0.45) |
| temperature per predicted class | -0.65 (0.67) | -0.81 (0.69) | -0.93 (0.70) | -1.02 (0.65) | -1.03 (0.58) | -0.99 (0.56) | -0.92 (0.54) |
| isotonic per predicted class | – | – | -1.10 (0.78) | -1.19 (0.76) | -1.19 (0.73) | -1.16 (0.73) | – |

## NLL in the region where the calibrator is applied

| method | 0 | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| one temperature | -0.054 (0.047) | -0.061 (0.044) | -0.063 (0.039) | -0.056 (0.028) | -0.039 (0.017) | -0.027 (0.013) | -0.018 (0.010) |
| temperature per predicted class | -0.073 (0.076) | -0.077 (0.069) | -0.076 (0.061) | -0.066 (0.046) | -0.045 (0.028) | -0.030 (0.019) | -0.021 (0.013) |
| isotonic per predicted class | – | – | -0.091 (0.071) | -0.078 (0.055) | -0.052 (0.035) | -0.036 (0.024) | – |

## Selected
- `calibrator_selection`: temperature per predicted class, dilation 8, CV change in whole-volume NLL -0.00103
- `calibrator_selection_isotonic`: isotonic per predicted class, dilation 4, CV change in whole-volume NLL -0.00119
