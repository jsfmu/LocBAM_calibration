"""Calibrator selection table for the report, from the 5-fold cross-validation run by select_calibrator.py.

Each cell is the mean (sd over the 5 folds) change in NLL versus the raw model on held-out calibration
patients; more negative is better. Rows: method; columns: dilation of the raw predicted organ (voxels)
inside which the calibrator is applied. The selection criterion is whole-volume NLL.

  python Src/Analyses/Calibration/selection_table.py --out Doc/results/calibrator_selection
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--selection", nargs="+", default=["Data/calibrators/calibrator_selection.json",
                                                   "Data/calibrators/calibrator_selection_isotonic.json"])
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
NAME = {"temperature": "one temperature", "predclass": "temperature per predicted class", "isotonic": "isotonic per predicted class"}

rows, selected = {}, []
for f in a.selection:
    d = json.load(open(f))
    selected.append((Path(f).stem, d["selected"]))
    for m, by_d in d["results"].items():
        for dil, r in by_d.items():
            # the same (method, dilation) may appear in both files; keep the first (identical folds and seed)
            rows.setdefault((m, int(dil)), r)

methods = [m for m in ("temperature", "predclass", "isotonic") if any(k[0] == m for k in rows)]
dils = sorted({k[1] for k in rows})

with open(out / "selection_table.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["method", "dilation", "delta_nll_whole_mean", "delta_nll_whole_sd", "delta_nll_region_mean", "delta_nll_region_sd"])
    for (m, dil), r in sorted(rows.items(), key=lambda kv: (methods.index(kv[0][0]), kv[0][1])):
        wv, rg = np.array(r["delta_nll_whole_volume"]), np.array(r["delta_nll_region"])
        w.writerow([m, dil, wv.mean(), wv.std(ddof=1), rg.mean(), rg.std(ddof=1)])

lines = ["# Calibrator selection (5-fold patient-level CV on the 48 calibration patients)", "",
         "Change in NLL versus the raw model on held-out folds, mean (sd over 5 folds). More negative is better.",
         "Columns: dilation (voxels) of the raw predicted organ inside which the calibrator is applied.", ""]
for key, label, scale in [("delta_nll_whole_volume", "Whole-volume NLL (selection criterion), x 10^-3", 1e3),
                          ("delta_nll_region", "NLL in the region where the calibrator is applied", 1)]:
    lines += [f"## {label}", "", "| method | " + " | ".join(str(x) for x in dils) + " |",
              "|---|" + "---|" * len(dils)]
    for m in methods:
        cells = []
        for dil in dils:
            r = rows.get((m, dil))
            if r is None:
                cells.append("–")
                continue
            v = np.array(r[key]) * scale
            cells.append(f"{v.mean():+.3f} ({v.std(ddof=1):.3f})" if scale == 1 else f"{v.mean():+.2f} ({v.std(ddof=1):.2f})")
        lines.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
    lines.append("")
lines.append("## Selected")
for stem, s in selected:
    lines.append(f"- `{stem}`: {NAME[s['method']]}, dilation {s['dilate']}, CV change in whole-volume NLL {s['cv_delta_nll']:+.5f}")
(out / "selection_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
