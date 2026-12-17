"""Exploratory: where are the model's confidently wrong voxels, and can calibration reach them?

For every test case and every calibrator, counts organ-region voxels (label != 0 OR raw argmax != 0, as in
evaluate_calibration.py) that are WRONG with top-label confidence >= each cut-off, and splits them into:

  missed organ        label is kidney/tumor/cyst, prediction is background
  false organ         label is background, prediction is an organ class
  organ confusion     both are organ classes but different (e.g. tumor called kidney)

and, separately, which of the confident errors lie OUTSIDE the calibrated region (raw predicted organ dilated
by the selected calibrator's dilation), i.e. where a region-limited calibrator leaves the confidence untouched.

All numbers are percentages of organ-region voxels, pooled over cases (sum of counts / sum of region sizes),
with 95% patient-bootstrap intervals. Calibration rules are copied from confidence_usefulness.py.

Writes <out>/confident_misses.json.

  python Src/Analyses/Calibration/confident_misses.py --cache Data/cache/851c43ca5339 \
      --out Doc/results/exploratory_confident_misses
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure

import isotonic_map as iso

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--calibrators", nargs="+", default=["calib_pred8_predclass.json", "calib_pred4_isotonic.json"])
ap.add_argument("--cutoffs", nargs="+", type=float, default=[0.9, 0.99])
ap.add_argument("--outside-dilation", type=int, default=8,
                help="dilation (voxels) of the raw predicted organ that defines 'inside the calibrated region'")
ap.add_argument("--split", default="test", help="which list in split.json to use")
ap.add_argument("--bootstrap", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
cache, out = Path(a.cache), Path(a.out)
out.mkdir(parents=True, exist_ok=True)

split = json.load(open(cache / "split.json"))
cases = split[a.split]
CALS = {"T1": {"method": "temperature", "T": 1.0, "region": "all"}}
for fn in a.calibrators:
    if not (cache / fn).exists():
        print(f"skip {fn}: not in {cache}")
        continue
    d = json.load(open(cache / fn))
    d.setdefault("method", "temperature"); d.setdefault("region", "all")
    CALS[Path(fn).stem] = d
NAMES = list(CALS)
ST = generate_binary_structure(3, 1)
CLASS = ["background", "kidney", "tumor", "cyst"]
# count keys per (calibrator, cutoff)
KEYS = ["wrong", "missed", "false_organ", "confusion", "outside", "missed_outside"] + \
       [f"missed_{CLASS[k]}" for k in (1, 2, 3)] + [f"{CLASS[t]}_as_{CLASS[p]}" for t in (1, 2, 3) for p in (1, 2, 3) if t != p]


def softmax(z):
    z = z - z.max(axis=0, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=0, keepdims=True)


def probs(L, cal, regions):
    """L (K, n) raw logits -> calibrated probabilities (K, n), same rules as evaluate_calibration.py."""
    if cal["method"] == "temperature" and cal["region"] == "all":
        return softmax(L / np.float32(cal["T"]))
    P = softmax(L)
    m = regions[cal["dilate"]] if cal["region"] == "pred" else np.ones(L.shape[1], bool)
    Lm = L[:, m]
    if cal["method"] == "isotonic":
        P[:, m] = iso.apply(softmax(Lm), cal, R=Lm.argmax(axis=0))
    elif cal["method"] == "predclass":
        P[:, m] = softmax(Lm / np.asarray(cal["T_by_pred_class"], dtype=np.float32)[Lm.argmax(axis=0)][None])
    else:
        P[:, m] = softmax(Lm / np.float32(cal["T"]))
    return P


N_REGION = np.zeros(len(cases))
N_CLASS = np.zeros((len(cases), 4))  # ground-truth voxels per class inside the organ region
C = {c: {t: {k: np.zeros(len(cases)) for k in KEYS} for t in a.cutoffs} for c in NAMES}
t0 = time.time()
for i, cid in enumerate(cases):
    z = np.load(cache / f"{cid}.npz")
    L = z["logits"].astype(np.float32)
    Y = z["label"].reshape(-1)
    raw_pred3d = L.argmax(axis=0)
    dil = {d for d in [a.outside_dilation] + [c["dilate"] for c in CALS.values() if c["region"] == "pred"]}
    regions = {d: (binary_dilation(raw_pred3d != 0, structure=ST, iterations=d) if d else raw_pred3d != 0).reshape(-1)
               for d in dil}
    L = L.reshape(L.shape[0], -1)
    raw_pred = raw_pred3d.reshape(-1)
    organ = (Y != 0) | (raw_pred != 0)
    Yo = Y[organ]
    inside = regions[a.outside_dilation][organ]
    N_REGION[i] = organ.sum()
    N_CLASS[i] = np.bincount(Yo, minlength=4)
    for c in NAMES:
        P = probs(L, CALS[c], regions)[:, organ]
        pred, conf = P.argmax(axis=0), P.max(axis=0)
        for t in a.cutoffs:
            w = (pred != Yo) & (conf >= t)
            r = C[c][t]
            r["wrong"][i] = w.sum()
            miss = w & (Yo != 0) & (pred == 0)
            r["missed"][i] = miss.sum()
            r["false_organ"][i] = (w & (Yo == 0)).sum()
            r["confusion"][i] = (w & (Yo != 0) & (pred != 0)).sum()
            r["outside"][i] = (w & ~inside).sum()
            r["missed_outside"][i] = (miss & ~inside).sum()
            for k in (1, 2, 3):
                r[f"missed_{CLASS[k]}"][i] = (miss & (Yo == k)).sum()
                for p in (1, 2, 3):
                    if p != k:
                        r[f"{CLASS[k]}_as_{CLASS[p]}"][i] = (w & (Yo == k) & (pred == p)).sum()
    print(f"[{i + 1}/{len(cases)}] {cid}  {time.time() - t0:.0f}s", flush=True)

rng = np.random.default_rng(a.seed)
BOOT = rng.integers(0, len(cases), size=(a.bootstrap, len(cases)))


def pct(num, den):
    """pooled percentage with a patient-bootstrap 95% interval."""
    v = 100 * num.sum() / den.sum() if den.sum() else float("nan")
    b = 100 * num[BOOT].sum(1) / np.maximum(den[BOOT].sum(1), 1)
    return {"value": float(v), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


res = {"cache": str(cache), "split": a.split, "n_cases": len(cases), "cases": cases,
       "region": "organ region: label != 0 OR raw argmax != 0",
       "outside_means": f"farther than {a.outside_dilation} voxels from the raw predicted organ",
       "organ_region_voxels": int(N_REGION.sum()),
       "gt_voxels_in_region": {CLASS[k]: int(N_CLASS[:, k].sum()) for k in range(4)},
       "percent_of_organ_region": {}, "percent_of_class": {}}
for c in NAMES:
    res["percent_of_organ_region"][c] = {str(t): {k: pct(v, N_REGION) for k, v in C[c][t].items()} for t in a.cutoffs}
    # missed organ as a share of that class's true voxels (e.g. what fraction of all tumor is missed at >= t)
    res["percent_of_class"][c] = {str(t): {f"missed_{CLASS[k]}": pct(C[c][t][f"missed_{CLASS[k]}"], N_CLASS[:, k])
                                          for k in (1, 2, 3)} for t in a.cutoffs}
res["per_case"] = {cid: {"organ_region_voxels": int(N_REGION[i]),
                         **{f"{c}@{t}": {k: int(C[c][t][k][i]) for k in ("wrong", "missed", "missed_outside")}
                            for c in NAMES for t in a.cutoffs}} for i, cid in enumerate(cases)}
json.dump(res, open(out / "confident_misses.json", "w"), indent=1)

for t in a.cutoffs:
    print(f"\nWrong with confidence >= {t}, % of organ-region voxels ({len(cases)} cases, {int(N_REGION.sum()):,} voxels)")
    print(f"{'calibrator':24s}{'all wrong':>16s}{'missed organ':>16s}{'  ..outside':>14s}{'false organ':>14s}{'confusion':>12s}")
    for c in NAMES:
        r = res["percent_of_organ_region"][c][str(t)]
        f = lambda k: f"{r[k]['value']:.2f}"
        ci = r["wrong"]["ci95"]
        print(f"{c:24s}{f('wrong'):>6s} [{ci[0]:.2f},{ci[1]:.2f}]{f('missed'):>10s}{f('missed_outside'):>14s}"
              f"{f('false_organ'):>14s}{f('confusion'):>12s}")
    print("  missed at this confidence, % of each class's true voxels (raw):",
          {k: round(v["value"], 2) for k, v in res["percent_of_class"]["T1"][str(t)].items()})
print(f"\nwrote {out / 'confident_misses.json'}")
