"""Original vs calibrated for one case: overconfidence vs what a fixed cut-off finds (cached logits, no model run).

The argmax segmentation of the two is identical by construction (a temperature never changes the most likely
class), so an argmax overlay looks the same for both. The differences are in the PROBABILITIES:
  - the original is more confident than it is accurate (overconfident);
  - at a fixed cut-off on p(class) the original finds more tumor (higher recall / Dice at that cut-off),
    because calibration lowers p(tumor) (T_tumor = 2.51).

For each case writes to --out:
  tradeoff_<case>.png   rows = original, calibrated; columns = what p >= --cutoff calls kidney/tumor (ground truth
                        outlined), top-label confidence, p(tumor); right column = confidence change (calibrated -
                        original) and a confidence-vs-accuracy bar chart. Axial slice where the two cut-off
                        segmentations differ most, cropped to the organs.
  tradeoff_<case>.json  the numbers in the figure for the whole volume.

  python Src/Analyses/Calibration/case_tradeoff.py --cache Data/cache/851c43ca5339 \
      --cases case_00531 case_00281 --out Doc/results/calibrated_vs_raw/cases
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation, generate_binary_structure

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_logits import PREPROCESSING  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--cases", nargs="+", required=True)
ap.add_argument("--calibrator", default="calib_pred8_predclass.json")
ap.add_argument("--cutoff", type=float, default=0.5)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cache, out = Path(a.cache), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cal = json.load(open(cache / a.calibrator))
assert cal["method"] == "predclass" and cal["region"] == "pred"
by_version = {v: f for f, v in PREPROCESSING.values()}
ST = generate_binary_structure(3, 1)
mpl.rcParams.update({"font.family": "serif", "font.size": 8})
COL = ["#E69F00", "#D55E00", "#0072B2"]  # kidney, tumor, cyst (Okabe-Ito, as in case_figures.py)
FILL = ListedColormap(["none"] + COL)


def softmax(z):
    z = z - z.max(axis=0, keepdims=True)
    np.exp(z, out=z)
    return z / z.sum(axis=0, keepdims=True)


def axial(vol, z):  # (x, y) at z: anterior up, patient right on the left (same as case_figures.py)
    return np.flipud(vol[:, :, z].T)[:, ::-1]


def seg_at(P, t):  # class with p >= t (highest such p wins); 0 where none passes
    s = np.zeros(P.shape[1:], np.uint8)
    best = np.zeros(P.shape[1:], np.float32)
    for k in (1, 2, 3):
        m = (P[k] >= t) & (P[k] > best)
        s[m], best[m] = k, P[k][m]
    return s


def stats(P, Y, org, reg, t):
    conf, am = P.max(axis=0), P.argmax(axis=0)
    r = {"organ_region": {"mean_confidence": float(conf[org].mean()), "accuracy": float((am == Y)[org].mean())},
         "calibrated_region": {"mean_confidence": float(conf[reg].mean()), "accuracy": float((am == Y)[reg].mean())}}
    for k, n in ((1, "kidney"), (2, "tumor")):
        s, g = P[k] >= t, Y == k
        tp = int((s & g).sum())
        r[f"{n}_at_cutoff"] = {"found": int(s.sum()), "true": int(g.sum()), "recall": tp / max(int(g.sum()), 1),
                               "precision": tp / max(int(s.sum()), 1), "dice": 2 * tp / max(int(s.sum() + g.sum()), 1)}
    return r


for cid in a.cases:
    z = np.load(cache / f"{cid}.npz")
    meta = json.loads(str(z["meta"]))
    L, Y = z["logits"].astype(np.float32), z["label"]
    data = by_version[meta["preprocessing_version"]]()({"image": meta["image_path"], "label": meta["label_path"]})
    if not np.array_equal(data["label"][0].numpy().astype(np.uint8), Y):
        raise RuntimeError(f"{cid}: recomputed label does not match the cached one")
    ct = np.clip(data["image"][0].numpy(), 0, 1)

    pred = L.argmax(axis=0)
    reg = binary_dilation(pred != 0, structure=ST, iterations=int(cal["dilate"]))
    T = np.where(reg, np.asarray(cal["T_by_pred_class"], dtype=np.float32)[pred], np.float32(1.0))
    P = {"orig": softmax(L.copy()), "cal": softmax(L / T[None])}
    assert np.array_equal(P["cal"].argmax(0), pred), "argmax changed: not a temperature calibrator"
    org = (Y != 0) | (pred != 0)
    S = {k: seg_at(v, a.cutoff) for k, v in P.items()}
    st = {k: stats(v, Y, org, reg, a.cutoff) for k, v in P.items()}

    # slice where the two cut-off segmentations differ most (fallback: most tumor)
    diff = (S["orig"] != S["cal"]).sum(axis=(0, 1))
    zi = int(diff.argmax()) if diff.max() > 0 else int(((Y == 2) | (pred == 2)).sum(axis=(0, 1)).argmax())
    box = axial(org | reg, zi)
    ys, xs = np.nonzero(box)
    pad = 12
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, box.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, box.shape[1])
    crop = lambda v: axial(v, zi)[y0:y1, x0:x1]  # noqa: E731

    fig = plt.figure(figsize=(7.4, 4.5))
    X = [0.075, 0.300, 0.525, 0.760]   # column left edges (figure fraction)
    CW, RH = 0.215, 0.33                # panel width, row height
    ROWY = [0.545, 0.165]               # row bottoms
    names = {"orig": "Original (T = 1)", "cal": "Calibrated (per-class T)"}
    TITLES = [f"called at p ≥ {a.cutoff:g} (fill)\nground truth (outline)", "top-label confidence", "p(tumor)",
              "confidence change\ncalibrated − original"]
    for j, t in enumerate(TITLES):
        fig.text(X[j] + CW / 2, ROWY[0] + RH + 0.015, t, ha="center", va="bottom", fontsize=7.5)
    ims = {}
    for r, key in enumerate(("orig", "cal")):
        s_, p = st[key], P[key]
        tu = s_["tumor_at_cutoff"]
        fig.text(0.045, ROWY[r] + RH / 2, names[key], rotation=90, ha="center", va="center", fontsize=8.5)
        ax = fig.add_axes([X[0], ROWY[r], CW, RH])
        ax.imshow(crop(ct), cmap="gray")
        ax.imshow(crop(np.where(S[key] > 0, S[key], 0)), cmap=FILL, vmin=0, vmax=3, alpha=0.6, interpolation="nearest")
        for k in (1, 2):
            m = crop(Y == k)
            if m.any():
                ax.contour(m.astype(float), levels=[0.5], colors=[COL[k - 1]], linewidths=0.8)
        ax.axis("off")
        fig.text(X[0] + CW / 2, ROWY[r] - 0.012, f"tumor at p ≥ {a.cutoff:g}, whole volume: recall {tu['recall']:.3f}, "
                 f"Dice {tu['dice']:.3f}", ha="center", va="top", fontsize=6.2)
        for j, (v, cmap, lo) in enumerate([(p.max(axis=0), "viridis", 0.3), (p[2], "magma", 0.0)], start=1):
            ax = fig.add_axes([X[j], ROWY[r], CW, RH])
            ax.imshow(crop(ct), cmap="gray")
            ims[j] = ax.imshow(np.ma.masked_where(~crop(org | reg), crop(v)), cmap=cmap, vmin=lo, vmax=1,
                               interpolation="nearest")
            ax.axis("off")
    for j in (1, 2):
        cb = fig.colorbar(ims[j], cax=fig.add_axes([X[j] + 0.02, 0.085, CW - 0.04, 0.018]), orientation="horizontal")
        cb.ax.tick_params(labelsize=6)

    ax = fig.add_axes([X[3], ROWY[0], CW, RH])
    d = P["cal"].max(axis=0) - P["orig"].max(axis=0)
    ax.imshow(crop(ct), cmap="gray")
    im = ax.imshow(np.ma.masked_where(~crop(org | reg), crop(d)), cmap="RdBu", vmin=-0.4, vmax=0.4, interpolation="nearest")
    ax.contour(crop(reg).astype(float), levels=[0.5], colors=["#00C853"], linewidths=0.6, linestyles="--")
    ax.axis("off")
    cb = fig.colorbar(im, cax=fig.add_axes([X[3] + 0.02, ROWY[0] - 0.035, CW - 0.04, 0.018]), orientation="horizontal")
    cb.ax.tick_params(labelsize=6)
    fig.text(X[3] + CW / 2, ROWY[0] - 0.075, "red = calibrated less confident;\ngreen dashed = calibrated region",
             ha="center", va="top", fontsize=6)

    ax = fig.add_axes([X[3] + 0.035, 0.12, CW - 0.035, 0.27])
    xx = np.arange(2)
    for i, (key, c) in enumerate((("orig", "#555555"), ("cal", "#0072B2"))):
        ax.bar(xx + (i - 0.5) * 0.34, [st[key]["calibrated_region"]["mean_confidence"], st[key]["organ_region"]["mean_confidence"]],
               0.34, color=c, label=names[key].split(" (")[0].lower() + " confidence")
    for xi, v in zip(xx, [st["orig"]["calibrated_region"]["accuracy"], st["orig"]["organ_region"]["accuracy"]]):
        ax.plot([xi - 0.4, xi + 0.4], [v, v], "k-", lw=1.5)
    ax.plot([], [], "k-", lw=1.5, label="accuracy (same)")
    ax.set_xticks(xx); ax.set_xticklabels(["near\nprediction", "organ\nregion"], fontsize=6)
    ax.set_ylim(0, 1.55); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", borderaxespad=0.1, handlelength=1.2)
    ax.set_title("bar above line = overconfident", fontsize=6.3, pad=2)

    fig.legend(handles=[Patch(color=COL[0], label="kidney"), Patch(color=COL[1], label="tumor")],
               loc="lower left", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.07, 0.02))
    fig.suptitle(f"{cid}: identical argmax segmentation; the original is more confident and calls more tumor at a "
                 f"fixed cut-off (axial slice {zi})", fontsize=8.2, y=0.985)
    fig.savefig(out / f"tradeoff_{cid}.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    res = {"case": cid, "cutoff": a.cutoff, "axial_slice": zi, "argmax_identical": True,
           "gt_tumor_voxels_outside_calibrated_region": int(((Y == 2) & ~reg).sum()), **st}
    json.dump(res, open(out / f"tradeoff_{cid}.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("case", "axial_slice", "gt_tumor_voxels_outside_calibrated_region")}),
          {k: (round(v["tumor_at_cutoff"]["dice"], 3), round(v["calibrated_region"]["mean_confidence"], 3)) for k, v in st.items()})
