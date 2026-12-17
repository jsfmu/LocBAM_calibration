"""Report figures for single cases, from the cached logits of the frozen checkpoint (no model run).

For each case writes to --out:
  overlay_<case>.png     CT with ground truth (outline) and prediction (fill) in the three planes, through the
                         slice with the most tumor. Planes are taken from the RAS (x, y, z) grid of the cache:
                         axial = [:, :, z], coronal = [:, y, :], sagittal = [x, :, :].
  confidence_<case>.png  one axial slice: ground truth, prediction, raw top-label confidence, calibrated
                         top-label confidence; voxels that are WRONG with confidence >= --cutoff are outlined.

The CT is recomputed with the cache's own validation transforms (as in build_display_cache.py) and the
recomputed label is checked voxel-for-voxel against the cached one, so CT and probabilities line up.

  python Src/Analyses/Calibration/case_figures.py --cache Data/cache/851c43ca5339 \
      --cases case_00281 case_00531 --out Doc/results/figures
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
ap.add_argument("--cutoff", type=float, default=0.99)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cache, out = Path(a.cache), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cal = json.load(open(cache / a.calibrator))
assert cal["method"] == "predclass" and cal["region"] == "pred"
by_version = {v: f for f, v in PREPROCESSING.values()}
ST = generate_binary_structure(3, 1)

mpl.rcParams.update({"font.family": "serif", "font.size": 9})
NAMES = ["kidney", "tumor", "cyst"]
COL = ["#E69F00", "#D55E00", "#0072B2"]  # colour-blind safe (Okabe-Ito)
FILL = ListedColormap(["none"] + COL)


def softmax(z):
    z = z - z.max(axis=0, keepdims=True)
    np.exp(z, out=z)
    return z / z.sum(axis=0, keepdims=True)


def plane(vol, kind, idx):
    if kind == "axial":      # (x, y) at z: anterior up, patient right on the left
        return np.flipud(vol[:, :, idx].T)[:, ::-1]
    if kind == "coronal":    # (x, z) at y: superior up, patient right on the left
        return np.flipud(vol[:, idx, :].T)[:, ::-1]
    return np.flipud(vol[idx, :, :].T)[:, ::-1]  # sagittal (y, z) at x: superior up, anterior on the left


def outline(ax, mask, color, lw=0.8):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw)


for cid in a.cases:
    z = np.load(cache / f"{cid}.npz")
    meta = json.loads(str(z["meta"]))
    L = z["logits"].astype(np.float32)
    Y = z["label"]
    data = by_version[meta["preprocessing_version"]]()({"image": meta["image_path"], "label": meta["label_path"]})
    lab = data["label"][0].numpy().astype(np.uint8)
    if lab.shape != Y.shape or not np.array_equal(lab, Y):
        raise RuntimeError(f"{cid}: recomputed label does not match the cached one")
    ct = np.clip(data["image"][0].numpy(), 0, 1)

    pred = L.argmax(axis=0)
    region = binary_dilation(pred != 0, structure=ST, iterations=int(cal["dilate"]))
    T = np.where(region, np.asarray(cal["T_by_pred_class"], dtype=np.float32)[pred], np.float32(1.0))
    conf_raw = softmax(L.copy()).max(axis=0)
    conf_cal = softmax(L / T[None]).max(axis=0)
    organ = (Y != 0) | (pred != 0)
    bad_raw = organ & (pred != Y) & (conf_raw >= a.cutoff)
    bad_cal = organ & (pred != Y) & (conf_cal >= a.cutoff)

    # slice through the most tumor (fall back to most organ)
    tum = (Y == 2) | (pred == 2)
    src = tum if tum.any() else (Y != 0)
    zi = int(src.sum(axis=(0, 1)).argmax()); yi = int(src.sum(axis=(0, 2)).argmax()); xi = int(src.sum(axis=(1, 2)).argmax())

    # Figure 1: three-plane overlay
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, kind, idx in zip(axs, ["axial", "coronal", "sagittal"], [zi, yi, xi]):
        ax.imshow(plane(ct, kind, idx), cmap="gray", interpolation="nearest")
        ax.imshow(plane(np.where(pred > 0, pred, 0), kind, idx), cmap=FILL, vmin=0, vmax=3, alpha=0.45,
                  interpolation="nearest")
        for k in (1, 2, 3):
            outline(ax, plane(Y == k, kind, idx), COL[k - 1])
        ax.set_title(f"{kind.capitalize()}", fontsize=9); ax.axis("off")
    fig.legend(handles=[Patch(color=COL[i], label=NAMES[i]) for i in range(3)], loc="lower center", ncol=3,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{cid}: prediction (fill) and ground truth (outline)", fontsize=9)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / f"overlay_{cid}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    # Figure 2: raw vs calibrated confidence on one axial slice
    pick = lambda v: plane(v, "axial", zi)  # noqa: E731
    fig, axs = plt.subplots(1, 5, figsize=(7.4, 2.3), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.06]})
    cax, axs = axs[4], axs[:4]
    for ax, title, lbl in [(axs[0], "Ground truth", Y), (axs[1], "Prediction", pred)]:
        ax.imshow(pick(ct), cmap="gray"); ax.imshow(pick(np.where(lbl > 0, lbl, 0)), cmap=FILL, vmin=0, vmax=3,
                                                    alpha=0.55, interpolation="nearest")
        ax.set_title(f"{title}\n", fontsize=8); ax.axis("off")
    for ax, title, conf, bad in [(axs[2], "Confidence, raw", conf_raw, bad_raw),
                                 (axs[3], "Confidence, calibrated", conf_cal, bad_cal)]:
        ax.imshow(pick(ct), cmap="gray")
        im = ax.imshow(np.ma.masked_where(~pick(organ | region), pick(conf)), cmap="viridis", vmin=0.3, vmax=1,
                       interpolation="nearest")
        outline(ax, pick(bad), "#FF2D2D", lw=0.9)
        n = int(bad[:, :, zi].sum())
        ax.set_title(f"{title}\n{n} wrong at ≥{a.cutoff:g}", fontsize=8); ax.axis("off")
    cb = fig.colorbar(im, cax=cax); cb.set_label("top-label confidence", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.legend(handles=[Patch(color=COL[i], label=NAMES[i]) for i in range(3)] +
               [Patch(facecolor="none", edgecolor="#FF2D2D", label=f"wrong, confidence ≥ {a.cutoff:g}")],
               loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.45, -0.04))
    fig.savefig(out / f"confidence_{cid}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    summary = {"case": cid, "axial_slice_z": zi, "organ_region_voxels": int(organ.sum()),
               "wrong_at_cutoff_raw": int(bad_raw.sum()), "wrong_at_cutoff_calibrated": int(bad_cal.sum()),
               "wrong_at_cutoff_raw_outside_calibrated_region": int((bad_raw & ~region).sum())}
    json.dump(summary, open(out / f"{cid}.json", "w"), indent=1)
    print(summary)
