import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Calibrated vs uncalibrated (original) LocBAM UNet: head-to-head benchmarks

Compares the **original model** (raw softmax, T = 1) with the **calibrated model** (per-predicted-class
temperature applied within 8 voxels of the predicted organ, `calib_pred8_predclass`). The one global temperature
(T = 0.947, the original plan) is shown as a reference column where useful.

Both are the *same network and the same checkpoint*; calibration only rescales the logits afterwards.

| Section | Data | Status |
|---|---|---|
| 1. Head-to-head calibration metrics | 316 confirmation cases | **CONFIRMED** (pre-registered) |
| 2. Segmentation at argmax | 316 | **CONFIRMED** (H7) |
| 3. The tradeoff: fixed cut-off vs matched operating point | 316 | descriptive (not pre-registered) |
| 4. Per-patient wins and losses | 316 | descriptive |
| 5. Reliability diagrams | 316 | descriptive |
| 6. Usefulness and confident misses | 49 test patients | **EXPLORATORY** |
| 7. Screenshots | 2 cases | illustrative |
| 8. Scorecard | all of the above | |

Every number is read from files in `Doc/results/`; nothing is re-run. Outputs go to `Doc/results/calibrated_vs_raw/`.""")

code("""import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

REPO = Path.cwd()
while not (REPO / "Doc").is_dir():
    REPO = REPO.parent
R = REPO / "Doc/results"
OUT = R / "calibrated_vs_raw"
OUT.mkdir(parents=True, exist_ok=True)

M = json.load(open(R / "confirmation/metrics.json"))
USE8 = json.load(open(R / "exploratory_usefulness/usefulness_pred8.json"))
USE = json.load(open(R / "exploratory_usefulness/usefulness.json"))
CM = json.load(open(R / "exploratory_confident_misses/confident_misses.json"))

RAW, CAL, GT = "T1", "calib_pred8_predclass", "temperature"
NAME = {RAW: "Original (raw, T=1)", CAL: "Calibrated (per-class T)", GT: "Global T=0.947"}
COL = {RAW: "#555555", CAL: "#0072B2", GT: "#E69F00"}
CLASSES = ["kidney", "tumor", "cyst"]
mpl.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.float_format", lambda v: f"{v:.5g}")
print("confirmation cases:", len(M["per_case"]), "| bootstrap:", M["bootstrap"], "| seed:", M["seed"])
print("organ region =", M["fg_region"])""")

md("""## 1. Head-to-head calibration metrics (316 confirmation cases) — CONFIRMED

Pooled over all voxels of all 316 cases; 95% paired patient-bootstrap intervals for the change vs the original.
Lower is better for every metric. *Whole volume* is dominated by easy background; *organ region* is where
truth or raw prediction is kidney/tumor/cyst, i.e. where the decisions are.""")

code("""ROWS = [("nll", "NLL, whole volume (primary, H1)"), ("nll_fg", "NLL, organ region (H2)"),
        ("brier", "Brier, whole volume (H3)"), ("brier_fg", "Brier, organ region"),
        ("ece_top_fg", "Top-label ECE, organ region (H4)"), ("ece_tumor_fg", "Tumor ECE, organ region (H5)"),
        ("ece_kidney_fg", "Kidney ECE, organ region (H6)"), ("ece_cyst_fg", "Cyst ECE, organ region"),
        ("ece_top", "Top-label ECE, whole volume"), ("ece_kidney", "Kidney ECE, whole volume"),
        ("ece_tumor", "Tumor ECE, whole volume"), ("ece_cyst", "Cyst ECE, whole volume")]

def ci(d):
    lo, hi = d["ci95"]
    return f"{d['value']:+.3g} [{lo:+.3g}, {hi:+.3g}]"

def verdict(d):
    lo, hi = d["ci95"]
    return "calibrated better" if hi < 0 else ("original better" if lo > 0 else "no clear difference")

rows = []
for k, name in ROWS:
    p, dl = M["pooled"], M["delta_vs_T1"]
    rows.append({"metric": name, "original": p[RAW][k]["value"], "calibrated": p[CAL][k]["value"],
                 "change (calibrated − original) [95% CI]": ci(dl[CAL][k]),
                 "relative change": f"{100 * dl[CAL][k]['value'] / p[RAW][k]['value']:+.1f}%",
                 "verdict": verdict(dl[CAL][k]),
                 "global T=0.947 change": ci(dl[GT][k])})
T1 = pd.DataFrame(rows)
T1.to_csv(OUT / "table1_head_to_head.csv", index=False)
(OUT / "table1_head_to_head.md").write_text(T1.to_markdown(index=False))
display(T1)""")

md("""**Reading.** Every organ-region metric improves (NLL −14%, top-label ECE −35%). The only metrics where the
original is better are whole-volume ECE values (kidney, top-label), which are ~100× smaller than the
organ-region values because the whole volume is mostly certain background: a tiny side effect, not a tradeoff
that matters. The global temperature makes the organ region *worse* (NLL +0.041).""")

md("""## 2. Segmentation at argmax (316) — CONFIRMED (H7)

A temperature divides all four logits of a voxel by the same number, so the most likely class never changes.
The default segmentation is therefore **identical** — not just statistically similar.""")

code("""rows = []
for c in CLASSES:
    a, b = M["argmax_dice_pooled"][RAW][c], M["argmax_dice_pooled"][CAL][c]
    d = M["delta_dice_vs_T1"][CAL][c]
    rows.append({"class": c, "Dice original": a["value"], "Dice calibrated": b["value"],
                 "CI original": a["ci95"], "change": d["value"] if isinstance(d, dict) else d})
T2 = pd.DataFrame(rows)
T2.to_csv(OUT / "table2_argmax_dice.csv", index=False)
same = sum(M["per_case"][k][RAW]["argmax_dice"] == M["per_case"][k][CAL]["argmax_dice"] for k in M["per_case"])
print(f"per-patient argmax Dice identical in {same} / {len(M['per_case'])} cases")
display(T2)""")

md("""## 3. The tradeoff (316)

The tradeoff appears **only if you threshold the probabilities yourself** (e.g. "call tumor where p(tumor) ≥ 0.5")
instead of taking the argmax. Calibration lowers the tumor probabilities (T_tumor = 2.51), so at the *same
cut-off* fewer voxels pass: recall drops, precision rises.

The question is whether that is a loss or just a relabelled dial. Table 3b compares the two models at the
**same recall**: if precision is the same, nothing is lost — the calibrated model just needs a lower cut-off.

Pooled voxel counts over all 316 cases, from the threshold sweeps in `metrics.json` (cut-offs 0.00–0.99 in steps of 0.01).""")

code("""SW = M["threshold_sweeps"]
def at(cal, cls, t):
    return min(SW[cal][cls], key=lambda r: abs(r["t"] - t))

rows = []
for cls in CLASSES:
    for t in (0.1, 0.25, 0.5, 0.75, 0.9):
        a, b = at(RAW, cls, t), at(CAL, cls, t)
        rows.append({"class": cls, "cut-off t": t,
                     "recall orig": a["recall"], "recall cal": b["recall"], "Δ recall": b["recall"] - a["recall"],
                     "precision orig": a["precision"], "precision cal": b["precision"],
                     "Δ precision": b["precision"] - a["precision"],
                     "Dice orig": a["dice"], "Dice cal": b["dice"], "Δ Dice": b["dice"] - a["dice"]})
T3a = pd.DataFrame(rows)
T3a.to_csv(OUT / "table3a_fixed_cutoff.csv", index=False)
(OUT / "table3a_fixed_cutoff.md").write_text(T3a.to_markdown(index=False, floatfmt=".3f"))
display(Markdown("**Table 3a. Same cut-off on p(class)**")); display(T3a.round(3))""")

code("""def prec_at_recall(cal, cls, r):
    pts = sorted((x["recall"], x["precision"]) for x in SW[cal][cls] if x["tp"] + x["fp"] > 0)
    rec, pre = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    return float(np.interp(r, rec, pre)) if rec.min() <= r <= rec.max() else np.nan

def cut_for_recall(cal, cls, r):
    rows_ = [x for x in SW[cal][cls] if x["tp"] + x["fp"] > 0]
    ts, rec = np.array([x["t"] for x in rows_]), np.array([x["recall"] for x in rows_])
    return float(np.interp(-r, -rec, ts)) if rec.min() <= r <= rec.max() else np.nan  # recall falls with t

rows = []
for cls in CLASSES:
    for r in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        pa, pb = prec_at_recall(RAW, cls, r), prec_at_recall(CAL, cls, r)
        rows.append({"class": cls, "target recall": r, "precision orig": pa, "precision cal": pb, "Δ precision": pb - pa,
                     "cut-off orig": cut_for_recall(RAW, cls, r), "cut-off cal": cut_for_recall(CAL, cls, r)})
T3b = pd.DataFrame(rows).dropna(subset=["precision orig", "precision cal"])
T3b.to_csv(OUT / "table3b_matched_recall.csv", index=False)
(OUT / "table3b_matched_recall.md").write_text(T3b.to_markdown(index=False, floatfmt=".3f"))
display(Markdown("**Table 3b. Same recall (matched operating point)**")); display(T3b.round(3))

best = M["best_threshold_on_test_DO_NOT_REPORT_AS_TUNED"]
T3c = pd.DataFrame([{"class": c, "best Dice orig": best[RAW][c]["dice"], "at t": best[RAW][c]["t"],
                     "best Dice cal": best[CAL][c]["dice"], "at t ": best[CAL][c]["t"],
                     "Δ best Dice": best[CAL][c]["dice"] - best[RAW][c]["dice"]} for c in CLASSES])
T3c.to_csv(OUT / "table3c_best_dice.csv", index=False)
display(Markdown("**Table 3c. Best achievable Dice over all cut-offs** (picked on the same 316 cases: descriptive, "
                 "not a tuned operating point)")); display(T3c.round(3))""")

code("""fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4))
for j, cls in enumerate(["kidney", "tumor", "cyst"]):
    ax = axs[0, j]
    for cal, ls in [(RAW, "-"), (CAL, "-")]:
        t = [x["t"] for x in SW[cal][cls]]
        ax.plot(t, [x["recall"] for x in SW[cal][cls]], ls, color=COL[cal], lw=1.3, label=f"recall, {NAME[cal]}")
        ax.plot(t, [x["precision"] for x in SW[cal][cls]], "--", color=COL[cal], lw=1.1, label=f"precision, {NAME[cal]}")
    ax.axvline(0.5, color="k", lw=0.5, ls=":")
    ax.set_title(cls); ax.set_xlabel("cut-off t on p(class)"); ax.set_ylim(0, 1.02)
    if j == 0: ax.set_ylabel("same cut-off")
    ax = axs[1, j]
    for cal in (RAW, CAL):
        pts = [(x["recall"], x["precision"]) for x in SW[cal][cls] if x["tp"] + x["fp"] > 0 and x["t"] > 0]
        ax.plot(*zip(*pts), color=COL[cal], lw=1.3, label=NAME[cal])
        b = best[cal][cls]; ax.plot(b["recall"], b["precision"], "o", ms=3.5, color=COL[cal])
        p5 = at(cal, cls, 0.5); ax.plot(p5["recall"], p5["precision"], "s", ms=4, mfc="none", color=COL[cal])
    ax.set_xlabel("recall"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    if j == 0: ax.set_ylabel("same recall: precision")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.07))
fig.text(0.5, -0.11, "Bottom row: ○ best Dice, □ cut-off 0.5. Top: dotted line = cut-off 0.5.", ha="center", fontsize=7.5)
plt.tight_layout()
fig.savefig(OUT / "fig_tradeoff_raw_vs_cal.png", dpi=300, bbox_inches="tight"); plt.show()""")

code("""t5 = T3a[T3a["cut-off t"] == 0.5].set_index("class")
t75 = T3a[(T3a["class"] == "tumor") & (T3a["cut-off t"] == 0.75)].iloc[0]
tb = T3b[(T3b["class"] == "tumor")]
display(Markdown(f'''**Reading.**

- **Same cut-off 0.5, tumor:** recall {t5.loc["tumor", "recall orig"]:.3f} → {t5.loc["tumor", "recall cal"]:.3f}
  ({t5.loc["tumor", "Δ recall"]:+.3f}); precision {t5.loc["tumor", "precision orig"]:.3f} → {t5.loc["tumor", "precision cal"]:.3f}
  ({t5.loc["tumor", "Δ precision"]:+.3f}); Dice {t5.loc["tumor", "Dice orig"]:.3f} → {t5.loc["tumor", "Dice cal"]:.3f}.
  This is the apparent tradeoff: at a fixed cut-off, less tumor is found.
- **Same cut-off 0.75, tumor:** recall {t75["recall orig"]:.3f} → {t75["recall cal"]:.3f}, Dice {t75["Dice orig"]:.3f} → {t75["Dice cal"]:.3f}.
  The higher the cut-off, the larger the apparent loss, because calibrated tumor probabilities rarely exceed ~0.75.
- **Same recall, tumor:** precision changes by {tb["Δ precision"].min():+.3f} to {tb["Δ precision"].max():+.3f} across recall
  0.3–0.9 (original slightly better at low recall, calibrated better at high recall). The two precision–recall curves
  lie almost on top of each other.
- **Best achievable Dice:** tumor {best[RAW]["tumor"]["dice"]:.3f} vs {best[CAL]["tumor"]["dice"]:.3f}, kidney
  {best[RAW]["kidney"]["dice"]:.3f} vs {best[CAL]["kidney"]["dice"]:.3f}.
- **Conclusion:** it is the same detector with a re-labelled dial. Calibration does not lose detection ability; a user
  who thresholds must use a lower cut-off on calibrated probabilities to get the same recall (Table 3b, cut-off columns).'''))""")

md("""## 4. Per-patient wins and losses (316)

How many patients does calibration help, and how big are the losses where it hurts? Organ-region metrics
are computed per patient (patients with no organ-region voxels are skipped).""")

code("""PC = M["per_case"]
rows = []
for k, name in [("nll", "NLL, whole volume"), ("nll_fg", "NLL, organ region"), ("brier_fg", "Brier, organ region"),
                ("ece_top_fg", "Top-label ECE, organ region"), ("ece_tumor_fg", "Tumor ECE, organ region"),
                ("ece_kidney_fg", "Kidney ECE, organ region")]:
    a = np.array([PC[c][RAW][k] for c in PC if PC[c][RAW][k] is not None and PC[c][CAL][k] is not None])
    b = np.array([PC[c][CAL][k] for c in PC if PC[c][RAW][k] is not None and PC[c][CAL][k] is not None])
    d = b - a
    rows.append({"metric": name, "patients": len(d), "calibrated better": int((d < 0).sum()),
                 "original better": int((d > 0).sum()), "% calibrated better": 100 * (d < 0).mean(),
                 "median change": np.median(d), "worst loss (largest increase)": d.max(), "best gain": d.min()})
T4 = pd.DataFrame(rows)
T4.to_csv(OUT / "table4_per_patient.csv", index=False)
(OUT / "table4_per_patient.md").write_text(T4.to_markdown(index=False, floatfmt=".4g"))
display(T4)""")

code("""fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
for ax, (k, name) in zip(axs, [("nll_fg", "NLL, organ region"), ("ece_top_fg", "Top-label ECE, organ region"),
                                ("ece_tumor_fg", "Tumor ECE, organ region")]):
    keys = [c for c in PC if PC[c][RAW][k] is not None and PC[c][CAL][k] is not None]
    a = np.array([PC[c][RAW][k] for c in keys]); b = np.array([PC[c][CAL][k] for c in keys])
    ax.scatter(a, b, s=5, alpha=0.6, color=np.where(b < a, COL[CAL], "#D55E00"), lw=0)
    m = max(a.max(), b.max()) * 1.05; ax.plot([0, m], [0, m], "k-", lw=0.6)
    ax.set_xlim(0, m); ax.set_ylim(0, m); ax.set_aspect("equal")
    ax.set_xlabel("original"); ax.set_ylabel("calibrated"); ax.set_title(f"{name}\\n{(b < a).mean():.0%} of patients improved", fontsize=8)
fig.text(0.5, -0.04, "one dot per patient (316); blue = calibrated lower (better), orange = original lower (better)", ha="center", fontsize=7.5)
plt.tight_layout(); fig.savefig(OUT / "fig_per_patient_raw_vs_cal.png", dpi=300, bbox_inches="tight"); plt.show()""")

md("""## 5. Reliability diagrams, original vs calibrated (316, organ region)

Bars below the diagonal = overconfident. Values from the 15-bin reliability tables in `metrics.json`.""")

code("""REL = M["reliability"]
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.2))
for ax, key in zip(axs, ["top_label", "kidney", "tumor", "cyst"]):
    for cal, mk in [(RAW, "o-"), (CAL, "s-")]:
        b = [x for x in REL[cal]["fg"][key] if x["n"]]
        ax.plot([x["mean_p"] for x in b], [x["freq"] for x in b], mk, ms=2.5, lw=1.1, color=COL[cal], label=NAME[cal])
    ax.plot([0, 1], [0, 1], "k:", lw=0.6)
    e = {cal: M["pooled"][cal]["ece_top_fg" if key == "top_label" else f"ece_{key}_fg"]["value"] for cal in (RAW, CAL)}
    ax.set_title(f"{key.replace('_', '-')}\\nECE {e[RAW]:.3f} → {e[CAL]:.3f}", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
axs[0].set_ylabel("observed")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
plt.tight_layout(); fig.savefig(OUT / "fig_reliability_raw_vs_cal.png", dpi=300, bbox_inches="tight"); plt.show()""")

md("""## 6. Usefulness and confident misses (49 test patients) — EXPLORATORY

Analysed after looking at these patients; report as hypotheses, not confirmed findings.""")

code("""rows = []
for region, U in [("reviewer region (pred + 8 vox, no labels)", USE8), ("organ region (uses labels)", USE)]:
    for cal in (RAW, CAL):
        v = U["voxel"][cal]
        rows.append({"region": region, "model": NAME[cal], "AURC": v["aurc"], "AURC CI": v["aurc_ci95"],
                     "honesty gap": v["honesty_gap"], "gap CI": v["honesty_gap_ci95"]})
T6a = pd.DataFrame(rows)
T6a.to_csv(OUT / "table6a_flag_for_review.csv", index=False)
display(Markdown("**Table 6a. Flag-for-review: ranking (AURC) and honesty gap** (lower is better)")); display(T6a)

rows = []
for cal in (RAW, CAL):
    for c in ("kidney", "tumor"):
        v = USE["case"][cal][c]
        rows.append({"model": NAME[cal], "class": c, "MAE": v["mae"], "bias (expected − actual)": v["bias"], "Spearman": v["spearman"]})
T6b = pd.DataFrame(rows)
T6b.to_csv(OUT / "table6b_quality_estimate.csv", index=False)
display(Markdown("**Table 6b. Per-patient expected-Dice estimate vs actual Dice**")); display(T6b)

rows = []
for cut in ("0.9", "0.99"):
    for cal in (RAW, CAL):
        po, pc = CM["percent_of_organ_region"][cal][cut], CM["percent_of_class"][cal][cut]
        rows.append({"confidence ≥": cut, "model": NAME[cal],
                     "% organ region wrong": po["wrong"]["value"], "CI": [round(x, 1) for x in po["wrong"]["ci95"]],
                     "% organ region missed (organ → background)": po["missed"]["value"],
                     "% missed outside calibrated region": po["outside"]["value"],
                     "% of true tumor missed": pc["missed_tumor"]["value"],
                     "% of true kidney missed": pc["missed_kidney"]["value"]})
T6c = pd.DataFrame(rows)
T6c.to_csv(OUT / "table6c_confident_misses.csv", index=False)
display(Markdown("**Table 6c. Confidently wrong voxels**")); display(T6c.round(2))""")

md("""**Reading.**
- **Reviewer region:** ranking is unchanged (AURC 0.0282 vs 0.0269, CIs overlap) while the honesty gap closes
  (0.032 → 0.001): a confidence cut-off now delivers the error rate it promises.
- **Organ region (uses labels):** AURC gets *worse* after calibration (0.231 → 0.311). This is the confident-miss
  effect: missed organ far from the prediction keeps its raw near-certain confidence, while calibration lowers
  confidence near the prediction, so the misses move up the ranking.
- **Quality estimate:** tumor bias +0.151 → +0.010 (gain); kidney MAE 0.035 → 0.068 (loss: estimate becomes pessimistic).
- **Confident misses:** fewer after calibration, but most that remain lie outside the calibrated region, by design.""")

md("""## 7. Screenshots

**3D viewer, original vs calibrated** (made by `viewer_screenshots.py` from the 49-patient viewer).
Top row: confidence on the true organ (magma; dark = unsure or missed). Bottom row: the region each model would
call kidney/tumor/cyst at a fixed cut-off p ≥ 0.5 — the calibrated tumor shell (blue) is smaller: the tradeoff, seen directly.""")

code("""for cid in ("case_00281", "case_00531"):
    display(Markdown(f"**{cid}**")); display(Image(filename=str(OUT / f"screenshots/viewer_{cid}_raw_vs_cal.png"), width=900))""")

md("""**Axial slice: original vs calibrated top-label confidence** (`case_figures.py`). Red outline = wrong with confidence ≥ 0.99.""")

code("""for cid in ("case_00281", "case_00531"):
    s = json.load(open(R / f"figures/{cid}.json"))
    display(Markdown(f"**{cid}**: wrong at ≥ 0.99 in the whole volume: original {s['wrong_at_cutoff_raw']:,} → "
                     f"calibrated {s['wrong_at_cutoff_calibrated']:,} "
                     f"({s['wrong_at_cutoff_raw_outside_calibrated_region']:,} of the original's lie outside the calibrated region)"))
    display(Image(filename=str(R / f"figures/confidence_{cid}.png"), width=900))""")

md("""**Why the argmax pictures look identical, and where the difference is** (`case_tradeoff.py`).
The argmax segmentation is the same by construction, so an overlay of it cannot differ. The difference is in the
probabilities: the original is more confident than it is accurate, and at a fixed cut-off (here p ≥ 0.5) it calls
more tumor. Slice chosen where the two cut-off segmentations differ most.""")

code("""rows = []
for cid in ("case_00531", "case_00281"):
    s = json.load(open(OUT / f"cases/tradeoff_{cid}.json"))
    for key, nm in (("orig", NAME[RAW]), ("cal", NAME[CAL])):
        rows.append({"case": cid, "model": nm,
                     "confidence near prediction": s[key]["calibrated_region"]["mean_confidence"],
                     "accuracy near prediction": s[key]["calibrated_region"]["accuracy"],
                     "confidence, organ region": s[key]["organ_region"]["mean_confidence"],
                     "accuracy, organ region": s[key]["organ_region"]["accuracy"],
                     "tumor recall @0.5": s[key]["tumor_at_cutoff"]["recall"], "tumor Dice @0.5": s[key]["tumor_at_cutoff"]["dice"],
                     "true tumor outside calibrated region": s["gt_tumor_voxels_outside_calibrated_region"]})
T7 = pd.DataFrame(rows); T7.to_csv(OUT / "table7_case_tradeoff.csv", index=False); display(T7.round(3))
for cid in ("case_00531", "case_00281"):
    display(Image(filename=str(OUT / f"cases/tradeoff_{cid}.png"), width=900))""")

md("""## 8. Scorecard: what calibration gains and what it costs""")

code("""p, dl = M["pooled"], M["delta_vs_T1"]
t5t = T3a[(T3a["class"] == "tumor") & (T3a["cut-off t"] == 0.5)].iloc[0]
t75 = T3a[(T3a["class"] == "tumor") & (T3a["cut-off t"] == 0.75)].iloc[0]
SC = pd.DataFrame([
    ("Gain", "Whole-volume NLL", f"{p[RAW]['nll']['value']:.5f} → {p[CAL]['nll']['value']:.5f}", "316, confirmed"),
    ("Gain", "Organ-region NLL", f"{p[RAW]['nll_fg']['value']:.3f} → {p[CAL]['nll_fg']['value']:.3f}", "316, confirmed"),
    ("Gain", "Organ-region top-label ECE", f"{p[RAW]['ece_top_fg']['value']:.3f} → {p[CAL]['ece_top_fg']['value']:.3f}", "316, confirmed"),
    ("Gain", "Organ-region tumor ECE", f"{p[RAW]['ece_tumor_fg']['value']:.3f} → {p[CAL]['ece_tumor_fg']['value']:.3f}", "316, confirmed"),
    ("Gain", "Honesty gap, reviewer region", f"{USE8['voxel'][RAW]['honesty_gap']:.4f} → {USE8['voxel'][CAL]['honesty_gap']:.4f}", "49, exploratory"),
    ("Gain", "Tumor Dice over-estimate (bias)", f"{USE['case'][RAW]['tumor']['bias']:+.3f} → {USE['case'][CAL]['tumor']['bias']:+.3f}", "49, exploratory"),
    ("No change", "Argmax Dice (kidney / tumor / cyst)", "identical in every patient", "316, confirmed"),
    ("No change", "Best achievable tumor Dice", f"{best[RAW]['tumor']['dice']:.3f} vs {best[CAL]['tumor']['dice']:.3f}", "316, descriptive"),
    ("No change", "Precision at matched tumor recall (0.3–0.9)", f"Δ {T3b[T3b['class'] == 'tumor']['Δ precision'].min():+.3f} to {T3b[T3b['class'] == 'tumor']['Δ precision'].max():+.3f}", "316, descriptive"),
    ("No change", "Ranking AURC, reviewer region", f"{USE8['voxel'][RAW]['aurc']:.4f} vs {USE8['voxel'][CAL]['aurc']:.4f}", "49, exploratory"),
    ("Cost", "Tumor recall at fixed cut-off 0.5", f"{t5t['recall orig']:.3f} → {t5t['recall cal']:.3f} (needs lower cut-off)", "316, descriptive"),
    ("Cost", "Tumor recall / Dice at fixed cut-off 0.75", f"recall {t75['recall orig']:.3f} → {t75['recall cal']:.3f}, Dice {t75['Dice orig']:.3f} → {t75['Dice cal']:.3f}", "316, descriptive"),
    ("Cost", "Whole-volume top-label / kidney ECE", f"{p[RAW]['ece_top']['value']:.5f} → {p[CAL]['ece_top']['value']:.5f}", "316, tiny"),
    ("Cost", "Kidney quality estimate MAE", f"{USE['case'][RAW]['kidney']['mae']:.3f} → {USE['case'][CAL]['kidney']['mae']:.3f} (pessimistic)", "49, exploratory"),
    ("Cost", "Organ-region AURC (uses labels)", f"{USE['voxel'][RAW]['aurc']:.3f} → {USE['voxel'][CAL]['aurc']:.3f} (confident misses)", "49, exploratory"),
    ("Not fixed", "Confident misses far from prediction", "outside the calibrated region by design", "49, exploratory"),
], columns=["", "benchmark", "original → calibrated", "data"])
SC.to_csv(OUT / "scorecard.csv", index=False)
(OUT / "scorecard.md").write_text(SC.to_markdown(index=False))
display(SC)
print("wrote:", *sorted(p.name for p in OUT.iterdir()), sep="\\n  ")""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "/Users/j0sep/precision_LocBAM/Src/Analyses/Calibration/calibrated_vs_raw.ipynb")
print("ok", len(C), "cells")
