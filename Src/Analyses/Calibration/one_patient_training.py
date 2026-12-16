"""Train LocBAM from scratch on ONE patient, twice, and track accuracy vs confidence on another patient.

Question: as the model gets more accurate during training, does it also get more overconfident
(the accuracy-overconfidence tradeoff, Guo et al. 2017)? And what do the two confidence fixes do?

Runs (same seed, same init, same patch stream; only the loss differs):
  original  Dice + cross-entropy, exactly as in locbam_repro/train.py (MONAI DiceCELoss settings)
  smooth    Dice + cross-entropy with label smoothing 0.1 (confidence-aware training)

At every checkpoint each run is evaluated on
  test   an unseen patient: accuracy (argmax Dice) and confidence quality (NLL, ECE, conf - acc)
  train  the training patient itself (to show memorisation)
and the post-hoc "T per predicted class" calibrator (T1 -> calib_pred8_predclass recipe: per predicted
class, fitted and applied within 8 voxels (6-connected dilation) of the predicted organ, T = 1 elsewhere)
is re-fitted on a third patient (calib) and applied to the test patient.

Preprocessing, model, optimiser, clipping and patch sampling come from locbam_repro unchanged
(64 patches of 32^3 per step from the one volume; the original run used 2 volumes x 64).

Outputs: <out>/<run>/step_XXXXX.pth, <out>/metrics.jsonl (one line per run x step), <out>/config.json

Usage (from the repo root, with the training env):
  ~/Desktop/proposal_idea/.venv/bin/python Src/Analyses/Calibration/one_patient_training.py --steps 1000 --eval-every 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPRO = Path.home() / "Desktop/proposal_idea"
sys.path.insert(0, str(REPRO))
from locbam_repro.data import get_train_transforms, get_val_transforms  # noqa: E402
from locbam_repro.models import build_model  # noqa: E402
from locbam_repro.utils import get_device, set_seed  # noqa: E402
from monai.data import CacheDataset, DataLoader, Dataset  # noqa: E402
from monai.inferers import sliding_window_inference  # noqa: E402
from monai.losses import DiceLoss  # noqa: E402
from scipy.ndimage import binary_dilation, generate_binary_structure  # noqa: E402

KITS = Path("Data/kits23/dataset")
CLASSES = {1: "kidney", 2: "tumor", 3: "cyst"}
ECE_BINS, DILATE = 15, 8
T_GRID = np.exp(np.linspace(np.log(0.25), np.log(20.0), 241))


def case(cid):
    return {"image": str(KITS / cid / "imaging.nii.gz"), "label": str(KITS / cid / "segmentation.nii.gz")}


class DiceCE(torch.nn.Module):
    """MONAI DiceCELoss(to_onehot_y, softmax, batch, include_background=False, squared_pred) with optional
    label smoothing on the CE term. With smoothing=0 it equals the original training loss."""

    def __init__(self, smoothing=0.0):
        super().__init__()
        self.dice = DiceLoss(to_onehot_y=True, softmax=True, batch=True, include_background=False, squared_pred=True)
        self.smoothing = smoothing

    def forward(self, logits, y):
        return self.dice(logits, y) + F.cross_entropy(logits, y[:, 0].long(), label_smoothing=self.smoothing)


# ---------------------------------------------------------------------------------------- evaluation
def infer(model, vol, patch, device):
    model.eval()
    with torch.no_grad():
        o = sliding_window_inference(vol["image"].unsqueeze(0).to(device), patch, 128, model, overlap=0.25)
    model.train()
    return o[0].float().cpu().numpy(), vol["label"][0].cpu().numpy().astype(np.int64)


def organ_region(logits):
    m = logits.argmax(0) != 0
    return binary_dilation(m, structure=generate_binary_structure(3, 1), iterations=DILATE)


def fit_T_per_class(logits, y, max_per_class=200_000, seed=0):
    """Per predicted class, the T minimising NLL inside the organ region (grid search; T = 1 if absent)."""
    rng = np.random.default_rng(seed)
    reg = organ_region(logits)
    L = logits[:, reg].T  # (n, 4)
    Y = y[reg]
    pred = L.argmax(1)
    Ts = []
    for c in range(L.shape[1]):
        idx = np.flatnonzero(pred == c)
        if len(idx) < 50:
            Ts.append(1.0); continue
        if len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        l, t = torch.from_numpy(L[idx]), torch.from_numpy(Y[idx])
        nll = [F.cross_entropy(l / T, t).item() for T in T_GRID]
        Ts.append(float(T_GRID[int(np.argmin(nll))]))
    return Ts


def apply_T(logits, Ts):
    reg = organ_region(logits)
    T = np.ones(logits.shape[1:], np.float32)
    pred = logits.argmax(0)
    for c, t in enumerate(Ts):
        T[reg & (pred == c)] = t
    return logits / T[None]


def metrics(logits, y):
    """Accuracy and confidence quality. Region metrics use the organ region of these logits."""
    lt = torch.from_numpy(logits).unsqueeze(0)
    logp = F.log_softmax(lt, 1)[0].numpy()
    p = np.exp(logp)
    pred = logits.argmax(0)
    out = {}
    for c, n in CLASSES.items():
        a, b = pred == c, y == c
        s = a.sum() + b.sum()
        out[f"dice_{n}"] = float(2 * (a & b).sum() / s) if s else None
    tum = y == 2
    for t in (0.1, 0.3, 0.5, 0.7, 0.9):
        out[f"tumor_recall@{t}"] = float((p[2][tum] >= t).mean()) if tum.any() else None
    out["tumor_recall_argmax"] = float((pred[tum] == 2).mean()) if tum.any() else None

    reg = organ_region(logits)
    conf = p.max(0)[reg]
    correct = (pred == y)[reg]
    nll_vox = -np.take_along_axis(logp, y[None], 0)[0]
    out["nll_region"] = float(nll_vox[reg].mean())
    out["nll_whole"] = float(nll_vox.mean())
    out["acc_region"] = float(correct.mean())
    out["conf_region"] = float(conf.mean())
    out["overconf_region"] = out["conf_region"] - out["acc_region"]
    edges = np.linspace(0, 1, ECE_BINS + 1)
    b = np.clip(np.digitize(conf, edges) - 1, 0, ECE_BINS - 1)
    ece, rel = 0.0, []
    for k in range(ECE_BINS):
        m = b == k
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
            rel.append([float(conf[m].mean()), float(correct[m].mean()), int(m.sum())])
    out["ece_region"] = float(ece)
    out["reliability"] = rel
    out["region_voxels"] = int(reg.sum())
    return out


# ---------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-case", default="case_00084")
    ap.add_argument("--test-case", default="case_00099")
    ap.add_argument("--calib-case", default="case_00143")
    ap.add_argument("--runs", default="original,smooth")
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--crops", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="Data/checkpoints/runs/one_patient")
    a = ap.parse_args()

    device = get_device("auto")
    patch, spacing = (32, 32, 32), (1.5, 1.5, 1.5)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "device": str(device), "patch": patch,
                                                 "spacing": spacing, "dilate": DILATE, "ece_bins": ECE_BINS}, indent=1))
    log = open(out / "metrics.jsonl", "a")

    val_tf = get_val_transforms("CoordConv", "cpu", spacing)
    evals = {k: Dataset([case(c)], val_tf)[0] for k, c in
             [("test", a.test_case), ("calib", a.calib_case), ("train", a.train_case)]}
    print({k: tuple(v["image"].shape) for k, v in evals.items()}, flush=True)

    for run in a.runs.split(","):
        smoothing = a.smoothing if run == "smooth" else 0.0
        set_seed(a.seed)
        train_ds = CacheDataset([case(a.train_case)],
                                get_train_transforms(patch, a.crops, "CoordConv", 4, device, spacing),
                                cache_rate=1.0, num_workers=1, copy_cache=False)
        loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
        set_seed(a.seed)
        model = build_model("locbam", 4, dropout=0.1).to(device)
        loss_fn = DiceCE(smoothing)
        opt = torch.optim.SGD(model.parameters(), lr=a.lr, weight_decay=3e-5, momentum=0.99, nesterov=True)
        sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=a.steps, power=0.9)
        rdir = out / run; rdir.mkdir(exist_ok=True)

        step, t0, losses = 0, time.perf_counter(), []
        model.train()
        while step < a.steps:
            for batch in loader:
                x, y = batch["image"].to(device), batch["label"].to(device)
                loss = loss_fn(model(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
                losses.append(loss.item()); step += 1
                if step % 25 == 0:
                    print(f"[{run}] step {step}/{a.steps} loss {np.mean(losses[-25:]):.4f} "
                          f"({(time.perf_counter() - t0) / step:.2f}s/step)", flush=True)
                if step % a.eval_every == 0 or step == a.steps:
                    torch.save(model.state_dict(), rdir / f"step_{step:05d}.pth")
                    te = time.perf_counter()
                    lg = {k: infer(model, v, patch, device) for k, v in evals.items()}
                    Ts = fit_T_per_class(*lg["calib"])
                    rec = {"run": run, "step": step, "train_loss": float(np.mean(losses[-a.eval_every:])),
                           "T_by_pred_class": Ts,
                           "test": metrics(*lg["test"]),
                           "test_Tclass": metrics(apply_T(lg["test"][0], Ts), lg["test"][1]),
                           "train": metrics(*lg["train"])}
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    s = rec["test"]
                    print(f"[{run}] eval step {step}: test dice k/t {s['dice_kidney']:.3f}/{s['dice_tumor'] or 0:.3f} "
                          f"conf-acc {s['overconf_region']:+.3f} ece {s['ece_region']:.3f} "
                          f"-> Tclass ece {rec['test_Tclass']['ece_region']:.3f}  T={[round(t, 2) for t in Ts]} "
                          f"({time.perf_counter() - te:.0f}s)", flush=True)
                if step >= a.steps:
                    break
    log.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
