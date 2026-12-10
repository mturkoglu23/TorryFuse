"""Grad-CAM of the two experts (HR, TLD) on the main input, for the paper figure.

Seed 1, fold 0 checkpoints (checkpoints/k5_cand_sq/hr_s1, checkpoints/k5_tld_sq/tld_s1). Per class one test image of
fold 0 that both experts classify correctly (the first such image in rel_path order, no hand picking). Target = the
logit of the true class (HR) or log P(true class) = log of the summed level probabilities of its band (TLD). Grad-CAM
on the last bottleneck block (layer4), upsampled bilinearly, overlaid on the network input.
Also reports the share of the CAM energy that falls on the foreground (non-white) pixels for all fold-0 test images.
Needs a CUDA GPU and the sq checkpoints of training/train_hr.py and train_tld.py (seed 1, fold 0).
Outputs: <WORK>/figures/fig_gradcam_<dataset>.png, results/paper/cam_foreground_share.csv
Usage: python analysis/gradcam_paper.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_common import WORK, dataset_dir  # noqa: E402

SETS = {"Whole fish": dataset_dir("tam_boy"), "Eye": dataset_dir("goz"), "Gill": dataset_dir("solungac_bg")}
SLUG = {"Whole fish": "whole", "Eye": "eye", "Gill": "gill"}
CLASSES = ["Very Fresh", "Fresh", "Near Spoiled", "Spoiled"]
LEVELS = np.arange(2, 16)
BAND = torch.tensor(np.where(LEVELS >= 12, 0, np.where(LEVELS >= 7, 1, np.where(LEVELS >= 4, 2, 3))))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DEV = "cuda"


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.f = timm.create_model("resnet50.tv_in1k", pretrained=False, num_classes=0, global_pool="")
        self.fc = nn.Linear(2048, n)

    def forward(self, x):
        self.fmap = self.f(x); self.fmap.retain_grad()
        return self.fc(self.fmap.float().mean((2, 3)))


def load(path, n):
    m = Net(n); m.load_state_dict(torch.load(path, map_location="cpu")["state_dict"]); return m.to(DEV).eval()


def cam(model, img, cls, tld):
    x = ((torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255 - MEAN) / STD).to(DEV).requires_grad_(True)
    lo = model(x)
    if tld:
        pb = torch.zeros(1, 4, device=DEV).index_add_(1, BAND.to(DEV), torch.softmax(lo, 1))
        score, pred = torch.log(pb[0, cls]), int(pb.argmax())
    else:
        score, pred = lo[0, cls], int(lo.argmax())
    model.zero_grad(); score.backward()
    A, G = model.fmap[0], model.fmap.grad[0]
    c = F.relu((G.mean((1, 2))[:, None, None] * A).sum(0))[None, None]
    c = F.interpolate(c, size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    c = (c / (c.max() + 1e-8)).detach().cpu().numpy()
    return c, pred


def main():
    shares = []
    for n, b in SETS.items():
        X448 = np.load(b / "cache/phase2/inputs_white448_sq.npz")["whole448w"]
        X224 = np.load(b / "cache/phase2/inputs_regions_white_sq.npz")["whole224w"]
        z = np.load(b / "results/k5_tld_sq/probs/tld_s1_fold0.npz"); te, y = z["te"], z["y"]
        hr = load(b / "checkpoints/k5_cand_sq/hr_s1/fold0_best.pt", 4)
        tl = load(b / "checkpoints/k5_tld_sq/tld_s1/fold0_best.pt", 14)
        pick, cams = {}, {}
        for i in te:
            ch, ph = cam(hr, X448[i], int(y[i]), False); ct, pt = cam(tl, X224[i], int(y[i]), True)
            fg448 = (X448[i] < 245).any(2); fg224 = (X224[i] < 245).any(2)
            shares.append({"dataset": n, "idx": int(i), "label": int(y[i]),
                           "hr_fg_share": float((ch * fg448).sum() / (ch.sum() + 1e-8)), "hr_fg_area": float(fg448.mean()),
                           "tld_fg_share": float((ct * fg224).sum() / (ct.sum() + 1e-8)), "tld_fg_area": float(fg224.mean())})
            if ph == y[i] and pt == y[i] and int(y[i]) not in pick:
                pick[int(y[i])] = int(i); cams[int(y[i])] = (ch, ct)
        fig, ax = plt.subplots(3, 4, figsize=(12, 9.6 if n != "Whole fish" else 9))
        for c in range(4):
            if c not in pick:
                for r in range(3):
                    ax[r, c].axis("off")
                continue
            i = pick[c]; ch, ct = cams[c]
            ax[0, c].imshow(X448[i]); ax[0, c].set_title(CLASSES[c], fontsize=12)
            ax[1, c].imshow(X448[i]); ax[1, c].imshow(ch, cmap="jet", alpha=0.45)
            ax[2, c].imshow(X224[i]); ax[2, c].imshow(ct, cmap="jet", alpha=0.45)
            for r in range(3):
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        for r, t in enumerate(["Input (cleaned)", "HR expert (448 px)", "TLD expert (224 px)"]):
            ax[r, 0].set_ylabel(t, fontsize=12)
        fig.tight_layout()
        out = WORK / "figures" / f"fig_gradcam_{SLUG[n]}.png"; out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300); plt.close(fig); print(n, "picked", pick, flush=True)
    s = pd.DataFrame(shares); (WORK / "results/paper").mkdir(parents=True, exist_ok=True)
    s.to_csv(WORK / "results/paper/cam_foreground_share.csv", index=False)
    print(s.groupby("dataset")[["hr_fg_share", "hr_fg_area", "tld_fg_share", "tld_fg_area"]].mean().round(3))


if __name__ == "__main__":
    main()
