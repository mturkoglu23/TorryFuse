"""Figures of the paper (main input, HR + TLD with vote fusion). 300 dpi PNG under <WORK>/figures.
(Fig. 2, the architecture, is drawn by analysis/fig_architecture.py.)

  fig_samples           one cleaned image per grade and image set (Fig. 1)
  fig_cleaning          original | BiRefNet_HR + SAM foreground mask | cleaned image, two examples per dataset
  fig_input_variants    old SAM input | aspect-preserving padded | cleaned square input, one image per dataset
  fig_torry             TLD Torrymeter estimate vs measured value (seed 1, all test folds) per dataset
  fig_main_results      macro-F1 (4- and 2-class) of R50, HR, TLD and the proposed system, 4 seeds, fold SD bars
  fig_ablation          component ablation (delta macro-F1 vs TorryFuse) per dataset
  fig_members           fusion-member ablation heat map
  fig_equal_cost        two-network controls (incl. two TLDs with the same vote) vs TorryFuse
  fig_folds             fold-wise paired macro-F1, R50 vs TorryFuse (4-seed mean per fold)
  fig_confusion         confusion matrices (pooled test predictions, 4 seeds; counts = totals over the 4 seeds), R50 vs TorryFuse
  fig_calibration       reliability diagrams, R50 vs TorryFuse
  fig_input_ablation    old vs padded vs cleaned square input (vote, HR, TLD)
  fig_layers            inner-CV (validation) vs test macro-F1 of every fusion layer
  fig_perclass          per-class F1, R50 vs TorryFuse
Inputs: results/paper/* of fusion/ablation_paper.py, results/paper/input_ablation.csv of analysis/input_ablation.py,
results/k5_struct_sq/* of fusion/fusion_struct.py, the cached network inputs (old, pad, sq), the cleaned images and masks.
Usage: python analysis/paper_figures.py [names ...]   (default: all)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_common import CLEAN_ROOT, WORK, dataset_dir, image_dir, load_config  # noqa: E402

FIG = WORK / "figures"; FIG.mkdir(parents=True, exist_ok=True)
SETS = {"Whole fish": dataset_dir("tam_boy"), "Eye": dataset_dir("goz"), "Gill": dataset_dir("solungac_bg")}
PDIR = {"Whole fish": "tam_boy", "Eye": "goz", "Gill": "solungac_bg"}
_CFG = load_config()
# image set -> (folder of the original images, folder name below CLEAN_ROOT)
SRC = {"Whole fish": (image_dir(_CFG, "tam_boy"), "tam_boy"), "Eye": (image_dir(_CFG, "goz"), "goz"),
       "Gill": (image_dir(_CFG, "solungac_bg"), "solungac")}
CLASSES = ["Very Fresh", "Fresh", "Near Spoiled", "Spoiled"]
CSH = ["VF", "F", "NS", "S"]
# validated categorical order (dataviz reference palette style): baseline grey, experts, proposed
COL = {"R50": "#8C8C8C", "HR": "#5B5FC7", "TLD": "#1D9E75", "HR+TLD vote": "#D85A30"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.6, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig); print("saved", name, flush=True)


def summary():
    return pd.read_csv(WORK / "results/paper/ablation_summary.csv")


def per_fold(n):
    return pd.read_csv(WORK / "results/paper" / PDIR[n] / "per_fold.csv")


def preds(n):
    return np.load(WORK / "results/paper" / PDIR[n] / "preds.npz")


# ---------------------------------------------------------------- images
def thumb(path, h=520):
    im = Image.open(path); im.draft("RGB", (im.size[0] // 8, im.size[1] // 8))
    im = ImageOps.exif_transpose(im).convert("RGB")
    return np.asarray(im.resize((int(im.size[0] * h / im.size[1]), h), Image.LANCZOS))


def fig_cleaning():
    O = CLEAN_ROOT
    ex = {}
    for n, (src, out) in SRC.items():
        z = np.load(SETS[n] / "cache/phase2/inputs.npz"); rel = [str(x) for x in z["rel_path"]]; rng = np.random.default_rng(42)
        for c in (0, 3):
            rp = rel[rng.choice(np.where(z["label"] == c)[0])]
            a = thumb(src / rp); b = thumb((O / out / rp).with_suffix(".jpg"))
            m = np.asarray(Image.open((O / "_masks" / out / rp).with_suffix(".png")).convert("L").resize(a.shape[1::-1], Image.NEAREST)) > 0
            ov = a.copy(); ov[~m] = (ov[~m] * 0.35 + np.array([216, 90, 48]) * 0.65).astype(np.uint8)
            ex[(n, c)] = (a, ov, b)
    fig = plt.figure(figsize=(13, 11.6))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.05, 1.05, 1.45, 1.45], hspace=0.12, wspace=0.04)
    titles = ["Original", "Background (orange)", "Cleaned"]
    for r, c in enumerate((0, 3)):            # whole fish: wide images, one example per row
        for j in range(3):
            ax = fig.add_subplot(gs[r, 2 * j:2 * j + 2]); ax.imshow(ex[("Whole fish", c)][j]); ax.axis("off")
            if r == 0:
                ax.set_title(titles[j], fontsize=11)
            if j == 0:
                ax.text(-0.02, 0.5, "Whole fish\n" + CLASSES[c], transform=ax.transAxes, ha="right", va="center", fontsize=10)
    for r, n in enumerate(("Eye", "Gill")):    # eye / gill: portrait images, both classes in one row
        for k, c in enumerate((0, 3)):
            for j in range(3):
                ax = fig.add_subplot(gs[2 + r, 3 * k + j]); ax.imshow(ex[(n, c)][j]); ax.axis("off")
                if r == 0:
                    ax.set_title(titles[j], fontsize=9.5)
                if j == 0 and k == 0:
                    ax.text(-0.04, 0.5, n, transform=ax.transAxes, ha="right", va="center", fontsize=10)
                if j == 1 and r == 1:
                    ax.text(0.5, -0.04, CLASSES[c], transform=ax.transAxes, ha="center", va="top", fontsize=10)
    save(fig, "fig_cleaning")


def fig_input_variants():
    fig, ax = plt.subplots(3, 3, figsize=(9.5, 9.5))
    for r, (n, b) in enumerate(SETS.items()):
        i = 3
        ims = [np.load(b / "cache/phase2/inputs_white448.npz")["whole448w"][i],
               np.load(b / "cache/phase2/inputs_white448_pad.npz")["whole448w"][i],
               np.load(b / "cache/phase2/inputs_white448_sq.npz")["whole448w"][i]]
        for j, im in enumerate(ims):
            ax[r, j].imshow(im); ax[r, j].set_xticks([]); ax[r, j].set_yticks([]); ax[r, j].grid(False)
        ax[r, 0].set_ylabel(n, fontsize=11)
    for j, t in enumerate(["(a) Earlier input: SAM only", "(b) Aspect-preserving padding", "(c) Main input: cleaned, full frame"]):
        ax[0, j].set_title(t, fontsize=10)
    fig.tight_layout(); save(fig, "fig_input_variants")


def fig_torry():
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    rows = []
    for k, (n, b) in enumerate(SETS.items()):
        t, e = [], []
        for f in range(5):
            z = np.load(b / f"results/k5_tld_sq/probs/tld_s1_fold{f}.npz"); te = z["te"]
            t.append(z["torry"][te]); e.append(z["torry_pred"][te])
        t, e = np.concatenate(t), np.concatenate(e)
        jit = np.random.default_rng(0).uniform(-0.25, 0.25, len(t))
        for lo, hi, c in ((11.5, 15.5, "#E1F5EE"), (6.5, 11.5, "#F4F4F4"), (3.5, 6.5, "#FBEDE7"), (1.5, 3.5, "#F7D4C6")):
            ax[k].axvspan(lo, hi, color=c, zorder=0, lw=0)
        ax[k].scatter(t + jit, e, s=10, alpha=0.55, color="#1D9E75", edgecolor="none")
        ax[k].plot([2, 15], [2, 15], color="#555555", lw=0.8, ls="--")
        mae = np.abs(t - e).mean(); r = np.corrcoef(t, e)[0, 1]
        rows.append({"dataset": n, "mae": mae, "pearson_r": r, "n": len(t)})
        ax[k].set_title(f"{n}   MAE {mae:.2f}, r = {r:.2f}", fontsize=10.5)
        ax[k].set_xlabel("Measured Torrymeter value"); ax[k].set_xlim(1.5, 15.5)
    ax[0].set_ylabel("TLD estimate E[t]")
    fig.tight_layout(); save(fig, "fig_torry")
    pd.DataFrame(rows).to_csv(WORK / "results/paper/torry_estimate.csv", index=False); print(pd.DataFrame(rows).round(3))


# ---------------------------------------------------------------- results
MAIN4 = ["R50", "HR", "TLD", "HR+TLD vote"]


def fig_main_results():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for k, (m, lab) in enumerate((("f1", "Macro-F1, 4 grades"), ("f1_2", "Macro-F1, 2 classes (marketable vs not)"))):
        for i, n in enumerate(SETS):
            d = per_fold(n); x = d[d.model.isin(MAIN4)].groupby(["model", "fold"])[m].mean().reset_index()
            for j, mod in enumerate(MAIN4):
                v = x[x.model == mod][m]; xx = i + (j - 1.5) * 0.2
                ax[k].bar(xx, v.mean(), 0.18, color=COL[mod], label=mod if i == 0 else None, edgecolor="white", lw=1)
                ax[k].errorbar(xx, v.mean(), v.std(ddof=1), color="#333333", capsize=2, lw=0.8)
                ax[k].text(xx, v.mean() + v.std(ddof=1) + 0.005, f"{v.mean():.3f}", ha="center", fontsize=7, rotation=90)
        ax[k].set_xticks(range(3)); ax[k].set_xticklabels(list(SETS)); ax[k].set_title(lab, fontsize=10.5)
        ax[k].set_ylim(0.5 if m == "f1" else 0.75, 0.83 if m == "f1" else 0.96)
    hs = [mp.Patch(color=COL[m]) for m in MAIN4]
    ax[0].legend(hs, ["ResNet-50 (224 px)", "HR expert (448 px)", "TLD expert (224 px)", "TorryFuse (HR + TLD, vote)"], ncol=2, fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout(); save(fig, "fig_main_results")


ABL = ["R50", "HR", "TLD", "R50+TLD vote", "HR+TLD mean", "HR+TLD vote, no Torry feature", "HR+TLD vote"]
ABL_LAB = {"R50": "ResNet-50, 224 px (baseline)", "HR": "HR expert only (448 px)", "TLD": "TLD expert only",
           "R50+TLD vote": "Without high resolution (R50+TLD vote)", "HR+TLD mean": "Without learned fusion (mean)",
           "HR+TLD vote, no Torry feature": "Without Torrymeter-estimate feature", "HR+TLD vote": "TorryFuse (HR + TLD, vote)"}


def fig_ablation():
    s = summary(); s = s[s.seeds == "4seeds"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for k, n in enumerate(SETS):
        t = s[s.dataset == n].set_index("model").loc[ABL]
        y = np.arange(len(ABL))[::-1]
        ax[k].barh(y, t.f1, color=["#8C8C8C", "#5B5FC7", "#1D9E75", "#B4B2A9", "#B4B2A9", "#B4B2A9", "#D85A30"], height=0.62)
        for yy, v, p in zip(y, t.f1, t.p_f1_prop):
            star = "" if np.isnan(p) else (" *" if p < 0.05 else "")
            ax[k].text(v + 0.003, yy, f"{v:.3f}{star}", va="center", fontsize=8)
        ax[k].set_xlim(0.55, 0.78); ax[k].set_title(n, fontsize=11); ax[k].set_xlabel("Macro-F1, 4 grades (4 seeds)")
        ax[k].axvline(t.loc["HR+TLD vote", "f1"], color="#D85A30", lw=0.7, ls="--")
    ax[0].set_yticks(np.arange(len(ABL))[::-1]); ax[0].set_yticklabels([ABL_LAB[a] for a in ABL])
    fig.tight_layout(); save(fig, "fig_ablation")


MEM = ["lda", "rf", "poe", "lda+rf", "lda+poe", "rf+poe", "HR+TLD vote"]


def fig_members():
    s = summary(); s = s[s.seeds == "4seeds"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for k, (m, lab) in enumerate((("f1", "Macro-F1, 4 grades"), ("f1_2", "Macro-F1, 2 classes"))):
        M = np.array([[s[(s.dataset == n) & (s.model == mm)][m].iloc[0] for mm in MEM] for n in SETS])
        im = ax[k].imshow(M, cmap="Oranges", aspect="auto", vmin=M.min() - 0.01, vmax=M.max() + 0.005)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax[k].text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                           weight="bold" if M[i, j] == M[i].max() else "normal")
        ax[k].set_xticks(range(len(MEM))); ax[k].set_xticklabels(["LDA", "RF", "PoE", "LDA+RF", "LDA+PoE", "RF+PoE", "Vote (all 3)"], rotation=30, ha="right")
        ax[k].set_yticks(range(3)); ax[k].set_yticklabels(list(SETS)); ax[k].set_title(lab, fontsize=10.5); ax[k].grid(False)
    fig.tight_layout(); save(fig, "fig_members")


EQ = ["R50x2 mean", "HRx2 mean", "TLDx2 mean", "HR+TLD mean", "R50x2 vote", "HRx2 vote", "TLDx2 vote", "HR+TLD vote"]


def fig_equal_cost():
    s = summary(); s = s[s.seeds == "4seeds"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    cols = ["#B4B2A9", "#9C9DE0", "#7CC9AE", "#F0A88C", "#6E6E6E", "#3F43A8", "#1D9E75", "#D85A30"]
    for k, (m, lab) in enumerate((("f1", "Macro-F1, 4 grades"), ("f1_2", "Macro-F1, 2 classes"))):
        for i, n in enumerate(SETS):
            for j, mod in enumerate(EQ):
                v = s[(s.dataset == n) & (s.model == mod)][m].iloc[0]; xx = i + (j - 3.5) * 0.105
                ax[k].bar(xx, v, 0.095, color=cols[j], label=mod if i == 0 else None, edgecolor="white")
                ax[k].text(xx, v + 0.003, f"{v:.3f}", ha="center", fontsize=5.8, rotation=90)
        ax[k].set_xticks(range(3)); ax[k].set_xticklabels(list(SETS)); ax[k].set_title(lab, fontsize=10.5)
        ax[k].set_ylim(0.55 if m == "f1" else 0.8, 0.8 if m == "f1" else 0.94)
    fig.legend([mp.Patch(color=c) for c in cols], ["2 × ResNet-50 (mean)", "2 × HR (mean)", "2 × TLD (mean)", "HR + TLD (mean)",
               "2 × ResNet-50 (vote)", "2 × HR (vote)", "2 × TLD (vote)", "TorryFuse (HR + TLD, vote)"], fontsize=8,
               frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout(); save(fig, "fig_equal_cost")


def fig_folds():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=False)
    for k, n in enumerate(SETS):
        d = per_fold(n); x = d.groupby(["model", "fold"]).f1.mean()
        a, b = x["R50"].values, x["HR+TLD vote"].values
        for f in range(5):
            ax[k].plot([0, 1], [a[f], b[f]], color="#999999", lw=0.8, marker="o", ms=4)
        ax[k].plot([0, 1], [a.mean(), b.mean()], color="#D85A30", lw=2.2, marker="o", ms=6)
        ax[k].set_xticks([0, 1]); ax[k].set_xticklabels(["ResNet-50", "TorryFuse"]); ax[k].set_xlim(-0.3, 1.3)
        ax[k].set_title(f"{n}: better in {(b > a).sum()}/5 folds", fontsize=10.5)
    ax[0].set_ylabel("Macro-F1, 4 grades (mean of 4 seeds)")
    fig.tight_layout(); save(fig, "fig_folds")


def fig_confusion():
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 8))
    for k, n in enumerate(SETS):
        z = preds(n); y = z["_y"]
        for r, key, lab in ((0, "R50", "ResNet-50"), (1, "HR_p_TLD_vote", "TorryFuse")):
            C = confusion_matrix(y, z[key].argmax(1), labels=[0, 1, 2, 3]); Cn = C / C.sum(1, keepdims=True)
            ax[r, k].imshow(Cn, cmap="Oranges" if r else "Greys", vmin=0, vmax=1)
            for i in range(4):
                for j in range(4):
                    ax[r, k].text(j, i, f"{Cn[i, j]:.2f}\n({C[i, j]})", ha="center", va="center", fontsize=8,
                                  color="white" if Cn[i, j] > 0.55 else "#222222")
            ax[r, k].set_xticks(range(4)); ax[r, k].set_xticklabels(CSH); ax[r, k].set_yticks(range(4)); ax[r, k].set_yticklabels(CSH)
            ax[r, k].set_title(f"{n} — {lab}", fontsize=10.5); ax[r, k].grid(False)
            ax[r, k].set_xlabel("Predicted"); ax[r, k].set_ylabel("True")
    fig.tight_layout(); save(fig, "fig_confusion")


def reliability(y, P, n=10):
    c = P.max(1); ok = P.argmax(1) == y; xs, ys, ns = [], [], []
    for lo in np.linspace(0, 1, n + 1)[:-1]:
        m = (c > lo) & (c <= lo + 1 / n)
        if m.sum() >= 5:
            xs.append(c[m].mean()); ys.append(ok[m].mean()); ns.append(m.sum())
    return np.array(xs), np.array(ys), np.array(ns)


def fig_calibration():
    s = summary(); s = s[s.seeds == "4seeds"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for k, n in enumerate(SETS):
        z = preds(n); y = z["_y"]
        for key, mod, lab in (("R50", "R50", "ResNet-50"), ("HR_p_TLD_vote", "HR+TLD vote", "TorryFuse")):
            xs, ys, ns = reliability(y, z[key])
            e = s[(s.dataset == n) & (s.model == mod)].ece.iloc[0]
            ax[k].plot(xs, ys, marker="o", ms=4, color=COL[mod], label=f"{lab} (ECE {e:.3f})")
        ax[k].plot([0, 1], [0, 1], color="#555555", ls="--", lw=0.8); ax[k].set_xlim(0.2, 1); ax[k].set_ylim(0, 1.02)
        ax[k].set_title(n, fontsize=11); ax[k].set_xlabel("Confidence"); ax[k].legend(fontsize=8, frameon=False, loc="upper left")
    ax[0].set_ylabel("Accuracy")
    fig.tight_layout(); save(fig, "fig_calibration")


def fig_input_ablation():
    t = pd.read_csv(WORK / "results/paper/input_ablation.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    cols = {"old": "#B4B2A9", "pad": "#F0C5B4", "sq": "#D85A30"}
    labs = {"old": "Earlier input (SAM only)", "pad": "Padded (aspect kept)", "sq": "Cleaned square (main)"}
    for k, n in enumerate(SETS):
        d = t[t.dataset == n]
        for j, mod in enumerate(["HR", "TLD", "HR+TLD vote"]):
            for i, v in enumerate(["old", "pad", "sq"]):
                val = d[(d.model == mod) & (d.input == v)].f1.iloc[0]; xx = j + (i - 1) * 0.26
                ax[k].bar(xx, val, 0.24, color=cols[v], label=labs[v] if j == 0 and k == 0 else None, edgecolor="white")
                ax[k].text(xx, val + 0.003, f"{val:.3f}", ha="center", fontsize=7, rotation=90)
        ax[k].set_xticks(range(3)); ax[k].set_xticklabels(["HR", "TLD", "HR+TLD vote"]); ax[k].set_title(n, fontsize=11)
        ax[k].set_ylim(0.55, 0.78)
    ax[0].set_ylabel("Macro-F1, 4 grades (4 seeds)"); ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); save(fig, "fig_input_ablation")


def fig_layers():
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for k, (n, b) in enumerate(SETS.items()):
        ic = pd.read_csv(b / "results/k5_struct_sq/inner_cv.csv"); ic = ic[ic.seed == 1].groupby("layer").inner_f1.mean()
        te = pd.read_csv(b / "results/k5_struct_sq/summary_4seeds.csv").set_index("layer").f1
        L = [l for l in ic.index if l in te.index and l != "ada"]
        ax[k].scatter(ic[L], te[L], s=22, color="#8C8C8C")
        for l in L:
            ax[k].annotate(l, (ic[l], te[l]), fontsize=7, xytext=(3, 2), textcoords="offset points",
                           color="#D85A30" if l == "vote" else "#444444", weight="bold" if l == "vote" else "normal")
        ax[k].scatter([ic["vote"]], [te["vote"]], s=60, color="#D85A30", zorder=3)
        ax[k].set_title(n, fontsize=11); ax[k].set_xlabel("Inner-CV macro-F1 on validation images (seed 1)")
    ax[0].set_ylabel("Test macro-F1 (4 seeds)")
    fig.tight_layout(); save(fig, "fig_layers")


def fig_perclass():
    s = summary(); s = s[s.seeds == "4seeds"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for k, n in enumerate(SETS):
        for j, mod in enumerate(["R50", "HR", "TLD", "HR+TLD vote"]):
            v = s[(s.dataset == n) & (s.model == mod)][[f"f1_c{c}" for c in range(4)]].values[0]
            ax[k].bar(np.arange(4) + (j - 1.5) * 0.2, v, 0.18, color=COL[mod], label=mod if k == 0 else None, edgecolor="white")
        ax[k].set_xticks(range(4)); ax[k].set_xticklabels(CLASSES, fontsize=8.5); ax[k].set_title(n, fontsize=11)
    ax[0].set_ylabel("Per-class F1 (4 seeds)")
    ax[0].legend(["ResNet-50", "HR expert", "TLD expert", "TorryFuse"], fontsize=8, frameon=False)
    fig.tight_layout(); save(fig, "fig_perclass")


def fig_samples():
    """One cleaned image per grade and image set (random, seed 7), with its Torrymeter reading."""
    O = CLEAN_ROOT
    fig = plt.figure(figsize=(13, 9.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.62, 1.2, 1.2], hspace=0.18, wspace=0.05)
    for r, (n, (src, out)) in enumerate(SRC.items()):
        z = np.load(SETS[n] / "cache/phase2/inputs.npz"); rel = [str(x) for x in z["rel_path"]]; rng = np.random.default_rng(7)
        for c in range(4):
            i = rng.choice(np.where(z["label"] == c)[0])
            ax = fig.add_subplot(gs[r, c]); ax.imshow(thumb((O / out / rel[i]).with_suffix(".jpg"), 420)); ax.axis("off")
            ax.text(0.5, -0.03, f"t = {int(z['torrymeter'][i])}", transform=ax.transAxes, ha="center", va="top", fontsize=9)
            if r == 0:
                ax.set_title(CLASSES[c], fontsize=11)
            if c == 0:
                ax.text(-0.04, 0.5, n, transform=ax.transAxes, ha="right", va="center", fontsize=11)
    save(fig, "fig_samples")


ALL = [k for k in list(globals()) if k.startswith("fig_")]

if __name__ == "__main__":
    for name in (sys.argv[1:] or ALL):
        globals()[name]()
