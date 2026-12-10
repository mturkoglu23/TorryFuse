"""Fig. 2 of the paper (print version): TorryFuse architecture with the real tensors and outputs of one test image.

Drawn at the final print size (double-column, 183 mm) so that every font is 5-7.5 pt in the journal.
Panels: (a) input, (b) the two ResNet-50 experts with feature maps to scale, (c) vote fusion, (d) output.
Example = test image 327 of the whole-fish set (fold 0, seed 1; Near Spoiled, Torrymeter t = 6), values from
results/paper/fig2_example.json (analysis/fig2_example.py: trained HR / TLD networks and the fitted vote members of
that fold). Uses the Arial font if installed (matplotlib falls back to its default font otherwise).
Output: <WORK>/figures/fig_architecture.png (600 dpi) and .pdf (vector)
Usage: python analysis/fig_architecture.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_common import CLEAN_ROOT, WORK  # noqa: E402

E = json.load(open(WORK / "results/paper/fig2_example.json"))
GCOL = ["#1B7F5B", "#8CCFB0", "#F2A47E", "#B83A1B"]          # VF, F, NS, S (fresh -> spoiled)
GL = ["VF", "F", "NS", "S"]
GN = ["Very Fresh", "Fresh", "Near Spoiled", "Spoiled"]
HR = ("#EEEEFB", "#5458C2", "#272A78")                       # fill, edge, text
TL = ("#E3F4EC", "#1E9970", "#0B4F3A")
FU = ("#FCF1EC", "#C9572E", "#6E2A12")
INK, MUTED, LINE = "#1F1F1F", "#5F5F5F", "#7A7A7A"
FW, FH = 7.2, 3.7                                             # inches (183 mm wide)
R = FW / FH
plt.rcParams.update({"font.family": "Arial", "font.size": 6.5, "axes.linewidth": 0.5, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})


def poly(ax, pts, c=LINE, lw=0.7, head=True):
    """Orthogonal connector through pts; arrow head on the last segment."""
    xs, ys = zip(*pts)
    if not head:
        ax.plot(xs, ys, color=c, lw=lw, solid_joinstyle="miter")
        return
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=c, lw=lw, solid_joinstyle="miter")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=lw, color=c, shrinkA=0, shrinkB=0))


def prism(ax, x, yc, w, h, fc, ec, d=0.006):
    y, dy = yc - h / 2, d * R
    ax.add_patch(mp.Polygon([(x, y + h), (x + d, y + h + dy), (x + w + d, y + h + dy), (x + w, y + h)], fc=ec, ec=ec, lw=0.4, alpha=0.28))
    ax.add_patch(mp.Polygon([(x + w, y), (x + w + d, y + dy), (x + w + d, y + h + dy), (x + w, y + h)], fc=ec, ec=ec, lw=0.4, alpha=0.5))
    ax.add_patch(mp.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.6))


def bars(fig, rect, vals, labels, title=None, ylim=1.12, fs=5.6, vfs=4.9, cols=None, hi=True):
    a = fig.add_axes(rect); n = len(vals); cols = cols or GCOL
    a.bar(range(n), vals, color=cols, width=0.7, lw=0)
    if hi:
        k = int(np.argmax(vals)); a.bar([k], [vals[k]], color="none", edgecolor=INK, lw=0.7, width=0.7)
    a.set_ylim(0, ylim); a.set_xlim(-0.6, n - 0.4); a.set_xticks(range(n)); a.set_xticklabels(labels, fontsize=fs)
    a.set_yticks([])
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.spines["bottom"].set_color(MUTED)
    a.tick_params(length=0, pad=1.5, colors=INK)
    if n == 4:
        for i, v in enumerate(vals):
            if v >= 0.02:
                a.text(i, v + 0.04 * ylim, f"{v:.2f}", ha="center", va="bottom", fontsize=vfs, color=INK)
    if title:
        a.set_title(title, fontsize=6.3, pad=2, color=INK)
    a.patch.set_alpha(0)
    return a


def thumb(fig, ax, x, yc, s, img, ec, label):
    h = s * R
    b = fig.add_axes([x, yc - h / 2, s, h]); b.imshow(img, interpolation="lanczos"); b.set_xticks([]); b.set_yticks([])
    for sp in b.spines.values():
        sp.set_color(ec); sp.set_linewidth(0.9)
    ax.text(x + s / 2, yc - h / 2 - 0.018, label, ha="center", va="top", fontsize=6.2, color=ec, weight="bold")


def main():
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    yT, yB = 0.675, 0.28                                         # centre lines of the HR and TLD rows

    for x, t in ((0.005, "(a) Input"), (0.135, "(b) Two ResNet-50 experts (ImageNet-1k initialised)"),
                 (0.647, "(c) Vote fusion"), (0.9, "(d) Output")):
        ax.text(x, 0.975, t, fontsize=7.5, weight="bold", color=INK, va="top")

    # (a) cleaned photograph
    clean = CLEAN_ROOT / "tam_boy"
    rel = str(np.load(WORK / "cache/phase2/inputs.npz")["rel_path"][E["idx"]])
    im = Image.open((clean / rel).with_suffix(".jpg")); W0, H0 = im.size; im.draft("RGB", (W0 // 8, H0 // 8))
    im = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    iw = 0.1; ih = iw * im.shape[0] / im.shape[1] * R; yi = 0.47
    a = fig.add_axes([0.008, yi - ih / 2, iw, ih]); a.imshow(im); a.axis("off")
    ax.text(0.058, yi + ih / 2 + 0.03, "Background-\ncleaned photograph", ha="center", va="bottom", fontsize=6.2,
            color=INK, linespacing=1.15)
    ax.text(0.058, yi - ih / 2 - 0.025, f"{W0} × {H0} px\nNear Spoiled, t = {int(E['t'])}", ha="center", va="top",
            fontsize=5.8, color=MUTED, linespacing=1.3)

    # (b) resized inputs
    X448 = np.load(WORK / "cache/phase2/inputs_white448_sq.npz")["whole448w"][E["idx"]]
    X224 = np.load(WORK / "cache/phase2/inputs_regions_white_sq.npz")["whole224w"][E["idx"]]
    s448, s224, xt = 0.056, 0.038, 0.137
    x224 = xt + (s448 - s224) / 2
    thumb(fig, ax, xt, yT, s448, X448, HR[1], "448 × 448")
    thumb(fig, ax, x224, yB, s224, X224, TL[1], "224 × 224")
    poly(ax, [(0.112, yi), (0.124, yi), (0.124, yT), (xt - 0.002, yT)])
    poly(ax, [(0.124, yi), (0.124, yB), (x224 - 0.002, yB)])

    stages = [("Stem", 64, 4), ("Stage 1", 256, 4), ("Stage 2", 512, 8), ("Stage 3", 1024, 16), ("Stage 4", 2048, 32)]
    slot = 0.035
    for yc, res, (fc, ec, tc), name, loss in (
            (yT, 448, HR, "HR expert (image)", "448 px input · cross-entropy on the four grades"),
            (yB, 224, TL, "TLD expert (measurement)", "224 px input · KL divergence to a Gaussian Torrymeter label (σ = 1) "
                                                      "+ cross-entropy on band sums")):
        ax.text(xt, yc + (0.225 if res == 448 else 0.205), name, fontsize=7, weight="bold", color=tc, va="bottom")
        ax.text(xt, yc + (0.19 if res == 448 else 0.17), loss, fontsize=5.9, color=tc, va="bottom")
        x0 = 0.207
        poly(ax, [((xt + s448) if res == 448 else (x224 + s224), yc), (x0 - 0.003, yc)])
        x = x0
        for k, (nm, ch, red) in enumerate(stages):
            sp = res // red; h = 0.03 + 0.15 * sp / 112; w = 0.0035 + 0.0027 * np.log2(ch / 32)
            prism(ax, x, yc, w, h, fc, ec)
            cx = x + w / 2 + 0.003
            ax.text(cx, yc - h / 2 - 0.014, f"{sp}×{sp}\n×{ch}", ha="center", va="top", fontsize=5, color=tc, linespacing=1.1)
            if res == 448:
                ax.text(cx, yc + h / 2 + 0.018, nm, ha="center", va="bottom", fontsize=5.2, color=MUTED)
            if k < 4:
                poly(ax, [(x + w + 0.008, yc), (x + slot - 0.003, yc)], lw=0.55)
            last_end = x + w + 0.008
            x += slot
        xg = x + 0.007                                           # global average pooling
        poly(ax, [(last_end, yc), (xg - 0.011, yc)], lw=0.55)
        ax.add_patch(mp.Ellipse((xg, yc), 0.02, 0.02 * R, fc=fc, ec=ec, lw=0.6))
        ax.text(xg, yc, "GAP", ha="center", va="center", fontsize=4.2, color=tc)
        ax.text(xg, yc - 0.026, "2048", ha="center", va="top", fontsize=5, color=tc)
        poly(ax, [(xg + 0.01, yc), (xg + 0.019, yc)], lw=0.55)
        ax.add_patch(mp.FancyBboxPatch((xg + 0.02, yc - 0.035), 0.026, 0.07, boxstyle="round,pad=0.002,rounding_size=0.006",
                                       fc=fc, ec=ec, lw=0.6))
        ax.text(xg + 0.033, yc, "FC\n" + ("4" if res == 448 else "14"), ha="center", va="center", fontsize=5.4, color=tc,
                linespacing=1.15)
        xfc = xg + 0.047

    # TLD output: 14-level distribution q(t) -> band sums and E[t]
    lev = np.array(E["lev"]); t = np.arange(2, 16)
    band = np.where(t >= 12, 0, np.where(t >= 7, 1, np.where(t >= 4, 2, 3)))
    xq, xo, wo = xfc + 0.012, 0.553, 0.072                        # xo: column of the four-grade expert outputs
    q = bars(fig, [xq, yB - 0.085, 0.09, 0.16], lev, [str(v) if v in (2, 4, 7, 12, 15) else "" for v in t],
             r"$q(t)$, levels 2–15", ylim=lev.max() * 1.15, cols=[GCOL[b] for b in band], hi=False)
    q.axvline(E["tp"] - 2, color=INK, lw=0.7, ls=(0, (3, 1.5)))
    q.axvline(E["t"] - 2, color=GCOL[3], lw=0.7, ls=(0, (1, 1.2)))
    q.text(6.3, lev.max() * 0.85, f"E[t] = {E['tp']:.1f}", fontsize=4.8, color=INK, va="center")
    q.text(6.3, lev.max() * 0.62, f"measured {int(E['t'])}", fontsize=4.8, color=GCOL[3], va="center")
    q.plot([5.2, 6.1], [lev.max() * 0.85] * 2, color=INK, lw=0.7, ls=(0, (3, 1.5)))
    q.plot([5.2, 6.1], [lev.max() * 0.62] * 2, color=GCOL[3], lw=0.7, ls=(0, (1, 1.2)))
    poly(ax, [(xfc + 0.002, yB), (xq - 0.004, yB)], lw=0.55)
    poly(ax, [(xq + 0.091, yB - 0.062), (xo - 0.004, yB - 0.062)], lw=0.55)
    ax.text((xq + 0.091 + xo) / 2, yB - 0.052, "Σ band", ha="center", fontsize=5, color=MUTED, va="bottom")
    bars(fig, [xo, yB - 0.07, wo, 0.15], E["tld"], GL, r"$p_{\mathrm{TLD}}$")

    # HR output: softmax over the four grades
    poly(ax, [(xfc + 0.002, yT), (xo - 0.004, yT)])
    ax.text((xfc + xo) / 2, yT + 0.012, "softmax", ha="center", va="bottom", fontsize=5.2, color=MUTED)
    bars(fig, [xo, yT - 0.07, wo, 0.15], E["hr"], GL, r"$p_{\mathrm{HR}}$")

    # (c) vote fusion
    bx0, bx1 = 0.645, 0.885
    ax.add_patch(mp.FancyBboxPatch((bx0, 0.085), bx1 - bx0, 0.83, boxstyle="round,pad=0.003,rounding_size=0.012",
                                   fc=FU[0], ec=FU[1], lw=0.7))
    ax.text((bx0 + bx1) / 2, 0.9, "No trainable network · all members fitted\non the validation images only",
            ha="center", va="top", fontsize=5.1, color=FU[2])
    labs = ["HR · VF", "HR · F", "HR · NS", "HR · S", "TLD · VF", "TLD · F", "TLD · NS", "TLD · S", "E[t]"]
    xf, wf, rh, ytop = 0.653, 0.072, 0.064, 0.795
    ax.text(xf + wf / 2, ytop + 0.01, "9 features\n(z-scored)", ha="center", va="bottom", fontsize=5.6, color=INK,
            weight="bold", linespacing=1.1)
    cm = plt.get_cmap("RdBu_r")
    for k, v in enumerate(E["x"]):
        yy = ytop - (k + 1) * rh
        ax.add_patch(mp.Rectangle((xf, yy), wf, rh, fc=cm(0.5 + np.clip(v, -3, 3) / 10), ec="white", lw=0.8))
        tcol = HR[2] if k < 4 else (TL[2] if k < 8 else INK)
        ax.text(xf + 0.004, yy + rh / 2, labs[k], ha="left", va="center", fontsize=5.1, color=tcol)
        ax.text(xf + wf - 0.004, yy + rh / 2, f"{v:+.1f}".replace("-", "−"), ha="right", va="center", fontsize=5.1,
                color=INK)
    yhr, ytl = ytop - 2 * rh, ytop - 6 * rh
    xbus_in = 0.634
    poly(ax, [(xo + wo + 0.002, yT), (xbus_in, yT), (xbus_in, yhr), (xf - 0.002, yhr)])
    poly(ax, [(xo + wo + 0.002, yB), (xbus_in, yB), (xbus_in, ytl), (xf - 0.002, ytl)])
    # members in parallel
    xm, wm, hm = 0.748, 0.098, 0.22
    ym = [0.635, 0.37, 0.105]
    xbus = 0.736
    ax.plot([xbus, xbus], [ym[2] + hm / 2, ym[0] + hm / 2], color=LINE, lw=0.7)
    ax.plot([xf + wf + 0.002, xbus], [ym[1] + hm / 2] * 2, color=LINE, lw=0.7)
    for y0, (key, nm, sub) in zip(ym, (("lda", "LDA", "linear discriminant"), ("rf", "Random forest", "500 trees"),
                                        ("poe", "PoE", "product of experts,\nTorrymeter space"))):
        poly(ax, [(xbus, y0 + hm / 2), (xm - 0.002, y0 + hm / 2)])
        ax.add_patch(mp.FancyBboxPatch((xm, y0), wm, hm, boxstyle="round,pad=0.002,rounding_size=0.006", fc="white",
                                       ec=FU[1], lw=0.6))
        ax.text(xm + wm / 2, y0 + hm - 0.01, nm, ha="center", va="top", fontsize=6, weight="bold", color=FU[2])
        ax.text(xm + wm / 2, y0 + hm - 0.042, sub, ha="center", va="top", fontsize=5, color=FU[2], linespacing=1.1)
        bars(fig, [xm + 0.008, y0 + 0.02, wm - 0.016, 0.095 if key != "poe" else 0.08], E[key], GL, fs=5, vfs=4.8,
             ylim=1.3, hi=False)
    xbo, xmean, ymean = 0.857, 0.871, ym[1] + hm / 2
    for y0 in ym:
        ax.plot([xm + wm + 0.002, xbo], [y0 + hm / 2] * 2, color=LINE, lw=0.7)
    ax.plot([xbo, xbo], [ym[2] + hm / 2, ym[0] + hm / 2], color=LINE, lw=0.7)
    ax.add_patch(mp.Ellipse((xmean, ymean), 0.024, 0.024 * R, fc="white", ec=FU[1], lw=0.7, zorder=3))
    ax.text(xmean, ymean, "mean", ha="center", va="center", fontsize=4.6, color=FU[2], zorder=4)
    ax.plot([xbo, xmean - 0.012], [ymean] * 2, color=LINE, lw=0.7)

    # (d) output
    v = E["vote"]; c = int(np.argmax(v))
    xd = 0.915
    poly(ax, [(xmean + 0.012, ymean), (xd - 0.004, ymean)])
    bars(fig, [xd, ymean - 0.075, 0.07, 0.17], v, GL, "TorryFuse")
    ax.text(0.95, 0.35, "4 grades", ha="center", va="top", fontsize=5.6, color=MUTED)
    ax.text(0.95, 0.32, f"{GN[c]}\np = {v[c]:.2f}", ha="center", va="top", fontsize=6.2, color=INK, weight="bold",
            linespacing=1.2)
    ax.text(0.95, 0.205, "2 classes", ha="center", va="top", fontsize=5.6, color=MUTED)
    ax.text(0.95, 0.175, f"P(NS)+P(S) = {v[2] + v[3]:.2f}\nnot marketable", ha="center", va="top", fontsize=5.6,
            color=INK, linespacing=1.25)

    # grade legend
    lx = 0.137
    for k, (rng, step) in enumerate(zip(["12–15", "7–11", "4–6", "2–3"], [0.16, 0.135, 0.17, 0.15])):
        ax.add_patch(mp.Rectangle((lx, 0.022), 0.011, 0.024, fc=GCOL[k], lw=0))
        ax.text(lx + 0.015, 0.034, f"{GL[k]}  {GN[k]} (t = {rng})", va="center", fontsize=5.8, color=INK)
        lx += step
    out = WORK / "figures/fig_architecture"; out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
