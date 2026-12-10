"""Values of the worked example in Fig. 2 (architecture figure): expert outputs, fusion features and member outputs of
one whole-fish test image of fold 0, seed 1, written to results/paper/fig2_example.json for analysis/fig_architecture.py.

Everything is taken from the saved outputs of the trained networks (sq input) and from the vote members fitted on the
validation images of that fold with the functions of fusion/ablation_paper.py; no network is run.
The paper uses image index 327 of the whole-fish set (Near Spoiled, Torrymeter t = 6); the index refers to the image
order of cache/phase2/inputs.npz and must be a test image of fold 0.
(Added for the release: in the original project this file was written interactively; this script reproduces it from the
saved outputs.)
Usage: python analysis/fig2_example.py [--idx 327]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion")); sys.path.insert(0, str(ROOT / "common"))
import ablation_paper as A  # noqa: E402
from ffr_common import WORK  # noqa: E402

SEED, FOLD = 1, 0


def main():
    ap = argparse.ArgumentParser(description=" ".join(__doc__.split(chr(10) * 2)[0].split()))
    ap.add_argument("--idx", type=int, default=327, help="image index (order of cache/phase2/inputs.npz), fold-0 test image")
    a = ap.parse_args()
    D = A.load(A.SETS["Whole fish"], SEED, FOLD)
    te = list(D["te"]); assert a.idx in te, f"image {a.idx} is not a test image of fold {FOLD}"
    j = te.index(a.idx)
    M = {k: A.member(k, D, SEED) for k in ("lda", "rf", "poe")}
    vote = (M["lda"] + M["rf"] + M["poe"]) / 3
    X = A.feats(D, "HR")
    out = {"idx": a.idx, "hr": D["HR"][a.idx].tolist(), "tld": D["TLD"][a.idx].tolist(), "lev": D["lev"][a.idx].tolist(),
           "tp": float(D["tp"][a.idx]), "t": float(D["torry"][a.idx]),
           "lda": M["lda"][j].tolist(), "rf": M["rf"][j].tolist(), "poe": M["poe"][j].tolist(), "vote": vote[j].tolist(),
           "x": X[a.idx].tolist()}
    o = WORK / "results/paper"; o.mkdir(parents=True, exist_ok=True)
    (o / "fig2_example.json").write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
