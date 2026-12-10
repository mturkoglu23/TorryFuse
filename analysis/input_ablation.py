"""Section 3.5 / Fig. 10: effect of the input preparation on HR, TLD and TorryFuse (four-seed means).

Inputs compared (same folds, seeds and protocol):
  old  earlier SAM-only input (preprocessing/prepare_view.py; training without FFR_INPUT)
  pad  cleaned image, aspect-preserving white padding (preprocessing/prepare_pad.py; FFR_INPUT=pad)
  sq   cleaned image resized to the square = main input (preprocessing/prepare_pad.py --sq; FFR_INPUT=sq)
HR and TLD: test-fold scores of results/k5_cand<input>/probs/hr and results/k5_tld<input>/probs/tld; TorryFuse: the
vote rows of results/k5_struct<input>/per_fold.csv (fusion/fusion_struct.py). Scores are averaged over the four seeds
per fold and then over the five folds.
(Added for the release: in the original project this table was assembled interactively; this script reproduces
results/paper/input_ablation.csv exactly from the saved outputs.)
Output: results/paper/input_ablation.csv (read by analysis/paper_figures.py fig_input_ablation)
Usage: python analysis/input_ablation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_common import WORK, dataset_dir  # noqa: E402
from ffr_stats import scores  # noqa: E402

SETS = {"Whole fish": dataset_dir("tam_boy"), "Eye": dataset_dir("goz"), "Gill": dataset_dir("solungac_bg")}
INPUTS = {"old": "", "pad": "_pad", "sq": "_sq"}
SEEDS, FOLDS = [0, 1, 2, 3], [0, 1, 2, 3, 4]
COLS = ["f1", "f1_2", "rec_spoiled"]


def main():
    rows = []
    for n, b in SETS.items():
        for inp, suf in INPUTS.items():
            for m, d in (("HR", f"k5_cand{suf}/probs/hr"), ("TLD", f"k5_tld{suf}/probs/tld")):
                r = []
                for s in SEEDS:
                    for f in FOLDS:
                        z = np.load(b / f"results/{d}_s{s}_fold{f}.npz"); te = z["te"]
                        r.append({"seed": s, "fold": f} | scores(z["y"][te], z["probs"][te]))
                x = pd.DataFrame(r).groupby("fold")[COLS].mean().mean()
                rows.append({"dataset": n, "input": inp, "model": m} | x.to_dict())
            pf = pd.read_csv(b / f"results/k5_struct{suf}/per_fold.csv"); pf = pf[pf.layer == "vote"]
            x = pf.groupby("fold")[COLS].mean().mean()
            rows.append({"dataset": n, "input": inp, "model": "HR+TLD vote"} | x.to_dict())
    t = pd.DataFrame(rows)
    o = WORK / "results/paper"; o.mkdir(parents=True, exist_ok=True); t.to_csv(o / "input_ablation.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
