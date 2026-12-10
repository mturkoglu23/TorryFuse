"""Table 10: backbone screening on the whole-fish set (training/train_backbones.py, earlier SAM-only input, shared
augmentation), seed 0 (results/predictions/k5_whole_white_aug) and seed 1 (k5_whole_white_aug_s1).

Per backbone, seed and fold the test predictions are scored (four-class macro-F1, QWK, macro AUC, Spoiled recall;
two-class macro-F1 of marketable {VF, F} vs unmarketable {NS, S} with P(NS) + P(S) >= 0.5), then averaged over folds.
(Extracted from part B of the original project script phase2/seed1_tables.py; part A, which tabulated abandoned
candidates, is not included.)
Output: results/k5_seed1/backbones.csv
Usage: python analysis/backbone_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_common import load_config, p  # noqa: E402

FOLDS = [0, 1, 2, 3, 4]


def m4(y, P):
    yp = P.argmax(1)
    return {"f1": f1_score(y, yp, average="macro"), "acc": accuracy_score(y, yp), "bacc": balanced_accuracy_score(y, yp),
            "qwk": cohen_kappa_score(y, yp, weights="quadratic"), "mcc": matthews_corrcoef(y, yp),
            "auc": roc_auc_score(y, P, multi_class="ovr", average="macro"),
            "rec_spoiled": recall_score(y, yp, labels=[3], average="macro", zero_division=0)}


def m2(yb, pu):
    yp = (pu >= 0.5).astype(int)
    return {"f1_2": f1_score(yb, yp, average="macro"), "acc_2": accuracy_score(yb, yp), "sens_2": recall_score(yb, yp, pos_label=1),
            "spec_2": recall_score(yb, yp, pos_label=0), "mcc_2": matthews_corrcoef(yb, yp), "auc_2": roc_auc_score(yb, pu)}


def per_fold(y, P):
    yb = (y >= 2).astype(int)
    return m4(y, P) | m2(yb, P[:, 2:].sum(1))


def main():
    out = p("results/k5_seed1"); out.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 250)
    classes = load_config()["data"]["classes"]; pc = [f"prob_{c}" for c in classes]
    rows = []
    for split, seed in (("k5_whole_white_aug", 0), ("k5_whole_white_aug_s1", 1)):
        d = p(f"results/predictions/{split}")
        for key in sorted({f.name.rsplit("_fold", 1)[0] for f in d.glob("*_fold*.csv")}) if d.exists() else []:
            fs = [d / f"{key}_fold{f}.csv" for f in FOLDS]
            if key.startswith("p2_") or not all(f.exists() for f in fs):
                continue
            for f, fn in zip(FOLDS, fs):
                x = pd.read_csv(fn); rows.append({"model": key, "seed": seed, "fold": f} | per_fold(x.true_label.values, x[pc].values))
    if rows:
        b = pd.DataFrame(rows)
        t = b.groupby(["model", "seed"])[["f1", "f1_2", "rec_spoiled", "qwk", "auc"]].mean().unstack("seed")
        t.columns = [f"{m}_s{s}" for m, s in t.columns]; t = t.sort_values("f1_s1" if "f1_s1" in t else "f1_s0", ascending=False)
        t.to_csv(out / "backbones.csv"); print(t.round(3).to_string())
    else:
        print("no backbone predictions found under", p("results/predictions"))


if __name__ == "__main__":
    main()
