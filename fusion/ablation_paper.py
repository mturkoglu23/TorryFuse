"""Ablation and control experiments for the paper (main input FFR_INPUT=sq, three datasets). No network is trained:
every row re-uses the saved test/validation probabilities of the trained networks of the same seed and fold.

Networks (results/<TAG>/probs/<key>_s<seed>_fold<f>.npz, all on the cleaned square input):
  R50  plain ResNet-50, 224 px, cross-entropy (k5_m5_sq/r50)         = baseline
  HR   plain ResNet-50, 448 px, cross-entropy (k5_cand_sq/hr)        = image expert
  TLD  ResNet-50, 224 px, Torrymeter label distribution (k5_tld_sq/tld) = measurement expert
Rows
  A  component ablation   R50 | HR (+ resolution) | TLD (+ Torrymeter supervision) | R50+TLD vote (no resolution)
                          | HR+TLD mean (no learned fusion) | HR+TLD vote without the Torrymeter-estimate feature
                          | HR+TLD vote (proposed)
  B  fusion members       lda | rf | poe | lda+rf | lda+poe | rf+poe | vote (= lda+rf+poe)
  C  equal-cost controls  two networks of the SAME kind, seeds s and (s+1) mod 4, same fold, probability mean:
                          R50x2 | HRx2 | TLDx2, against HR+TLD mean (same rule) and HR+TLD vote
                          TLDx2 vote: the same vote with the TLD of seed (s+1) mod 4 in place of HR (all nine
                          features and the product of experts) = homogeneous pair with the proposed fusion
  C2 cross-entropy controls (separate the vote from the Torrymeter supervision)
                          R50x2 vote / HRx2 vote: the same vote (LDA + RF + PoE) on two cross-entropy networks of the
                          same kind (seeds s and (s+1) mod 4); features = 4 + 4 grade probabilities (no E[t]); in the
                          PoE the second network's grade probabilities are spread over the 14 levels with the
                          training-split within-band level frequencies (the rule used for HR in the proposed system)
                          R50 stacked / TLD stacked: LDA + RF fitted on the validation outputs (4 grade probabilities)
                          of a single network, mean of the two
  D  four-network controls the four seeds of the same fold, probability mean: R50x4 | TLDx4 | HRx4 (one realisation
                          per fold, repeated under every seed so that the seed mean equals it; the seed1 rows of
                          these three models are therefore also the four-seed ensemble)
Statistics: Nadeau-Bengio corrected t over the 5 folds (seed-averaged per fold for 4seeds), vs R50 and vs the proposed
system. Pooled test predictions (seed 1 and all seeds) are saved for confusion matrices and calibration.
Outputs: results/paper/<dataset>/{per_fold.csv, preds.npz}, results/paper/ablation_summary.csv
Requires the sq runs of training/train_r50.py, train_hr.py and train_tld.py (4 seeds x 5 folds, 3 image sets).
Usage: python fusion/ablation_paper.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, log_loss, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_common import WORK, dataset_dir  # noqa: E402
from ffr_stats import corrected_t  # noqa: E402

warnings.filterwarnings("ignore")
SETS = {"Whole fish": dataset_dir("tam_boy"), "Eye": dataset_dir("goz"), "Gill": dataset_dir("solungac_bg")}
SEEDS, FOLDS, MAIN = [0, 1, 2, 3], [0, 1, 2, 3, 4], 1
LEVELS = np.arange(2, 16)
BAND = np.where(LEVELS >= 12, 0, np.where(LEVELS >= 7, 1, np.where(LEVELS >= 4, 2, 3)))
ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)
SRC = {"R50": "k5_m5_sq/probs/r50", "HR": "k5_cand_sq/probs/hr", "TLD": "k5_tld_sq/probs/tld"}
PROPOSED = "HR+TLD vote"


def ece(y, P, n=10):
    c = P.max(1); ok = P.argmax(1) == y; e = 0.0
    for lo in np.linspace(0, 1, n + 1)[:-1]:
        m = (c > lo) & (c <= lo + 1 / n)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - c[m].mean())
    return e


def scores(y, P):
    yp = P.argmax(1); yb = (y >= 2).astype(int); ypb = (P[:, 2:].sum(1) >= 0.5).astype(int)
    pc = f1_score(y, yp, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {"f1": f1_score(y, yp, average="macro"), "acc": accuracy_score(y, yp), "bacc": balanced_accuracy_score(y, yp),
            "qwk": cohen_kappa_score(y, yp, weights="quadratic"),
            "rec_spoiled": recall_score(y, yp, labels=[3], average="macro", zero_division=0),
            "f1_2": f1_score(yb, ypb, average="macro"), "acc_2": accuracy_score(yb, ypb),
            "ece": ece(y, P), "nll": log_loss(y, np.clip(P, 1e-7, 1), labels=[0, 1, 2, 3])} | \
        {f"f1_c{k}": v for k, v in enumerate(pc)}


def load(b, s, f):
    Z = {k: np.load(b / f"results/{v}_s{s}_fold{f}.npz") for k, v in SRC.items()}
    for z in Z.values():
        assert (z["te"] == Z["R50"]["te"]).all() and (z["va"] == Z["R50"]["va"]).all()
    T = Z["TLD"]
    cnt = np.array([(T["torry"][T["tr"]] == lv).sum() + 1.0 for lv in LEVELS])
    within = cnt / np.array([cnt[BAND == BAND[i]].sum() for i in range(len(LEVELS))])
    return {k: z["probs"] for k, z in Z.items()} | dict(lev=T["level_probs"], tp=T["torry_pred"], torry=T["torry"],
                                                       y=T["y"], va=T["va"], te=T["te"], within=within)


def feats(D, img, torry=True):
    X = np.concatenate([D[img], D["TLD"]] + ([D["tp"][:, None]] if torry else []), 1)
    return (X - X[D["va"]].mean(0)) / (X[D["va"]].std(0) + 1e-6)


def poe(D, img, idx, a):
    pi = np.clip(D[img][idx][:, BAND] * D["within"][None], 1e-6, 1)
    lq = a * np.log(pi) + (1 - a) * np.log(np.clip(D["lev"][idx], 1e-6, 1))
    q = np.exp(lq - lq.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    return np.stack([q[:, BAND == c].sum(1) for c in range(4)], 1)


def member(name, D, s, img="HR", torry=True):
    """Test probabilities of one fusion member fitted on the validation images."""
    y, va, te = D["y"], D["va"], D["te"]
    if name == "poe":
        ll = [log_loss(y[va], poe(D, img, va, a), labels=[0, 1, 2, 3]) for a in ALPHAS]
        return poe(D, img, te, ALPHAS[int(np.argmin(ll))])
    X = feats(D, img, torry)
    m = (LinearDiscriminantAnalysis() if name == "lda" else
         RandomForestClassifier(500, min_samples_leaf=2, random_state=s, n_jobs=-1)).fit(X[va], y[va])
    P = np.zeros((len(te), 4)); P[:, m.classes_] = m.predict_proba(X[te])
    return P


def spread(P, within):
    """Cross-entropy grade probabilities -> 14-level distribution (within-band training frequencies)."""
    q = P[:, BAND] * within[None]; return q / q.sum(1, keepdims=True)


def member_pair(name, D, s, A, B, levB):
    """Fusion member for a pair of networks without E[t]: features A(4) + B(4); PoE combines A (spread over the levels)
    with the level distribution levB of the second network. Same LDA / RF / PoE settings as member()."""
    y, va, te = D["y"], D["va"], D["te"]
    if name == "poe":
        def pp(idx, a):
            pi = np.clip(A[idx][:, BAND] * D["within"][None], 1e-6, 1)
            lq = a * np.log(pi) + (1 - a) * np.log(np.clip(levB[idx], 1e-6, 1))
            q = np.exp(lq - lq.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
            return np.stack([q[:, BAND == c].sum(1) for c in range(4)], 1)
        ll = [log_loss(y[va], pp(va, a), labels=[0, 1, 2, 3]) for a in ALPHAS]
        return pp(te, ALPHAS[int(np.argmin(ll))])
    X = np.concatenate([A, B], 1); X = (X - X[va].mean(0)) / (X[va].std(0) + 1e-6)
    m = (LinearDiscriminantAnalysis() if name == "lda" else
         RandomForestClassifier(500, min_samples_leaf=2, random_state=s, n_jobs=-1)).fit(X[va], y[va])
    P = np.zeros((len(te), 4)); P[:, m.classes_] = m.predict_proba(X[te])
    return P


def stacked(D, s, A):
    """LDA + RF fitted on the validation outputs of one network (its 4 grade probabilities), mean of the two."""
    y, va, te = D["y"], D["va"], D["te"]
    X = (A - A[va].mean(0)) / (A[va].std(0) + 1e-6); ps = []
    for m in (LinearDiscriminantAnalysis(), RandomForestClassifier(500, min_samples_leaf=2, random_state=s, n_jobs=-1)):
        m.fit(X[va], y[va]); P = np.zeros((len(te), 4)); P[:, m.classes_] = m.predict_proba(X[te]); ps.append(P)
    return np.mean(ps, 0)


def rows_for(b):
    out, preds = [], {}
    E4 = {}                                    # four-network controls: mean of the four seeds, per fold
    for f in FOLDS:
        Ds = [load(b, s, f) for s in SEEDS]
        E4[f] = {f"{k}x4 mean": np.mean([D[k][D["te"]] for D in Ds], 0) for k in ("R50", "TLD", "HR")}
    for s in SEEDS:
        for f in FOLDS:
            D = load(b, s, f); D2 = load(b, (s + 1) % 4, f); y, te = D["y"], D["te"]
            D["TLD2"] = D2["TLD"]                  # second TLD in the HR slot (TLDx2 vote)
            M = {k: member(k, D, s) for k in ("lda", "rf", "poe")}
            P = {"R50": D["R50"][te], "HR": D["HR"][te], "TLD": D["TLD"][te],
                 "R50+TLD vote": np.mean([member(k, D, s, img="R50") for k in ("lda", "rf", "poe")], 0),
                 "HR+TLD mean": (D["HR"][te] + D["TLD"][te]) / 2,
                 "HR+TLD vote, no Torry feature": np.mean([member("lda", D, s, torry=False),
                                                           member("rf", D, s, torry=False), M["poe"]], 0),
                 "lda": M["lda"], "rf": M["rf"], "poe": M["poe"],
                 "lda+rf": (M["lda"] + M["rf"]) / 2, "lda+poe": (M["lda"] + M["poe"]) / 2,
                 "rf+poe": (M["rf"] + M["poe"]) / 2, PROPOSED: (M["lda"] + M["rf"] + M["poe"]) / 3,
                 "R50x2 mean": (D["R50"][te] + D2["R50"][te]) / 2, "HRx2 mean": (D["HR"][te] + D2["HR"][te]) / 2,
                 "TLDx2 mean": (D["TLD"][te] + D2["TLD"][te]) / 2,
                 "TLDx2 vote": np.mean([member(k, D, s, img="TLD2") for k in ("lda", "rf", "poe")], 0),
                 "R50x2 vote": np.mean([member_pair(k, D, s, D["R50"], D2["R50"], spread(D2["R50"], D["within"]))
                                        for k in ("lda", "rf", "poe")], 0),
                 "HRx2 vote": np.mean([member_pair(k, D, s, D["HR"], D2["HR"], spread(D2["HR"], D["within"]))
                                       for k in ("lda", "rf", "poe")], 0),
                 "R50 stacked": stacked(D, s, D["R50"]), "TLD stacked": stacked(D, s, D["TLD"])} | E4[f]
            for k, v in P.items():
                out.append({"seed": s, "fold": f, "model": k} | scores(y[te], v))
                preds.setdefault(k, []).append(v)
            preds.setdefault("_y", []).append(y[te]); preds.setdefault("_seed", []).append(np.full(len(te), s))
            preds.setdefault("_torry", []).append(D["torry"][te]); preds.setdefault("_tp", []).append(D["tp"][te])
    n_te, n_tr = len(te), len(y) - len(te)
    return pd.DataFrame(out), {k: np.concatenate(v) for k, v in preds.items()}, n_te, n_tr


def summarise(d, n_te, n_tr):
    cols = [c for c in d.columns if c not in ("seed", "fold", "model")]
    x = d.groupby(["model", "fold"])[cols].mean().reset_index()
    ref = {r: x[x.model == r].set_index("fold") for r in ("R50", PROPOSED)}
    res = []
    for m in d.model.unique():
        g = x[x.model == m].set_index("fold"); r = {"model": m} | g[cols].mean().to_dict()
        for rn, rv in ref.items():
            if m == rn:
                continue
            tag = "r50" if rn == "R50" else "prop"
            for k in ("f1", "f1_2"):
                dd = (g[k] - rv[k]).values; _, pv, _ = corrected_t(dd, n_te, n_tr)
                r |= {f"d_{k}_{tag}": dd.mean(), f"p_{k}_{tag}": pv, f"better_{k}_{tag}": int((dd > 0).sum())}
        res.append(r)
    return pd.DataFrame(res)


def main():
    allres = []
    for n, b in SETS.items():
        d, preds, n_te, n_tr = rows_for(b)
        o = WORK / "results/paper" / b.name if b != WORK else WORK / "results/paper/tam_boy"
        o.mkdir(parents=True, exist_ok=True); d.to_csv(o / "per_fold.csv", index=False)
        np.savez_compressed(o / "preds.npz", **{k.replace(" ", "_").replace(",", "").replace("+", "_p_"): v for k, v in preds.items()})
        for tag, sel in (("seed1", d.seed == MAIN), ("4seeds", d.seed.notna())):
            allres.append(summarise(d[sel], n_te, n_tr).assign(dataset=n, seeds=tag))
        print(n, "done", flush=True)
    t = pd.concat(allres); t.to_csv(WORK / "results/paper/ablation_summary.csv", index=False)
    show = ["dataset", "seeds", "model", "f1", "f1_2", "qwk", "rec_spoiled", "ece", "d_f1_r50", "p_f1_r50", "d_f1_prop", "p_f1_prop"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(t[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
