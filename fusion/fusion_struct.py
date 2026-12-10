"""The 16 fusion layers of Section 2.6 / 3.6 (Table 7) for HR + TLD, incl. the selected vote (LDA + RF + PoE).
Image expert = plain 448-px ResNet-50 (results/k5_cand<input>/probs/hr), measurement expert = TLD
(results/k5_tld<input>/probs/tld). No network is trained.

Nine features per image (standardised with the mean / SD of the fold's validation images): 4 HR grade probabilities,
4 TLD band probabilities and the TLD Torrymeter estimate E[t].
  lda      LDA, scikit-learn defaults                         rf       random forest, 500 trees, min. leaf 2
  mean     unweighted mean of the two experts' grade probabilities

Layers (all settings fixed before the run):
  poe      product of experts in Torrymeter space: the image expert's 4 band probabilities are spread over the 14
           levels with the training split's level frequencies inside each band, P_img(l) = P_img(band(l)) *
           P_train(l | band(l)); combined with the TLD level distribution as a weighted geometric mean
           log q(l) = a * log P_img(l) + (1 - a) * log P_tld(l) (+ const), normalised; 4-class = band sums.
           One parameter a in {0, 0.05, ..., 1}, chosen by the lowest 4-class log-loss on the validation images.
  ent      confidence weighting, nothing fitted: w_k = 1 - H(P_k) / log 4 for the two experts' 4-class
           probabilities (H = entropy), P = (w_1 P_img + w_2 P_tld) / (w_1 + w_2).
  ord      ordinal (proportional-odds, cumulative logit) regression on the 9 standardised features:
           P(y <= k) = sigmoid(theta_k - w.x), k = 0..2, L2 penalty 0.5 ||w||^2 (as C 1), fitted on the validation
           images (scipy L-BFGS).
Further generic classifiers on the same 9 features (second round, settings fixed before the run):
  slda     LDA with Ledoit-Wolf shrinkage (solver lsqr)        qda      QDA, reg_param 0.5
  lr_bal   logistic regression C 1, class_weight balanced      lr_l1    L1 logistic regression C 0.5 (saga)
  lsvm     linear SVM C 0.1, Platt probabilities               gpc      Gaussian process classifier (RBF)
  ada      AdaBoost 200 stumps, lr 0.5                         rf_bal   RF as rf, class_weight balanced_subsample
  lpool    linear pool a * P_img + (1 - a) * P_tld, a on the grid of poe, lowest validation log-loss
  vote     soft vote = mean of the lda, rf and poe probabilities
Fitting, inner CV (stratified 5-fold on the validation images, for a test-free choice), statistics (Nadeau-Bengio
corrected t vs ResNet50 of the same seed and fold) as in the original phase2/fusion2.py of the project.
The ResNet-50 reference row (and the fold index arrays) are read from results/k5_m5/probs/r50 = the baseline trained on
the EARLIER SAM-only input (training/train_r50.py without FFR_INPUT), for every input variant, exactly as in the
original script; the paper uses only the f1 / f1_2 columns and the inner-CV scores of this script.
Layer choice rule (fixed in advance): highest inner-CV macro-F1 on the validation images of seed 1, averaged over the
three image sets (analysis/final_tables.py, select_layer).
Outputs: results/k5_struct<input>/{per_fold.csv, inner_cv.csv, summary_4seeds.csv}
Usage: FFR_DATASET=<tam_boy|goz|solungac_bg> FFR_INPUT=sq python fusion/fusion_struct.py
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_common import p  # noqa: E402
from ffr_stats import corrected_t, scores  # noqa: E402

warnings.filterwarnings("ignore")
# FFR_INPUT=sq: cleaned square input (main), pad: padded input, unset: earlier SAM-only input (as in the training scripts)
PAD = {"pad": "_pad", "sq": "_sq"}.get(os.environ.get("FFR_INPUT", ""), "")
SEEDS, FOLDS = [0, 1, 2, 3], [0, 1, 2, 3, 4]
LAYERS = ["poe", "ent", "ord", "lda", "rf", "mean",
          "slda", "qda", "lr_bal", "lr_l1", "lsvm", "gpc", "ada", "rf_bal", "lpool", "vote"]
SK = {"lda": lambda s: LinearDiscriminantAnalysis(),
      "rf": lambda s: RandomForestClassifier(500, min_samples_leaf=2, random_state=s, n_jobs=-1),
      "slda": lambda s: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
      "qda": lambda s: QuadraticDiscriminantAnalysis(reg_param=0.5),
      "lr_bal": lambda s: LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000),
      "lr_l1": lambda s: LogisticRegression(C=0.5, penalty="l1", solver="saga", max_iter=20000),
      "lsvm": lambda s: SVC(kernel="linear", C=0.1, probability=True, random_state=s),
      "gpc": lambda s: GaussianProcessClassifier(random_state=s),
      "ada": lambda s: AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=s),
      "rf_bal": lambda s: RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced_subsample",
                                                 random_state=s, n_jobs=-1)}
LEVELS = np.arange(2, 16)
BAND = np.where(LEVELS >= 12, 0, np.where(LEVELS >= 7, 1, np.where(LEVELS >= 4, 2, 3)))  # level -> class
ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)


def load(s, f):
    H = np.load(p(f"results/k5_cand{PAD}/probs/hr_s{s}_fold{f}.npz"))
    T = np.load(p(f"results/k5_tld{PAD}/probs/tld_s{s}_fold{f}.npz"))
    r = np.load(p(f"results/k5_m5/probs/r50_s{s}_fold{f}.npz"))
    for z in (H, T):
        assert (z["te"] == r["te"]).all() and (z["va"] == r["va"]).all() and (z["y"] == r["y"]).all()
    D = dict(img=H["probs"], tld=T["probs"], lev=T["level_probs"], torry=T["torry"], y=r["y"], tr=r["tr"],
             va=r["va"], te=r["te"], r50=r["probs"])
    X = np.concatenate([D["img"], D["tld"], T["torry_pred"][:, None]], 1)
    D["X"] = (X - X[D["va"]].mean(0)) / (X[D["va"]].std(0) + 1e-6)
    # level frequencies inside each band, training split only (+1 smoothing)
    cnt = np.array([(D["torry"][D["tr"]] == lv).sum() + 1.0 for lv in LEVELS])
    D["within"] = cnt / np.array([cnt[BAND == BAND[i]].sum() for i in range(len(LEVELS))])
    return D


def poe_probs(D, idx, a):
    pi = np.clip(D["img"][idx][:, BAND] * D["within"][None], 1e-6, 1)
    lq = a * np.log(pi) + (1 - a) * np.log(np.clip(D["lev"][idx], 1e-6, 1))
    q = np.exp(lq - lq.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    return np.stack([q[:, BAND == c].sum(1) for c in range(4)], 1)


class Ordinal:
    """Proportional-odds model: P(y <= k) = sigmoid(theta_k - w.x); theta increasing via cumulative exp."""

    def fit(self, X, y):
        d = X.shape[1]

        def unpack(v):
            return v[:d], np.cumsum(np.concatenate([v[d:d + 1], np.exp(v[d + 1:])]))

        def nll(v):
            w, th = unpack(v); P = self._probs(X, w, th)
            return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).sum() + 0.5 * w @ w

        v0 = np.concatenate([np.zeros(d), [-1.0, 0.0, 0.0]])
        self.w, self.th = unpack(minimize(nll, v0, method="L-BFGS-B").x)
        return self

    @staticmethod
    def _probs(X, w, th):
        c = expit(th[None] - (X @ w)[:, None])  # P(y <= k), k = 0..2
        c = np.concatenate([np.zeros((len(X), 1)), c, np.ones((len(X), 1))], 1)
        return np.clip(np.diff(c, axis=1), 1e-12, 1)

    def predict_proba(self, X):
        return self._probs(X, self.w, self.th)


def fit_pred(L, s, D, tr_idx, te_idx):
    """4-class probabilities on te_idx of layer L fitted on tr_idx (validation images or an inner split)."""
    y = D["y"]
    if L == "mean":
        return (D["img"][te_idx] + D["tld"][te_idx]) / 2
    if L == "ent":
        P1, P2 = D["img"][te_idx], D["tld"][te_idx]
        w = [1 - (-(P * np.log(np.clip(P, 1e-12, 1))).sum(1)) / np.log(4) for P in (P1, P2)]
        return (w[0][:, None] * P1 + w[1][:, None] * P2) / (w[0] + w[1] + 1e-12)[:, None]
    if L == "poe":
        ll = [log_loss(y[tr_idx], poe_probs(D, tr_idx, a), labels=[0, 1, 2, 3]) for a in ALPHAS]
        return poe_probs(D, te_idx, ALPHAS[int(np.argmin(ll))])
    if L == "lpool":
        def pool(idx, a):
            return a * D["img"][idx] + (1 - a) * D["tld"][idx]
        ll = [log_loss(y[tr_idx], pool(tr_idx, a), labels=[0, 1, 2, 3]) for a in ALPHAS]
        return pool(te_idx, ALPHAS[int(np.argmin(ll))])
    if L == "vote":
        return np.mean([fit_pred(k, s, D, tr_idx, te_idx) for k in ("lda", "rf", "poe")], 0)
    X = D["X"]
    if L == "ord":
        return Ordinal().fit(X[tr_idx], y[tr_idx]).predict_proba(X[te_idx])
    m = SK[L](s).fit(X[tr_idx], y[tr_idx]); P = np.zeros((len(te_idx), 4)); P[:, m.classes_] = m.predict_proba(X[te_idx])
    return P


def main():
    out = p(f"results/k5_struct{PAD}"); out.mkdir(parents=True, exist_ok=True); rows, inner, alphas = [], [], []
    for s in SEEDS:
        for f in FOLDS:
            D = load(s, f); y, va, te = D["y"], D["va"], D["te"]
            rows.append({"seed": s, "fold": f, "layer": "r50"} | scores(y[te], D["r50"][te]))
            ll = [log_loss(y[va], poe_probs(D, va, a), labels=[0, 1, 2, 3]) for a in ALPHAS]
            alphas.append(ALPHAS[int(np.argmin(ll))])
            skf = StratifiedKFold(5, shuffle=True, random_state=s)
            for L in LAYERS:
                rows.append({"seed": s, "fold": f, "layer": L} | scores(y[te], fit_pred(L, s, D, va, te)))
                pin = np.zeros((len(va), 4))
                for a, b in skf.split(va, y[va]):
                    pin[b] = fit_pred(L, s, D, va[a], va[b])
                inner.append({"seed": s, "fold": f, "layer": L, "inner_f1": f1_score(y[va], pin.argmax(1), average="macro")})
    n_te, n_tr = len(te), len(y) - len(te)
    d = pd.DataFrame(rows); d.to_csv(out / "per_fold.csv", index=False)
    ic = pd.DataFrame(inner); ic.to_csv(out / "inner_cv.csv", index=False)
    cols = ["f1", "qwk", "rec_spoiled", "f1_2"]
    x = d.groupby(["layer", "fold"])[cols].mean().reset_index(); base = x[x.layer == "r50"].set_index("fold")
    sd = d.groupby(["layer", "seed"])[["f1", "f1_2"]].mean().groupby("layer").std()
    res = []
    for L, g in x.groupby("layer"):
        g = g.set_index("fold"); r = {"layer": L} | g[cols].mean().to_dict() | {"sd_f1": sd.loc[L, "f1"], "sd_f1_2": sd.loc[L, "f1_2"]}
        if L != "r50":
            for m in ("f1", "f1_2"):
                dd = (g[m] - base[m]).values; _, pv, _ = corrected_t(dd, n_te, n_tr)
                r |= {f"d_{m}": dd.mean(), f"p_{m}": pv, f"better_{m}": int((dd > 0).sum())}
            r["inner_f1"] = ic[ic.layer == L].inner_f1.mean()
        res.append(r)
    t = pd.DataFrame(res).sort_values("f1", ascending=False); t.to_csv(out / "summary_4seeds.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("poe alpha (image weight) chosen per seed/fold: mean", round(float(np.mean(alphas)), 2), "range",
          min(alphas), "-", max(alphas))


if __name__ == "__main__":
    main()
