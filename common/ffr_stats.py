"""Statistics and summary scores shared by the fusion and analysis scripts.

corrected_t  Nadeau & Bengio (2003) corrected resampled t-test for K-fold CV differences (unchanged from the original
             evaluation/statistical_analysis.py of the project)
holm         Holm step-down adjustment
scores       four-class macro-F1, QWK, Spoiled recall and two-class macro-F1 (marketable {VF, F} vs unmarketable
             {NS, S}, P(NS) + P(S) >= 0.5) of a probability matrix (unchanged from the original phase2/fusion2.py)
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score


def corrected_t(d, n_test, n_train):
    """Nadeau & Bengio (2003) corrected resampled t-test for K-fold CV differences."""
    d = np.asarray(d, float); k = len(d)
    var = d.var(ddof=1)
    se = np.sqrt((1 / k + n_test / n_train) * var)
    if se == 0:
        return np.nan, np.nan, (d.mean(), d.mean())
    t = d.mean() / se
    pv = 2 * stats.t.sf(abs(t), k - 1)
    h = stats.t.ppf(0.975, k - 1) * se
    return t, pv, (d.mean() - h, d.mean() + h)


def holm(pvals):
    pvals = np.asarray(pvals, float)
    order = np.argsort(pvals); m = len(pvals)
    adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pvals[i]); adj[i] = min(1.0, run)
    return adj


def scores(y, P):
    yp = P.argmax(1); yb = (y >= 2).astype(int); ypb = (P[:, 2:].sum(1) >= 0.5).astype(int)
    return {"f1": f1_score(y, yp, average="macro"), "qwk": cohen_kappa_score(y, yp, weights="quadratic"),
            "rec_spoiled": recall_score(y, yp, labels=[3], average="macro", zero_division=0),
            "f1_2": f1_score(yb, ypb, average="macro")}
