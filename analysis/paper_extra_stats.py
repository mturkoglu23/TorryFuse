"""Extra statistics of the paper (two-class results, paired CIs with Holm adjustment, ensemble controls, Torrymeter
estimate, error counts, Table S1, Table S2 temperature scaling, seed sensitivity, geometry probe, expert agreement).
No network is trained: everything is computed from the saved
test predictions of fusion/ablation_paper.py (results/paper/<set>/{per_fold.csv, preds.npz}) and, for the earlier-input
ordinal table, from the saved fold outputs results/k5_m5/probs/r50 and results/k5_tld/probs/{tld, tld_ord, reg}.

Outputs (results/paper/extra/):
  two_class.csv        marketable (VF, F) vs unmarketable (NS, S), pooled test predictions of four seeds: accuracy,
                       sensitivity (= unmarketable detected), specificity, missed unmarketable per seed (NS, S),
                       false alarms per seed, ROC-AUC of p_NS + p_S (mean over seeds), sens/spec at thresholds 0.3, 0.4
  paired_ci.csv        fold-wise paired differences (four-seed mean per fold): mean, 95 % CI and p of the Nadeau-Bengio
                       corrected t (t distribution, 4 df), folds better; Holm-adjusted p over the three primary tests
                       (TorryFuse vs ResNet-50, four-class macro-F1, one per image set)
  controls.csv         ensemble controls vs TorryFuse: macro-F1 (4, 2 classes), ECE per set, mean of sets, GMACs
  torry_within.csv     Torrymeter estimate E[t] over four seeds: MAE, Pearson r, true-band and predicted-band midpoint
                       baselines, within-grade Pearson r per grade and pooled (grade-centred)
  error_counts.csv     grade-skipping errors: Spoiled -> Fresh per seed, Very Fresh -> NS / S over four seeds
  earlier_input_ordinal.csv  Table S1: R50 vs TLD vs 13-threshold ordinal head vs MSE regression of t, earlier
                       SAM-only input, whole fish, four seeds
Further outputs (no network trained; saved softmax outputs, masks and image metadata only):
  calibration_ts.csv   Table S2: ECE / NLL / Brier with and without temperature scaling (one T per network, seed and
                       fold, fitted on the validation images by minimising the NLL; for TLD on the 14-level
                       distribution before the band sums). Softmax(log p / T) = softmax(z / T), so scaling the saved
                       probabilities is exact although logits were not saved. Mean over 4 seeds x 5 folds.
  seed_sensitivity.csv gains over ResNet-50 with all seeds (0-3) and without the screening seed (1-3)
  geometry_by_grade.csv, geometry_probe.csv  image size / aspect ratio / mask geometry per grade (Kruskal-Wallis) and
                       a random forest trained on these geometry features only (same folds)
  expert_agreement.csv share of test images on which two networks predict different grades (HR vs TLD, and two
                       networks of the same kind, seeds s and s+1 mod 4), and P(TLD right | HR wrong)
  paired_ci.csv        additionally holds p_meanfold: the same test with n_test = mean fold size
Usage: python analysis/paper_extra_stats.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, log_loss
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion")); sys.path.insert(0, str(ROOT / "common"))
import ablation_paper as A  # noqa: E402
from ffr_common import WORK  # noqa: E402
from ffr_stats import corrected_t  # noqa: E402

RP = WORK / "results/paper"; OUT = RP / "extra"
PDIR = {"Whole fish": "tam_boy", "Eye": "goz", "Gill": "solungac_bg"}
PROP = "HR+TLD vote"
TWO = ["R50", "HR", "TLD", PROP]
CTRL = {"R50x2 mean": 8.2, "HRx2 mean": 32.8, "TLDx2 mean": 8.2, "HR+TLD mean": 20.4, "TLDx2 vote": 8.2,
        "R50x4 mean": 16.4, "TLDx4 mean": 16.4, "HRx4 mean": 65.6, PROP: 20.4,       # GMACs per image (Table 11)
        "R50x2 vote": 8.2, "HRx2 vote": 32.8, "R50 stacked": 4.1, "TLD stacked": 4.1}  # cross-entropy controls
MID = np.array([13.5, 9.0, 5.0, 2.5])                                                  # band midpoints VF, F, NS, S
key = lambda m: m.replace(" ", "_").replace(",", "").replace("+", "_p_")               # preds.npz key (ablation_paper)


def sizes(n):
    """n_test, n_train as in ablation_paper (last fold; training + validation images)."""
    D = A.load(A.SETS[n], 0, A.FOLDS[-1]); return len(D["te"]), len(D["y"]) - len(D["te"])


def two_class(n, z):
    y, s = z["_y"], z["_seed"]; yb = (y >= 2).astype(int); rows = []
    for m in TWO:
        pu = z[key(m)][:, 2:].sum(1)
        def ss(th):
            pb = (pu >= th).astype(int); return (pb[yb == 1] == 1).mean(), (pb[yb == 0] == 0).mean(), pb
        se, sp, pb = ss(0.5); miss = (yb == 1) & (pb == 0); fa = (yb == 0) & (pb == 1)
        se3, sp3, _ = ss(0.3); se4, sp4, _ = ss(0.4)
        rows.append({"dataset": n, "model": m, "acc_2": (pb == yb).mean(), "sens": se, "spec": sp,
                     "unmarketable_per_seed": (yb == 1).sum() / 4, "missed_per_seed": miss.sum() / 4,
                     "missed_NS_per_seed": (miss & (y == 2)).sum() / 4, "missed_S_per_seed": (miss & (y == 3)).sum() / 4,
                     "false_alarm_per_seed": fa.sum() / 4,
                     "auc": np.mean([roc_auc_score(yb[s == k], pu[s == k]) for k in range(4)]),
                     "sens_t0.3": se3, "spec_t0.3": sp3, "sens_t0.4": se4, "spec_t0.4": sp4})
    return rows


def paired(n, x, nte, ntr):
    pairs = [(PROP, "R50", k) for k in ("f1", "f1_2", "acc_2")] + [(PROP, m, "f1") for m in CTRL if m != PROP] + \
            [("HR", "R50", "f1"), ("TLD", "R50", "f1"), ("TLDx2 vote", "R50", "f1")] + \
            [("R50x2 vote", "R50", "f1"), ("HRx2 vote", "R50", "f1"), ("R50 stacked", "R50", "f1"),
             ("TLD stacked", "R50", "f1"), ("TLDx2 vote", "R50x2 vote", "f1"), ("TLDx2 vote", "HRx2 vote", "f1")]
    ntot = nte + ntr; nmean = ntot / len(A.FOLDS)                                    # mean fold size
    rows = []
    for a, b, k in pairs:
        dd = (x.loc[a][k] - x.loc[b][k]).values; _, pv, ci = corrected_t(dd, nte, ntr)
        _, pm, _ = corrected_t(dd, nmean, ntot - nmean)
        rows.append({"dataset": n, "a": a, "b": b, "metric": k, "d": dd.mean(), "ci_lo": ci[0], "ci_hi": ci[1], "p": pv,
                     "better": int((dd > 0).sum()), "n_test": nte, "n_train": ntr, "p_meanfold": pm})
    return rows


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def torry(n, z):
    y, s, t, tp = z["_y"], z["_seed"], z["_torry"], z["_tp"]
    r = {"dataset": n, "mae": np.mean([np.abs(tp[s == k] - t[s == k]).mean() for k in range(4)]),
         "r": np.mean([stats.pearsonr(tp[s == k], t[s == k])[0] for k in range(4)]),
         "mae_true_mid": np.abs(MID[y] - t).mean(), "mae_pred_mid_torryfuse": np.abs(MID[z[key(PROP)].argmax(1)] - t).mean()}
    for c, cn in enumerate(("VF", "F", "NS", "S")):
        sel = y == c; r[f"r_within_{cn}"] = np.mean([stats.pearsonr(tp[sel & (s == k)], t[sel & (s == k)])[0] for k in range(4)])
    gc = lambda v: v - np.array([v[y == c].mean() for c in range(4)])[y]
    r["r_within_pooled"] = stats.pearsonr(gc(tp), gc(t))[0]
    return r


def errors(n, z):
    y, s, rows = z["_y"], z["_seed"], []
    for m in ("R50", PROP):
        yp = z[key(m)].argmax(1); C = confusion_matrix(y, yp, labels=[0, 1, 2, 3])
        sf = [int(((y == 3) & (yp == 1) & (s == k)).sum()) for k in range(4)]
        rows.append({"dataset": n, "model": m, "S_to_F_per_seed": " ".join(map(str, sf)), "S_to_F_max_per_seed": max(sf),
                     "VF_to_NS_total": int(C[0, 2]), "VF_to_S_total": int(C[0, 3]),
                     "S_to_marketable_per_seed": ((y == 3) & (z[key(m)][:, 2:].sum(1) < 0.5)).sum() / 4})
    return rows


def earlier_input():
    src = {"R50": "k5_m5/probs/r50", "TLD": "k5_tld/probs/tld", "TLD-Ord (13 thresholds)": "k5_tld/probs/tld_ord",
           "Regression (MSE on t)": "k5_tld/probs/reg"}
    rows = []
    for s in A.SEEDS:
        for f in A.FOLDS:
            for k, v in src.items():
                z = np.load(WORK / f"results/{v}_s{s}_fold{f}.npz"); te = z["te"]
                r = {"seed": s, "fold": f, "model": k} | A.scores(z["y"][te], z["probs"][te])
                if "torry_pred" in z.files:
                    r |= {"mae": np.abs(z["torry_pred"][te] - z["torry"][te]).mean(),
                          "r": np.corrcoef(z["torry_pred"][te], z["torry"][te])[0, 1]}
                rows.append(r); nte, ntr = len(te), len(z["y"]) - len(te)
    x = pd.DataFrame(rows).groupby(["model", "fold"]).mean(numeric_only=True); res = []
    for k in src:
        g = x.loc[k]; r = {"model": k} | g[["f1", "f1_2", "qwk", "rec_spoiled", "ece", "nll"]].mean().to_dict()
        r |= {c: g[c].mean() if c in g else np.nan for c in ("mae", "r")}
        if k != "R50":
            dd = (g.f1 - x.loc["R50"].f1).values; _, pv, _ = corrected_t(dd, nte, ntr)
            r |= {"d_f1_r50": dd.mean(), "p_f1_r50": pv, "better_f1_r50": int((dd > 0).sum())}
        res.append(r)
    return pd.DataFrame(res)


def _sm(L, T):
    z = L / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def _band(q):
    return np.stack([q[:, A.BAND == c].sum(1) for c in range(4)], 1)


def temp_scale(Pva, yva, Pte, level=False):
    """Temperature scaling from saved probabilities (log p = z - const). level=True: TLD 14-level distribution,
    the band sums are scored. Returns scaled test grade probabilities and T."""
    L, Lt = np.log(np.clip(Pva, 1e-12, 1)), np.log(np.clip(Pte, 1e-12, 1))
    f = (lambda L, T: _band(_sm(L, T))) if level else _sm
    T = minimize_scalar(lambda T: log_loss(yva, f(L, T), labels=[0, 1, 2, 3]), bounds=(0.05, 20), method="bounded").x
    return f(Lt, T), T


def brier(y, P):
    return np.mean(((P - np.eye(4)[y]) ** 2).sum(1))


def calibration_ts():
    rows = []
    for n, b in A.SETS.items():
        z = np.load(RP / PDIR[n] / "preds.npz"); off = 0
        for s in A.SEEDS:
            for f in A.FOLDS:
                D = A.load(b, s, f); D2 = A.load(b, (s + 1) % 4, f); y, va, te = D["y"], D["va"], D["te"]; yt = y[te]
                seg = slice(off, off + len(te)); off += len(te)
                assert (z["_y"][seg] == yt).all() and (z["_seed"][seg] == s).all()
                P, T = {}, {}
                for k in ("R50", "HR", "TLD"):
                    P[k] = D[k][te]
                P["R50 + TS"], T["R50 + TS"] = temp_scale(D["R50"][va], y[va], D["R50"][te])
                P["HR + TS"], T["HR + TS"] = temp_scale(D["HR"][va], y[va], D["HR"][te])
                P["TLD + TS"], T["TLD + TS"] = temp_scale(D["lev"][va], y[va], D["lev"][te], level=True)
                m2 = (D["R50"] + D2["R50"]) / 2
                P["R50x2 mean"] = m2[te]
                P["R50x2 mean + TS"], T["R50x2 mean + TS"] = temp_scale(m2[va], y[va], m2[te])
                P[PROP] = z[key(PROP)][seg]
                for k, v in P.items():
                    rows.append({"dataset": n, "seed": s, "fold": f, "model": k, "T": T.get(k, np.nan),
                                 "f1": f1_score(yt, v.argmax(1), average="macro"),
                                 "f1_2": f1_score(yt >= 2, v[:, 2:].sum(1) >= 0.5, average="macro"),
                                 "ece": A.ece(yt, v), "nll": log_loss(yt, np.clip(v, 1e-7, 1), labels=[0, 1, 2, 3]),
                                 "brier": brier(yt, v)})
    d = pd.DataFrame(rows)
    g = d.groupby(["dataset", "model"], sort=False)
    return g[["f1", "f1_2", "ece", "nll", "brier"]].mean().join(g["T"].median().rename("T_median")).reset_index()


def seed_sensitivity():
    rows = []
    for n, tag in PDIR.items():
        d = pd.read_csv(RP / tag / "per_fold.csv"); nte, ntr = sizes(n)
        for lab, sel in (("0-3", d.seed >= 0), ("1-3", d.seed >= 1)):
            x = d[sel].groupby(["model", "fold"])[["f1", "f1_2"]].mean()
            for m in ("HR", "TLD", PROP, "TLDx2 vote", "R50x2 vote"):
                for k in ("f1", "f1_2"):
                    dd = (x.loc[m][k] - x.loc["R50"][k]).values; _, pv, _ = corrected_t(dd, nte, ntr)
                    rows.append({"dataset": n, "seeds": lab, "model": m, "metric": k, "value": x.loc[m][k].mean(),
                                 "r50": x.loc["R50"][k].mean(), "d": dd.mean(), "p": pv, "better": int((dd > 0).sum())})
    return pd.DataFrame(rows)


def geometry_probe():
    """Image size, aspect ratio and geometry of the cleaned-image foreground (non-white pixels, min channel < 250, in
    the 224-px square input) per grade, and a random forest trained on these features only (same five folds)."""
    from scipy.stats import kruskal
    byg, probe = [], []
    for n, b in A.SETS.items():
        rel = np.load(b / "cache/phase2/inputs.npz")["rel_path"].tolist()
        inv = pd.read_csv(b / "dataset_analysis/image_inventory.csv").set_index("rel_path").loc[rel]
        z0 = np.load(b / "results/k5_tld_sq/probs/tld_s0_fold0.npz"); y = z0["y"]
        assert (inv.label.values == y).all()
        W = np.load(b / "cache/phase2/inputs_regions_white_sq.npz")["whole224w"]
        fg = ~(W.min(3) >= 250)
        def ext(a):
            i = np.where(a)[0]; return (i[0], i[-1]) if len(i) else (0, 0)
        bb = np.array([ext(r) + ext(c) for r, c in zip(fg.any(2), fg.any(1))], float)
        geo = pd.DataFrame({"width": inv.decoded_width.values, "height": inv.decoded_height.values,
                            "aspect": inv.decoded_width.values / inv.decoded_height.values, "fg_area": fg.mean((1, 2)),
                            "bb_h": (bb[:, 1] - bb[:, 0]) / 224, "bb_w": (bb[:, 3] - bb[:, 2]) / 224,
                            "bb_cy": (bb[:, 1] + bb[:, 0]) / 448, "bb_cx": (bb[:, 3] + bb[:, 2]) / 448})
        for c in geo.columns:
            v = geo[c].values
            r = {"dataset": n, "feature": c, "all_mean": v.mean(), "all_sd": v.std(ddof=1), "all_min": v.min(),
                 "all_max": v.max(), "n_distinct": len(np.unique(v)),
                 "kruskal_p": kruskal(*[v[y == k] for k in range(4)]).pvalue if len(np.unique(v)) > 1 else np.nan}
            for k, g in enumerate(("VF", "F", "NS", "S")):
                r[f"mean_{g}"] = v[y == k].mean(); r[f"median_{g}"] = np.median(v[y == k])
            byg.append(r)
        sets = {"size and aspect ratio": ["width", "height", "aspect"], "size, aspect ratio and mask geometry": list(geo.columns)}
        for lab, cols in sets.items():
            f1s = []
            for f in A.FOLDS:
                zz = np.load(b / f"results/k5_tld_sq/probs/tld_s0_fold{f}.npz"); te = zz["te"]
                trv = np.concatenate([zz["tr"], zz["va"]])
                m = RandomForestClassifier(500, min_samples_leaf=2, random_state=0, class_weight="balanced",
                                           n_jobs=-1).fit(geo[cols].values[trv], y[trv])
                f1s.append(f1_score(y[te], m.predict(geo[cols].values[te]), average="macro"))
            const = all(geo[c].nunique() == 1 for c in cols)
            probe.append({"dataset": n, "features": lab, "constant_features": const, "f1": np.mean(f1s),
                          "f1_fold_sd": np.std(f1s, ddof=1)})
    return pd.DataFrame(byg), pd.DataFrame(probe)


def expert_agreement():
    rows = []
    for n, b in A.SETS.items():
        for s in A.SEEDS:
            for f in A.FOLDS:
                D = A.load(b, s, f); D2 = A.load(b, (s + 1) % 4, f); te = D["te"]; yt = D["y"][te]
                h, t = D["HR"][te].argmax(1), D["TLD"][te].argmax(1)
                rows.append({"dataset": n, "seed": s, "fold": f, "HR_vs_TLD": (h != t).mean(),
                             "TLD_right_given_HR_wrong": ((t == yt) & (h != yt)).sum() / max((h != yt).sum(), 1),
                             "R50_vs_R50": (D["R50"][te].argmax(1) != D2["R50"][te].argmax(1)).mean(),
                             "HR_vs_HR": (h != D2["HR"][te].argmax(1)).mean(),
                             "TLD_vs_TLD": (t != D2["TLD"][te].argmax(1)).mean()})
    return pd.DataFrame(rows).groupby("dataset", sort=False).mean().drop(columns=["seed", "fold"]).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s4 = pd.read_csv(RP / "ablation_summary.csv"); s4 = s4[s4.seeds == "4seeds"]
    tc, pc, tw, er, ct = [], [], [], [], []
    for n, b in PDIR.items():
        z = np.load(RP / b / "preds.npz"); d = pd.read_csv(RP / b / "per_fold.csv")
        x = d.groupby(["model", "fold"]).mean(numeric_only=True); nte, ntr = sizes(n)
        tc += two_class(n, z); pc += paired(n, x, nte, ntr); tw.append(torry(n, z)); er += errors(n, z)
        for m, g in CTRL.items():
            r = s4[(s4.dataset == n) & (s4.model == m)].iloc[0]
            ct.append({"dataset": n, "model": m, "gmacs": g, "f1": r.f1, "f1_2": r.f1_2, "acc_2": r.acc_2, "ece": r.ece})
    pc = pd.DataFrame(pc); prim = (pc.a == PROP) & (pc.b == "R50") & (pc.metric == "f1")
    pc["p_holm_primary"] = np.nan; pc.loc[prim, "p_holm_primary"] = holm(pc.loc[prim, "p"].values)
    ct = pd.DataFrame(ct); ct = ct.merge(ct.groupby("model").f1.mean().rename("f1_mean_of_sets"), on="model")
    out = {"two_class": pd.DataFrame(tc), "paired_ci": pc, "controls": ct, "torry_within": pd.DataFrame(tw),
           "error_counts": pd.DataFrame(er), "earlier_input_ordinal": earlier_input(),
           "calibration_ts": calibration_ts(), "seed_sensitivity": seed_sensitivity(),
           "expert_agreement": expert_agreement()}
    out["geometry_by_grade"], out["geometry_probe"] = geometry_probe()
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
        for k, v in out.items():
            v.to_csv(OUT / f"{k}.csv", index=False); print(f"\n== {k}\n", v.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
