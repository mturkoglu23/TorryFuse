"""Create the cross-validation splits shared by all models and audit them for leakage.

* Outer split: StratifiedKFold(shuffle=True, random_state=42) on the four classes.
  If exact duplicates exist, StratifiedGroupKFold is used with the exact-duplicate
  sets as groups so identical images can never fall on both sides of a split.
  (No fish-ID grouping is performed, by design of the study.)
* Inner split: a stratified validation subset taken ONLY from the outer training part
  (used for early stopping / checkpoint selection). The test fold is never touched.
* Audit: train/val/test disjointness, exact duplicates across sets, perceptual-hash and
  embedding near-duplicates crossing train->test, nearest-train similarity of test images.

Usage:  FFR_DATASET=<tam_boy|goz|solungac_bg> python preprocessing/make_folds.py --k 5
Outputs: results/splits/folds_k{K}.csv, results/splits/leakage_report_k{K}.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from ffr_common import load_config, p, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    k = args.k or cfg["cv"]["n_splits"]
    rs = cfg["cv"]["random_state"]

    inv = pd.read_csv(p("dataset_analysis/image_inventory.csv"))
    inv = inv[inv["readable"].astype(bool)].reset_index(drop=True)
    groups = pd.read_csv(p("dataset_analysis/exact_duplicate_groups.csv")).set_index("rel_path")["exact_dup_group"]
    inv["group"] = inv["rel_path"].map(groups)
    has_dups = inv["group"].duplicated().any()
    y = inv["label"].values

    if has_dups:
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=rs)
        outer = list(splitter.split(inv, y, groups=inv["group"]))
        method = "StratifiedGroupKFold (groups = exact-duplicate sets only)"
    else:
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=rs)
        outer = list(splitter.split(inv, y))
        method = "StratifiedKFold"

    rows = []
    for f, (tr, te) in enumerate(outer):
        # validation from the training part only; keep exact-duplicate sets together
        g_tr = inv.loc[tr, "group"].values
        ug, first = np.unique(g_tr, return_index=True)
        tr_g, va_g = train_test_split(ug, test_size=cfg["cv"]["val_fraction"],
                                      stratify=y[tr][first], random_state=cfg["cv"]["val_random_state"])
        va_set = set(va_g)
        for i in tr:
            rows.append({"fold": f, "rel_path": inv.at[i, "rel_path"], "label": int(y[i]),
                         "class_name": inv.at[i, "class_name"],
                         "role": "val" if inv.at[i, "group"] in va_set else "train"})
        for i in te:
            rows.append({"fold": f, "rel_path": inv.at[i, "rel_path"], "label": int(y[i]),
                         "class_name": inv.at[i, "class_name"], "role": "test"})
    folds = pd.DataFrame(rows)
    out_dir = p("results/splits")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"folds_k{k}.csv"
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        same = old.sort_values(["fold", "rel_path"]).reset_index(drop=True)[["fold", "rel_path", "role"]] \
            .equals(folds.sort_values(["fold", "rel_path"]).reset_index(drop=True)[["fold", "rel_path", "role"]])
        if not same:
            raise SystemExit(f"{out_csv} exists with DIFFERENT splits - refusing to overwrite.")
    folds.to_csv(out_csv, index=False)

    # ------------------------------ audit ------------------------------
    pairs = pd.read_csv(p("dataset_analysis/near_duplicate_pairs.csv"))
    E = np.load(p("dataset_analysis/embeddings_resnet50.npy"))
    idx = {r: i for i, r in enumerate(inv["rel_path"])}
    C = E @ E.T
    thr = cfg["leakage"]["near_duplicate_threshold"]
    cthr = cfg["leakage"]["embedding_cosine_threshold"]
    audit = []
    for f in range(k):
        d = folds[folds.fold == f]
        sets = {r: set(d.loc[d.role == r, "rel_path"]) for r in ["train", "val", "test"]}
        assert not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"]) and not (sets["train"] & sets["val"])
        assert len(sets["train"] | sets["val"] | sets["test"]) == len(inv)
        trv = sets["train"] | sets["val"]
        g = inv.set_index("rel_path")["group"]
        exact_cross = len(set(g[list(sets["test"])]) & set(g[list(trv)]))

        def crossing(mask):
            sub = pairs[mask]
            a = sub.rel_path_i.isin(sets["test"]) & sub.rel_path_j.isin(trv)
            b = sub.rel_path_j.isin(sets["test"]) & sub.rel_path_i.isin(trv)
            sel = sub[a | b]
            test_imgs = set(sel.rel_path_i[sel.rel_path_i.isin(sets["test"])]) | set(sel.rel_path_j[sel.rel_path_j.isin(sets["test"])])
            return len(sel), len(test_imgs), int((~sel.same_class).sum())

        nh, th, xh = crossing(pairs.phash_dist <= thr)
        ne, te_, xe = crossing(pairs.cosine >= cthr)
        ti = [idx[r] for r in sets["test"]]; ri = [idx[r] for r in trv]
        max_sim = C[np.ix_(ti, ri)].max(1)
        audit.append({
            "fold": f, "n_train": len(sets["train"]), "n_val": len(sets["val"]), "n_test": len(sets["test"]),
            **{f"test_{c}": int((d[d.role == 'test'].class_name == c).sum()) for c in cfg["data"]["classes"]},
            **{f"val_{c}": int((d[d.role == 'val'].class_name == c).sum()) for c in cfg["data"]["classes"]},
            "overlap_train_test": 0, "overlap_val_test": 0, "overlap_train_val": 0,
            "exact_duplicate_sets_crossing_test": exact_cross,
            f"phash_le_{thr}_pairs_crossing_test": nh, f"test_images_with_phash_le_{thr}_in_train": th,
            f"phash_le_{thr}_crossing_pairs_cross_class": xh,
            f"cosine_ge_{cthr}_pairs_crossing_test": ne, f"test_images_with_cosine_ge_{cthr}_in_train": te_,
            "test_to_train_max_cosine_mean": float(max_sim.mean()),
            "test_to_train_max_cosine_median": float(np.median(max_sim)),
        })
    audit_df = pd.DataFrame(audit)
    audit_df.to_csv(out_dir / f"leakage_report_k{k}.csv", index=False)
    write_json(out_dir / f"split_meta_k{k}.json", {
        "method": method, "n_splits": k, "shuffle": True, "random_state": rs,
        "val_fraction_of_training_part": cfg["cv"]["val_fraction"], "val_random_state": cfg["cv"]["val_random_state"],
        "exact_duplicates_present": bool(has_dups), "fish_id_grouping": False,
        "note": "Image-level CV: repeated images of the same fish at different storage times may appear in "
                "both training and test folds; results estimate image-level, not fish-independent, generalisation."})
    print(method)
    print(audit_df.to_string(index=False))


if __name__ == "__main__":
    main()
