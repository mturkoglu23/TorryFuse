"""Step 2 of the dataset analysis: exact duplicates, near-duplicates and similarity.

* exact duplicates: identical file SHA-256 or identical decoded 224x224 pixels,
* near-duplicates: perceptual hashes (pHash, dHash, aHash; 64-bit Hamming distance),
* semantic similarity: cosine similarity of ImageNet ResNet-50 global features,
* class-level similarity matrices (mean pHash distance / mean cosine similarity),
* nearest-neighbour label agreement (how often the most similar image has the same class).

Outputs (dataset_analysis/): duplicate_analysis.csv, near_duplicate_pairs.csv,
image_hashes.csv, embedding_nn.csv, class_similarity_*.csv, embeddings_resnet50.npy, exact_duplicate_groups.csv
(the exact-duplicate groups, near-duplicate pairs and embeddings are required by preprocessing/make_folds.py)
Usage: FFR_DATASET=<tam_boy|goz|solungac_bg> python preprocessing/duplicates_similarity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from ffr_common import build_model, load_config, load_input_array, load_medium, norm_stats, p  # noqa: E402

OUT = p("dataset_analysis")


def hamming_matrix(hashes: list) -> np.ndarray:
    bits = np.array([h.hash.flatten() for h in hashes], dtype=np.uint8)
    # Hamming = count of differing bits
    return (bits[:, None, :] != bits[None, :, :]).sum(-1)


def main():
    cfg = load_config()
    inv = pd.read_csv(OUT / "image_inventory.csv")
    inv = inv[inv["readable"].astype(bool)].reset_index(drop=True)
    classes = cfg["data"]["classes"]
    n = len(inv)

    # ---------------- perceptual hashes ----------------
    ph, dh, ah = [], [], []
    for rp in inv["rel_path"]:
        im = load_medium(cfg, rp)
        ph.append(imagehash.phash(im)); dh.append(imagehash.dhash(im)); ah.append(imagehash.average_hash(im))
    H = {"phash": hamming_matrix(ph), "dhash": hamming_matrix(dh), "ahash": hamming_matrix(ah)}
    pd.DataFrame({"rel_path": inv["rel_path"], "phash": [str(h) for h in ph], "dhash": [str(h) for h in dh],
                  "ahash": [str(h) for h in ah]}).to_csv(OUT / "image_hashes.csv", index=False)

    # ---------------- deep features ----------------
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    spec = {"timm": cfg["leakage"]["embedding_model"]}
    model = build_model(spec, num_classes=0).to(dev).eval()
    mean, std = norm_stats(model)
    mean_t = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, n, 32):
            batch = np.stack([load_input_array(cfg, rp) for rp in inv["rel_path"][i:i + 32]])
            x = torch.from_numpy(batch).to(dev).permute(0, 3, 1, 2).float() / 255.0
            feats.append(model((x - mean_t) / std_t).cpu().numpy())
    E = np.concatenate(feats)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    np.save(OUT / "embeddings_resnet50.npy", E)
    C = E @ E.T

    # ---------------- exact duplicates ----------------
    dup_rows = []
    for key in ["sha256_file", "sha256_pixels224"]:
        for hval, grp in inv.groupby(key):
            if len(grp) > 1:
                dup_rows.append({"criterion": key, "hash": hval, "n_images": len(grp),
                                 "rel_paths": " | ".join(grp["rel_path"]),
                                 "classes": " | ".join(grp["class_name"]),
                                 "cross_class": grp["class_name"].nunique() > 1})
    # group id: images that are exact duplicates by any criterion share a group
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for key in ["sha256_file", "sha256_pixels224"]:
        for _, idx in inv.groupby(key).groups.items():
            idx = list(idx)
            for j in idx[1:]:
                parent[find(j)] = find(idx[0])
    inv["exact_dup_group"] = [find(i) for i in range(n)]
    inv[["rel_path", "exact_dup_group"]].to_csv(OUT / "exact_duplicate_groups.csv", index=False)

    # ---------------- near-duplicate pairs ----------------
    thr = cfg["leakage"]["near_duplicate_threshold"]
    cthr = cfg["leakage"]["embedding_cosine_threshold"]
    iu = np.triu_indices(n, 1)
    pairs = pd.DataFrame({"i": iu[0], "j": iu[1], "phash_dist": H["phash"][iu], "dhash_dist": H["dhash"][iu],
                          "ahash_dist": H["ahash"][iu], "cosine": C[iu]})
    pairs["rel_path_i"] = inv["rel_path"].values[pairs["i"]]
    pairs["rel_path_j"] = inv["rel_path"].values[pairs["j"]]
    pairs["class_i"] = inv["class_name"].values[pairs["i"]]
    pairs["class_j"] = inv["class_name"].values[pairs["j"]]
    pairs["same_class"] = pairs["class_i"] == pairs["class_j"]
    pairs["near_dup_hash"] = pairs["phash_dist"] <= thr
    pairs["near_dup_strict"] = (pairs["phash_dist"] <= thr) & (pairs["dhash_dist"] <= thr) & (pairs["ahash_dist"] <= thr)
    pairs["near_dup_embedding"] = pairs["cosine"] >= cthr
    flagged = pairs[pairs["near_dup_hash"] | pairs["near_dup_embedding"]].sort_values("phash_dist")
    flagged.to_csv(OUT / "near_duplicate_pairs.csv", index=False)

    # ---------------- summary table ----------------
    summary = [
        ("total_images_readable", n),
        ("exact_duplicate_sets_file_sha256", int(sum(r["criterion"] == "sha256_file" for r in dup_rows))),
        ("exact_duplicate_sets_pixel_sha256", int(sum(r["criterion"] == "sha256_pixels224" for r in dup_rows))),
        ("images_in_exact_duplicate_sets", int((inv.groupby("exact_dup_group")["rel_path"].transform("size") > 1).sum())),
        (f"near_dup_pairs_phash_le_{thr}", int(pairs["near_dup_hash"].sum())),
        (f"near_dup_pairs_phash_le_{thr}_cross_class", int((pairs["near_dup_hash"] & ~pairs["same_class"]).sum())),
        (f"near_dup_pairs_all_hashes_le_{thr}", int(pairs["near_dup_strict"].sum())),
        (f"near_dup_pairs_cosine_ge_{cthr}", int(pairs["near_dup_embedding"].sum())),
        (f"near_dup_pairs_cosine_ge_{cthr}_cross_class", int((pairs["near_dup_embedding"] & ~pairs["same_class"]).sum())),
        ("images_with_any_hash_near_dup", int(len(set(flagged.loc[flagged.near_dup_hash, "i"]) | set(flagged.loc[flagged.near_dup_hash, "j"])))),
        ("min_phash_distance_between_any_two_images", int(pairs["phash_dist"].min())),
        ("median_phash_distance", float(pairs["phash_dist"].median())),
        ("max_cosine_between_any_two_images", float(pairs["cosine"].max())),
    ]
    dup_df = pd.DataFrame(dup_rows) if dup_rows else pd.DataFrame(
        [{"criterion": "none", "hash": "", "n_images": 0, "rel_paths": "", "classes": "", "cross_class": False}])
    dup_df.to_csv(OUT / "exact_duplicate_sets.csv", index=False)
    pd.DataFrame(summary, columns=["metric", "value"]).to_csv(OUT / "duplicate_analysis.csv", index=False)

    # ---------------- per-image nearest neighbour ----------------
    Cn = C.copy(); np.fill_diagonal(Cn, -np.inf)
    Hn = H["phash"].astype(float).copy(); np.fill_diagonal(Hn, np.inf)
    nn_c = Cn.argmax(1); nn_h = Hn.argmin(1)
    nn = pd.DataFrame({
        "rel_path": inv["rel_path"], "class_name": inv["class_name"],
        "nn_cosine_path": inv["rel_path"].values[nn_c], "nn_cosine": Cn.max(1),
        "nn_cosine_class": inv["class_name"].values[nn_c],
        "nn_phash_path": inv["rel_path"].values[nn_h], "nn_phash_dist": Hn.min(1),
        "nn_phash_class": inv["class_name"].values[nn_h]})
    nn["nn_cosine_same_class"] = nn["class_name"] == nn["nn_cosine_class"]
    nn["nn_phash_same_class"] = nn["class_name"] == nn["nn_phash_class"]
    nn.to_csv(OUT / "embedding_nn.csv", index=False)
    nn.groupby("class_name")[["nn_cosine_same_class", "nn_phash_same_class", "nn_cosine", "nn_phash_dist"]] \
        .mean().reindex(classes).to_csv(OUT / "nearest_neighbour_label_agreement.csv")

    # ---------------- class similarity matrices ----------------
    lab = inv["label"].values
    k = len(classes)
    mc = np.zeros((k, k)); mh = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            sub_c = C[np.ix_(lab == a, lab == b)]; sub_h = H["phash"][np.ix_(lab == a, lab == b)]
            if a == b:
                tri = np.triu_indices(sub_c.shape[0], 1)
                mc[a, b] = sub_c[tri].mean(); mh[a, b] = sub_h[tri].mean()
            else:
                mc[a, b] = sub_c.mean(); mh[a, b] = sub_h.mean()
    pd.DataFrame(mc, index=classes, columns=classes).to_csv(OUT / "class_similarity_cosine.csv")
    pd.DataFrame(mh, index=classes, columns=classes).to_csv(OUT / "class_similarity_phash.csv")
    print(pd.DataFrame(summary, columns=["metric", "value"]).to_string(index=False))


if __name__ == "__main__":
    main()
