"""Lay out the published TorryFuse image dataset in the folder structure the scripts expect.

The published dataset (see README, Data availability) has the form
    TorryFuse_dataset/{whole_fish,eye,gill}/<grade>/<ID>.jpg, labels.csv, folds_k5.csv
This script creates, below the data root (configs/experiment_config.yaml or FFR_DATA_ROOT),
  * <image_dirs[set]>/<grade>/<ID>.jpg           the images (hard links, or copies with --copy)
  * <torrymeter_dirs[set]>/<t>/<ID>.jpg          the Torrymeter tree: one entry per image in the folder of its reading
                                                 (hard link; with --copy an empty marker file, only its name is read)
and, in the working directory (FFR_WORKDIR), the five-fold assignment of the paper:
  * results/splits/folds_k5.csv (whole fish), datasets/<set>/results/splits/folds_k5.csv (eye, gill)
With these folds in place, skip preprocessing/make_folds.py (it would refuse to overwrite them).

Usage: python preprocessing/unpack_release_dataset.py --release /path/to/TorryFuse_dataset [--copy]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from ffr_common import data_root, dataset_dir, load_config  # noqa: E402

SETS = {"whole_fish": "tam_boy", "eye": "goz", "gill": "solungac_bg"}


def place(src: Path, dst: Path, copy: bool, marker: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    if marker:
        dst.touch()
    else:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, type=Path, help="folder of the published dataset")
    ap.add_argument("--copy", action="store_true", help="copy instead of hard-linking the images")
    a = ap.parse_args()

    cfg = load_config()
    root = data_root(cfg)
    classes = cfg["data"]["classes"]
    labels = pd.read_csv(a.release / "labels.csv")
    folds = pd.read_csv(a.release / "folds_k5.csv")
    for pub, key in SETS.items():
        lab = labels[labels.image_set == pub]
        img_dir = root / cfg["data"]["image_dirs"][key]
        tor_dir = root / cfg["data"]["torrymeter_dirs"][key]
        for r in lab.itertuples():
            src = a.release / r.file
            name = Path(r.file).name
            place(src, img_dir / r.grade / name, a.copy)
            place(src, tor_dir / str(int(r.torrymeter)) / name, a.copy, marker=True)
        f = folds[folds.image_set == pub].merge(lab[["image_id", "grade", "label"]], on="image_id", how="left")
        assert f["grade"].notna().all() and set(f["grade"]) <= set(classes)
        f["rel_path"] = f["grade"] + "/" + f["image_id"] + ".jpg"
        out = dataset_dir(key) / "results" / "splits" / "folds_k5.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        f.rename(columns={"grade": "class_name"})[["fold", "rel_path", "label", "class_name", "role"]] \
            .sort_values(["fold", "rel_path"]).to_csv(out, index=False)
        print(f"{pub:10s} -> {key:11s} {len(lab)} images, {len(f)} fold rows -> {out}")


if __name__ == "__main__":
    main()
