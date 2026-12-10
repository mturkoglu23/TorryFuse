"""Step 1 of the dataset analysis.

* checks every file for readability (PIL verify + full decode),
* builds the deterministic resized caches used by all experiments
  (224x224 PNG model input, 1600-px JPEG for figures / hashing / explainability),
* extracts per-image metadata and acquisition-condition descriptors
  (resolution, format, file size, capture time from the file name, brightness,
  contrast, colour balance, background brightness, sharpness),
* links each image to the Torrymeter-score sub-folder of the original source tree.

Outputs (working directory, per image set): dataset_analysis/image_inventory.csv, dataset_analysis/corrupted_images.csv,
cache/in224/*.png, cache/medium/*.jpg
Usage: FFR_DATASET=<tam_boy|goz|solungac_bg> python preprocessing/build_cache_and_stats.py
"""
from __future__ import annotations

import re
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from ffr_common import (cache_paths, decode_downscaled, file_sha256, list_images,  # noqa: E402
                        load_config, p)

OUT = p("dataset_analysis")


def _process(args):
    row, cfg = args
    from PIL import Image
    import cv2

    rec = {"rel_path": row["rel_path"]}
    try:
        path = row["abs_path"]
        rec["file_size_mb"] = Path(path).stat().st_size / 1024**2
        rec["sha256_file"] = file_sha256(path)
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            im.verify()  # structural check
        med, full_size, fmt = decode_downscaled(path, cfg["data"]["jpeg_draft_scale"])
        rec.update({"width": full_size[0], "height": full_size[1], "format": fmt,
                    "decoded_width": med.size[0], "decoded_height": med.size[1]})
        small_p, med_p = cache_paths(cfg, row["rel_path"])
        small_p.parent.mkdir(parents=True, exist_ok=True)
        med_p.parent.mkdir(parents=True, exist_ok=True)
        s = cfg["data"]["input_size"]
        small = med.resize((s, s), Image.BICUBIC, reducing_gap=None)
        small.save(small_p)
        L = cfg["data"]["medium_long_side"]
        r = L / max(med.size)
        medium = med.resize((round(med.size[0] * r), round(med.size[1] * r)), Image.BICUBIC)
        medium.save(med_p, quality=95)

        arr = np.asarray(medium).astype(np.float32)
        gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        h, w = gray.shape
        m = max(2, int(0.05 * min(h, w)))
        border = np.concatenate([gray[:m].ravel(), gray[-m:].ravel(), gray[:, :m].ravel(), gray[:, -m:].ravel()])
        rg = arr[..., 0] - arr[..., 1]
        yb = 0.5 * (arr[..., 0] + arr[..., 1]) - arr[..., 2]
        colorfulness = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
        hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        rec.update({
            "brightness_mean": gray.mean(), "contrast_std": gray.std(),
            "r_mean": arr[..., 0].mean(), "g_mean": arr[..., 1].mean(), "b_mean": arr[..., 2].mean(),
            "rb_ratio": arr[..., 0].mean() / max(arr[..., 2].mean(), 1e-6),
            "saturation_mean": hsv[..., 1].mean(), "colorfulness": colorfulness,
            "background_brightness": border.mean(), "background_std": border.std(),
            "sharpness_laplacian_var": cv2.Laplacian(gray, cv2.CV_32F).var(),
            "aspect_ratio": full_size[0] / full_size[1],
            "sha256_pixels224": __import__("hashlib").sha256(np.asarray(small).tobytes()).hexdigest(),
            "readable": True, "error": "",
        })
    except Exception as e:  # pragma: no cover - reported, not hidden
        rec.update({"readable": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})
    return rec


def main():
    cfg = load_config()
    df = list_images(cfg)
    m = df["filename"].str.extract(r"IMG_(\d{8})_(\d{6})")
    df["capture_datetime"] = pd.to_datetime(m[0] + m[1], format="%Y%m%d%H%M%S", errors="coerce")
    df["capture_date"] = df["capture_datetime"].dt.date.astype(str)

    # Torrymeter score sub-folder of the original (uncropped) source tree, matched by file name
    src = Path(cfg["data"].get("torrymeter_source", ""))
    tmap = {}
    if src.exists():
        for d in src.iterdir():
            if d.is_dir() and re.fullmatch(r"\d+", d.name):
                for f in d.iterdir():
                    tmap.setdefault(f.name, []).append(int(d.name))
    df["torrymeter_folder"] = df["filename"].map(lambda n: tmap.get(n, [np.nan])[0] if len(tmap.get(n, [])) <= 1 else np.nan)
    df["torrymeter_folder_ambiguous"] = df["filename"].map(lambda n: len(tmap.get(n, [])) > 1)

    with ProcessPoolExecutor(max_workers=8) as ex:
        recs = list(ex.map(_process, [(r, cfg) for r in df.to_dict("records")], chunksize=4))
    info = pd.DataFrame(recs)
    out = df.merge(info, on="rel_path", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    out.drop(columns=["trace"], errors="ignore").to_csv(OUT / "image_inventory.csv", index=False)
    bad = out[~out["readable"].astype(bool)]
    bad[["rel_path", "error"]].to_csv(OUT / "corrupted_images.csv", index=False)
    print(f"{len(out)} images, {len(bad)} unreadable. Cache: {p(cfg['data']['cache_dir'])}")


if __name__ == "__main__":
    main()
