"""SAM masks, image index and the earlier SAM-only white-background inputs, for one image set.

Run with FFR_DATASET=<tam_boy|goz|solungac_bg>, after preprocessing/build_cache_and_stats.py,
preprocessing/duplicates_similarity.py and preprocessing/make_folds.py --k 5 (all under the same FFR_DATASET).
For every readable image (rel_path order):
  * inputs.npz                 rel_path, label, torrymeter (Torrymeter folder of the image, matched by file name);
                               this index fixes the image order used by every later script
  * SAM mask                   on the 1600-px cached copy, saved as cache/sam_masks/<sha1-16>.png:
                               tam_boy, goz: SAM fish mask (common/ffr_sam_mask.py, box + mid-line point prompts);
                               solungac_bg: background-only mask (preprocessing/gill_bg_white.py: SAM prompted on the
                               paper / table near the border + SAM-protected foreground, so fish, forceps and hand
                               pixels are never whitened); the mask stored is the foreground (= not background)
  * inputs_regions_white.npz   whole224w: the 224 x 224 cached input with background set to white
                               (earlier SAM-only input, 224 px)
  * inputs_white448.npz        whole448w: 1600-px copy with white background resized to 448 x 448
                               (earlier SAM-only input, 448 px)
The SAM masks are also one of the two foreground masks of the final cleaning (preprocessing/bg_white_fullres.py).
QC sheet: dataset_analysis/view_white_qc.jpg. Images without a Torrymeter value are reported and dropped from
inputs (the Torrymeter expert needs it); none are expected.
Note: in the original project the whole-fish (tam_boy) files were produced by earlier scripts with the same mask
function and the same resizing (phase2/prepare_inputs.py, prepare_sam_white.py, prepare_white448.py); this script
merges them.
Usage: FFR_DATASET=goz python preprocessing/prepare_view.py
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from ffr_common import DATASET, load_config, load_input_array, load_medium, p  # noqa: E402
from ffr_sam_mask import sam_fish_mask  # noqa: E402
from gill_bg_white import background_mask  # noqa: E402


def main():
    cfg = load_config()
    inv = pd.read_csv(p("dataset_analysis/image_inventory.csv"))
    inv = inv[inv["readable"].astype(bool)].sort_values("rel_path").reset_index(drop=True)
    miss = inv.torrymeter_folder.isna()
    if miss.any():
        print("no Torrymeter value, dropped:", inv.loc[miss, "rel_path"].tolist())
    inv = inv[~miss].reset_index(drop=True)
    rel = inv.rel_path.tolist(); mdir = p("cache/sam_masks"); mdir.mkdir(parents=True, exist_ok=True)
    w224, w448, share, t0 = [], [], [], time.time()
    for i, rp in enumerate(rel):
        img = np.asarray(load_medium(cfg, rp)).copy()
        mp = mdir / (hashlib.sha1(rp.encode("utf-8")).hexdigest()[:16] + ".png")
        if mp.exists():
            m = np.asarray(Image.open(mp)) > 0
        elif DATASET == "solungac_bg":
            m = ~background_mask(img)[0]; Image.fromarray(m.astype(np.uint8) * 255).save(mp)
        else:
            m = sam_fish_mask(img); Image.fromarray(m.astype(np.uint8) * 255).save(mp)
        share.append(m.mean())
        small = load_input_array(cfg, rp).copy()
        small[cv2.resize(m.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST) == 0] = 255
        w224.append(small)
        img[~m] = 255
        w448.append(cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA))
        if i % 50 == 0:
            print(f"{i}/{len(rel)} {(time.time() - t0) / (i + 1):.1f} s/img", flush=True)
    out = p("cache/phase2"); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "inputs.npz", rel_path=np.array(rel), label=inv.label.values,
                        torrymeter=inv.torrymeter_folder.values.astype(np.float32))
    np.savez_compressed(out / "inputs_regions_white.npz", rel_path=np.array(rel), fish_share=np.array(share, np.float32),
                        whole224w=np.stack(w224))
    np.savez_compressed(out / "inputs_white448.npz", rel_path=np.array(rel), whole448w=np.stack(w448))
    rng = np.random.default_rng(7)
    rows = [np.hstack([load_input_array(cfg, rel[i]), w224[i]]) for i in rng.choice(len(rel), 8, replace=False)]
    cv2.imwrite(str(p("dataset_analysis/view_white_qc.jpg")), np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(DATASET, "saved", len(rel), "images; class counts", np.bincount(inv.label.values).tolist(),
          "mean fish share", round(float(np.mean(share)), 3))


if __name__ == "__main__":
    main()
