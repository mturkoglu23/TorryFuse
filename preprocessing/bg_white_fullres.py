"""Background whitening at the ORIGINAL resolution (no resizing, no colour change) for the three datasets.

Foreground (kept unchanged) = BiRefNet_HR foreground  OR  the existing SAM mask of the dataset:
  * BiRefNet_HR (ZhengPeng7/BiRefNet_HR, MIT): run on the whole image resized to 2048 x 2048, foreground probability
    resized back to the original size (bilinear), threshold 0.5. Keeps pale belly, jaw and fin edges that SAM
    confused with the white paper.
  * SAM mask (cache/sam_masks of preprocessing/prepare_view.py, 1600-px copy, resized back with bilinear + threshold
    0.5): tam_boy and goz = SAM fish mask (common/ffr_sam_mask.py), solungac = background-only mask of the solungac_bg
    set (preprocessing/gill_bg_white.py). Keeps hands / gloves / forceps that BiRefNet sometimes drops.
A pixel is whitened only when BOTH methods call it background, so the remaining error type is a bit of paper left
unwhitened, never a removed fish / hand pixel. Every kept pixel is copied unchanged from the decoded original
(EXIF orientation applied, as in ffr_common.decode_downscaled).
Output (one folder for the three datasets, CLEAN_ROOT = <WORK>/cleaned_fullres or $FFR_CLEAN_ROOT):
  <CLEAN_ROOT>/<tam_boy|goz|solungac>/<class>/<file>.jpg
      JPEG quality 100, 4:4:4 chroma (no subsampling), original size
  .../_masks/<dataset>/<class>/<file>.png   1-bit foreground mask, original size
  .../<dataset>_summary.csv                    size, foreground share of BiRefNet / SAM / union
solungac only: SAM's background-only mask sometimes keeps a large sheet of the paper. Connected regions that only SAM
keeps (not BiRefNet) are whitened when they look like paper (median HSV saturation < 25 and value > 140, OpenCV
scale); bare hands (S ~ 100-118), latex gloves (S ~ 30-60) and blue gloves (S ~ 95) stay. BiRefNet's fish is never touched.
Resumable (existing outputs are skipped). Needs a CUDA GPU (BiRefNet_HR runs in fp16).
Usage: python preprocessing/bg_white_fullres.py tam_boy [--limit N] [--redo] [--shard i/n]
(--redo overwrites; a shard writes <name>_summary_<i>.csv). The BiRefNet_HR weights and remote code are downloaded
from the Hugging Face hub (ZhengPeng7/BiRefNet_HR, MIT licence); --revision pins a hub revision.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModelForImageSegmentation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from ffr_common import CLEAN_ROOT, dataset_dir, image_dir, load_config  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = CLEAN_ROOT
# output name -> project image set whose source images and cache/sam_masks are used
SETS = {"tam_boy": "tam_boy", "goz": "goz", "solungac": "solungac_bg"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def biref_mask(model, img: Image.Image) -> np.ndarray:
    W, H = img.size
    x = torch.from_numpy(np.asarray(img.resize((2048, 2048), Image.BICUBIC))).permute(2, 0, 1)[None].float() / 255
    pr = model(((x - MEAN) / STD).cuda().half())[-1].sigmoid().float()
    # to an aspect-correct intermediate size on the GPU, then to the full size with OpenCV (uint8, bilinear)
    s = 2048 / max(W, H)
    pr = F.interpolate(pr, size=(round(H * s), round(W * s)), mode="bilinear", align_corners=False)[0, 0]
    pr = (pr * 255).round().byte().cpu().numpy()
    return cv2.resize(pr, (W, H), interpolation=cv2.INTER_LINEAR) >= 128


def paper_regions(img: Image.Image, bi: np.ndarray, sam: np.ndarray, s: int = 8) -> np.ndarray:
    """Full-size mask of SAM-only regions that look like paper (low saturation, bright)."""
    W, H = img.size; w, h = W // s, H // s
    so = cv2.resize((sam & ~bi).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(np.asarray(img.resize((w, h), Image.BILINEAR)), cv2.COLOR_RGB2HSV)
    n, lab, st, _ = cv2.connectedComponentsWithStats(so)
    paper = np.zeros((h, w), np.uint8)
    for j in range(1, n):
        if st[j, cv2.CC_STAT_AREA] < 0.0005 * w * h:
            continue
        px = hsv[lab == j]
        if np.median(px[:, 1]) < 25 and np.median(px[:, 2]) > 140:
            paper[lab == j] = 1
    paper = cv2.dilate(paper, np.ones((3, 3), np.uint8))  # cover the low-res component borders
    return (cv2.resize(paper, (W, H), interpolation=cv2.INTER_NEAREST) > 0) & sam & ~bi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name", choices=list(SETS)); ap.add_argument("--limit", type=int)
    ap.add_argument("--redo", action="store_true"); ap.add_argument("--shard")
    ap.add_argument("--revision", default=None, help="Hugging Face revision of ZhengPeng7/BiRefNet_HR (default: latest)")
    a = ap.parse_args()
    proj = SETS[a.name]
    src = image_dir(load_config(), proj)
    base = dataset_dir(proj)
    rel = [str(r) for r in np.load(base / "cache/phase2/inputs.npz")["rel_path"]]
    if a.limit:
        rel = rel[:: max(1, len(rel) // a.limit)][:a.limit]
    if a.shard:
        i, n = map(int, a.shard.split("/")); rel = rel[i::n]
    model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_HR", trust_remote_code=True,
                                                          revision=a.revision).cuda().eval().half()
    csv = OUT / (f"{a.name}_summary_{a.shard.split('/')[0]}.csv" if a.shard else f"{a.name}_summary.csv")
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {r["rel_path"] for r in rows}; t0 = time.time()
    for i, rp in enumerate(rel):
        jp = (OUT / a.name / rp).with_suffix(".jpg"); mp = (OUT / "_masks" / a.name / rp).with_suffix(".png")
        if not a.redo and rp in done and jp.exists() and mp.exists():
            continue
        img = ImageOps.exif_transpose(Image.open(src / rp)).convert("RGB"); W, H = img.size
        bi = biref_mask(model, img)
        key = hashlib.sha1(rp.encode("utf-8")).hexdigest()[:16]
        sm = np.asarray(Image.open(base / "cache/sam_masks" / f"{key}.png"))
        assert abs(sm.shape[1] / sm.shape[0] - W / H) < 0.01, (rp, sm.shape, (W, H))
        sam = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR) >= 128
        keep = bi | sam
        paper = paper_regions(img, bi, sam) if a.name == "solungac" else np.zeros_like(keep)
        keep &= ~paper
        arr = np.asarray(img).copy(); arr[~keep] = 255
        jp.parent.mkdir(parents=True, exist_ok=True); mp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(jp, quality=100, subsampling=0)
        Image.fromarray(keep).save(mp, optimize=True)
        rows = [r for r in rows if r["rel_path"] != rp] + [{"rel_path": rp, "width": W, "height": H,
                "fg_birefnet": float(bi.mean()), "fg_sam": float(sam.mean()), "fg_kept": float(keep.mean()),
                "fish_saved_vs_sam": float((bi & ~sam).mean()), "kept_only_by_sam": float((keep & sam & ~bi).mean()),
                "paper_removed": float(paper.mean())}]
        pd.DataFrame(rows).to_csv(csv, index=False)
        print(f"[{time.strftime('%H:%M:%S')}] {a.name} {i + 1}/{len(rel)} {rp} {(time.time() - t0) / (i + 1):.1f} s/img",
              flush=True)
    print(f"{a.name} finished: {len(rows)} images", flush=True)


if __name__ == "__main__":
    main()
