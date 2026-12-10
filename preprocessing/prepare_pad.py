"""Network inputs from the full-resolution background-whitened images (preprocessing/bg_white_fullres.py).

MAIN INPUT of the paper = --sq (cleaned square input). Without --sq the aspect-preserving padded variant of
Section 3.5 is written.

The earlier inputs (whole224w, whole448w) squashed every photo to a square, which distorted the fish shape
(tam_boy is ~2:1, goz / solungac 3:4). Here each cleaned image (<CLEAN_ROOT>/<set>/<rel>.jpg) is
centred on a white square canvas of side max(W, H) (white padding, no crop, no stretch) and resized with area
averaging to 448 x 448 and 224 x 224. JPEG DCT draft decoding (1/2..1/8, always >= 2x the 448 target) is used for
speed. rel_path order = cache/phase2/inputs.npz of the dataset, so folds, labels and Torrymeter values are unchanged.
Outputs (under the dataset's cache): cache/phase2/inputs_regions_white_pad.npz (rel_path, whole224w),
  cache/phase2/inputs_white448_pad.npz (rel_path, whole448w), dataset_analysis/pad_qc.jpg
Training scripts read them with FFR_INPUT=pad (results under <TAG>_pad).
--sq: the old framing instead (whole frame squashed to the square, no padding; the fish covers as many pixels as in
  the old whole448w / whole224w) but from the new cleaned images -> *_sq.npz, read with FFR_INPUT=sq.
Usage: FFR_DATASET=<tam_boy|goz|solungac_bg> python preprocessing/prepare_pad.py [--sq]
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from ffr_common import CLEAN_ROOT, DATASET, p  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
CLEAN = CLEAN_ROOT
FOLDER = {"tam_boy": "tam_boy", "goz": "goz", "solungac_bg": "solungac"}


def pad_resize(path: str, sq: bool = False) -> tuple[np.ndarray, np.ndarray]:
    im = Image.open(path); W, H = im.size
    k = max(1, min(8, max(W, H) // 896))
    im.draft("RGB", (W // k, H // k))  # PIL decodes at the smallest DCT scale >= this size
    a = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    if sq:
        return (cv2.resize(a, (448, 448), interpolation=cv2.INTER_AREA),
                cv2.resize(a, (224, 224), interpolation=cv2.INTER_AREA))
    h, w = a.shape[:2]; s = max(h, w)
    c = np.full((s, s, 3), 255, np.uint8)
    c[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    return (cv2.resize(c, (448, 448), interpolation=cv2.INTER_AREA),
            cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA))


def main():
    sq = "--sq" in sys.argv; tag = "_sq" if sq else "_pad"
    rel = [str(r) for r in np.load(p("cache/phase2/inputs.npz"))["rel_path"]]
    paths = [str((CLEAN / FOLDER[DATASET] / r).with_suffix(".jpg")) for r in rel]
    missing = [q for q in paths if not Path(q).exists()]
    assert not missing, missing[:5]
    with ProcessPoolExecutor(16) as ex:
        res = list(ex.map(pad_resize, paths, [sq] * len(paths), chunksize=4))
    w448 = np.stack([r[0] for r in res]); w224 = np.stack([r[1] for r in res])
    out = p("cache/phase2")
    np.savez_compressed(out / f"inputs_regions_white{tag}.npz", rel_path=np.array(rel), whole224w=w224)
    np.savez_compressed(out / f"inputs_white448{tag}.npz", rel_path=np.array(rel), whole448w=w448)
    old = np.load(out / "inputs_white448.npz")["whole448w"]
    idx = np.random.default_rng(7).choice(len(rel), 6, replace=False)
    qc = np.vstack([np.hstack([old[i], np.full((448, 8, 3), 128, np.uint8), w448[i]]) for i in idx])
    p("dataset_analysis").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p(f"dataset_analysis/{tag[1:]}_qc.jpg")), qc[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(DATASET, len(rel), w448.shape, w224.shape)


if __name__ == "__main__":
    main()
