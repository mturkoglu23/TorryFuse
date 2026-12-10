"""Fish segmentation with Segment Anything (SAM ViT-H, facebook/sam-vit-huge) for the background experiments.

The classical mask (ffr_fishmask) confuses the silvery belly and pale fins with the white tray. SAM is prompted with
  * a box: bounding box of the classical convex-hull mask, enlarged by 3 %
  * positive points: 5 points along the fish's mid-line inside the eroded classical mask (dorsal half, reliably fish)
and returns 3 candidate masks; the one with the highest predicted IoU is kept, reduced to its largest connected
component and hole-filled. Weights are downloaded once from the Hugging Face hub.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from ffr_fishmask import fish_mask

_MODEL = None


def _load(dev="cuda"):
    global _MODEL
    if _MODEL is None:
        from transformers import SamModel, SamProcessor
        _MODEL = (SamModel.from_pretrained("facebook/sam-vit-huge").to(dev).eval(), SamProcessor.from_pretrained("facebook/sam-vit-huge"))
    return _MODEL


@torch.no_grad()
def sam_fish_mask(img_rgb, dev="cuda"):
    model, proc = _load(dev)
    H, W = img_rgb.shape[:2]
    coarse = fish_mask(img_rgb)
    ys, xs = np.where(coarse)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    dx, dy = 0.03 * (x1 - x0), 0.03 * (y1 - y0)
    box = [max(0, x0 - dx), max(0, y0 - dy), min(W - 1, x1 + dx), min(H - 1, y1 + dy)]
    core = cv2.erode(coarse.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    pts = []
    for f in (0.2, 0.35, 0.5, 0.65, 0.8):
        x = int(x0 + f * (x1 - x0)); col = np.where(core[:, x])[0]
        if len(col):
            pts.append([x, int(col.min() + 0.35 * (col.max() - col.min()))])
    inp = proc(img_rgb, input_boxes=[[box]], input_points=[[pts]] if pts else None,
               input_labels=[[[1] * len(pts)]] if pts else None, return_tensors="pt").to(dev)
    out = model(**inp, multimask_output=True)
    masks = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0]
    m = masks[int(out.iou_scores[0, 0].argmax())].numpy().astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = np.zeros_like(m); cv2.drawContours(m, cnts, -1, 1, thickness=-1)
    return m.astype(bool)
