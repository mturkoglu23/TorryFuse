"""Training-time data augmentation shared by ALL networks (baseline, HR, TLD and the backbone screening).

Colour-preserving geometric and photometric augmentation, applied on the GPU to uint8 batches,
training images only (validation and test images are never augmented):
  * horizontal flip                     p = 0.5
  * random resized crop                 area 85-100 %, aspect ratio x0.9-1.1, resized back to the input size
  * rotation                            uniform +-10 degrees
  * brightness / contrast               factors uniform in [0.9, 1.1]
Saturation and hue are deliberately NOT changed: colour change (saturation, red/blue ratio) is a
freshness cue. Empty corners created by rotation are filled with the image's own median border colour.
Randomness comes from a seeded CPU generator, so runs are reproducible.
"""
from __future__ import annotations

import math

import torch
import torchvision.transforms.v2.functional as TF

POLICY = {"hflip_p": 0.5, "crop_area": (0.85, 1.0), "crop_ratio": (0.9, 1.1), "rotation_deg": 10.0,
          "brightness": (0.9, 1.1), "contrast": (0.9, 1.1), "saturation": None, "hue": None}


def _u(gen, lo, hi):
    return lo + (hi - lo) * torch.rand(1, generator=gen).item()


def augment(x: torch.Tensor, gen: torch.Generator, extra: torch.Tensor | None = None):
    """x: B x 3 x H x W uint8 (any device) -> augmented uint8 batch of the same shape.
    extra (optional, B x C x H x W uint8, e.g. a fish mask) receives exactly the same geometric transforms
    (no photometric ones); then (x_aug, extra_aug) is returned. The random draws do not depend on extra."""
    B, _, H, W = x.shape
    out, out_e = [], []
    for i in range(B):
        img = x[i]
        if extra is not None:
            img = torch.cat([img, extra[i]], 0)
        border = torch.cat([img[:, 0, :], img[:, -1, :], img[:, :, 0], img[:, :, -1]], 1)
        fill = border.float().median(1).values.round().tolist()
        if extra is not None:
            fill = fill[:3] + [0.0] * extra.shape[1]
        if torch.rand(1, generator=gen).item() < POLICY["hflip_p"]:
            img = TF.horizontal_flip(img)
        area = _u(gen, *POLICY["crop_area"]) * H * W
        ratio = (W / H) * math.exp(_u(gen, math.log(POLICY["crop_ratio"][0]), math.log(POLICY["crop_ratio"][1])))
        ch = min(H, int(round(math.sqrt(area / ratio)))); cw = min(W, int(round(math.sqrt(area * ratio))))
        top = int(_u(gen, 0, H - ch)); left = int(_u(gen, 0, W - cw))
        img = TF.resized_crop(img, top, left, ch, cw, [H, W], antialias=True)
        img = TF.rotate(img, _u(gen, -POLICY["rotation_deg"], POLICY["rotation_deg"]), fill=fill)
        if extra is not None:
            out_e.append(img[3:]); img = img[:3]
        img = TF.adjust_brightness(img, _u(gen, *POLICY["brightness"]))
        img = TF.adjust_contrast(img, _u(gen, *POLICY["contrast"]))
        out.append(img)
    return torch.stack(out) if extra is None else (torch.stack(out), torch.stack(out_e))
