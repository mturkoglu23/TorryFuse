"""Background-only mask for the gill photos: only the paper / table is labelled background; fish, forceps and hand
pixels are never labelled background (they are protected).

background_mask(img) on the 1600-px cached copy:
  1. background: SAM point prompts on a ring 3 % inside the border where the patch is neutral and bright (HSV S < 40,
     V > 120); per prompt the largest SAM candidate that is > 97 % background-coloured is added
  2. refinement (3 rounds): remaining background-coloured pockets -> one SAM prompt each, accepted only if neutral,
     close in Lab chroma to the background (<= 6), smooth (local SD) and <= 15 % of the image
  3. protection: SAM objects from positive prompts on clearly non-background pixels (V < 110 or S > 60) = fish, forceps,
     hand (incl. the pale belly that looks like paper); never whitened
  4. foreground cleaning: thin lines removed (7-px opening), parts < 1 % of the image dropped, holes < 1.5 % kept as
     foreground
Returns (background mask, number of border prompts). Used by preprocessing/prepare_view.py (FFR_DATASET=solungac_bg).
"""
import sys, numpy as np, cv2, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "common"))
from ffr_sam_mask import _load

LOGIT = 0.0


def bg_like(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] < 40) & (hsv[..., 2] > 120)

@torch.no_grad()
def background_mask(img, dev="cuda"):
    model, proc = _load(dev); H, W = img.shape[:2]; like = bg_like(img)
    # candidate prompts: grid points on a ring 3 % inside the border, kept if the 15-px patch is neutral and bright
    pts = []
    for t in np.linspace(0.03, 0.97, 12):
        for x, y in ((t * W, 0.03 * H), (t * W, 0.97 * H), (0.03 * W, t * H), (0.97 * W, t * H)):
            x, y = int(x), int(y); p = like[max(0, y - 7):y + 8, max(0, x - 7):x + 8]
            if p.mean() > 0.95:
                pts.append([x, y])
    inp = proc(img, return_tensors="pt").to(dev)
    emb = model.get_image_embeddings(inp["pixel_values"])
    bg = np.zeros((H, W), bool)
    for x, y in pts:
        if bg[y, x]:
            continue
        q = proc(img, input_points=[[[[x, y]]]], return_tensors="pt").to(dev)
        out = model(image_embeddings=emb, input_points=q["input_points"], multimask_output=True)
        ms = proc.image_processor.post_process_masks(out.pred_masks.cpu(), q["original_sizes"].cpu(), q["reshaped_input_sizes"].cpu(), binarize=False)[0][0].numpy() > LOGIT
        for k in np.argsort(-ms.reshape(3, -1).sum(1)):   # largest candidate that is still almost all background-coloured
            m = ms[k]
            if m[y, x] and like[m].mean() > 0.97:
                bg |= m; break
    # refinement: background-coloured pockets still outside bg (paper strips, shaded corners) -> one more SAM prompt
    # each, accepted only if the region is background-coloured AND close in Lab colour to the background found so far
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tex = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - cv2.blur(g, (9, 9)) ** 2, 0))   # local SD: paper smooth, scales not
    for _ in range(3):
        if not bg.any():
            break
        ref = lab[bg].mean(0); tlim = max(1.5 * np.median(tex[bg]), 2.5)
        ok = lambda m: like[m].mean() > 0.97 and np.linalg.norm(lab[m].mean(0)[1:] - ref[1:]) <= 6 and             np.median(tex[m]) <= tlim and m.sum() <= 0.15 * H * W
        pocket = (like & ~bg).astype(np.uint8)
        pocket = cv2.morphologyEx(pocket, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab_cc, st, _ = cv2.connectedComponentsWithStats(pocket); added = False
        for i in np.argsort(-st[1:, cv2.CC_STAT_AREA])[:6] + 1:
            if st[i, cv2.CC_STAT_AREA] < 0.003 * H * W:
                break
            reg = lab_cc == i
            if np.linalg.norm(lab[reg].mean(0)[1:] - ref[1:]) > 6:
                continue
            dt = cv2.distanceTransform(reg.astype(np.uint8), cv2.DIST_L2, 5); y, x = np.unravel_index(dt.argmax(), dt.shape)
            q = proc(img, input_points=[[[[int(x), int(y)]]]], return_tensors="pt").to(dev)
            out = model(image_embeddings=emb, input_points=q["input_points"], multimask_output=True)
            ms = proc.image_processor.post_process_masks(out.pred_masks.cpu(), q["original_sizes"].cpu(), q["reshaped_input_sizes"].cpu(), binarize=False)[0][0].numpy() > LOGIT
            for k in np.argsort(-ms.reshape(3, -1).sum(1)):
                m = ms[k] & ~bg
                if ms[k][y, x] and m.any() and ok(m):
                    bg |= ms[k]; added = True; break
            else:
                if like[reg].mean() > 0.99 and ok(reg):      # SAM found no clean region: take the pocket itself
                    bg |= reg; added = True
        if not added:
            break
    # protection: SAM foreground objects (fish, forceps, hand) from positive points on clearly non-background pixels
    # (dark or coloured); a candidate is kept if it is not mostly background-coloured; their union is never whitened
    solid = cv2.erode(((hsv_s := cv2.cvtColor(img, cv2.COLOR_RGB2HSV))[..., 2] < 110).astype(np.uint8) |
                      (hsv_s[..., 1] > 60).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    protect = np.zeros((H, W), bool); seeds = []
    for gy in np.linspace(0.08, 0.92, 7):
        for gx in np.linspace(0.08, 0.92, 7):
            y, x = int(gy * H), int(gx * W)
            if solid[y, x]:
                seeds.append((x, y))
    for x, y in seeds:
        if protect[y, x]:
            continue
        q = proc(img, input_points=[[[[x, y]]]], return_tensors="pt").to(dev)
        out = model(image_embeddings=emb, input_points=q["input_points"], multimask_output=True)
        ms = proc.image_processor.post_process_masks(out.pred_masks.cpu(), q["original_sizes"].cpu(), q["reshaped_input_sizes"].cpu())[0][0].numpy()
        for k in np.argsort(-ms.reshape(3, -1).sum(1)):     # largest object mask that is not mostly paper
            m = ms[k]
            if m[y, x] and m.mean() < 0.7 and like[m].mean() < 0.6 and (m & bg).sum() < 0.5 * m.sum():
                protect |= m; break
    bg &= ~protect
    # small left-over specks (pencil marks, dust) inside the background -> background; foreground keeps large parts only
    fg = (~bg).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))          # drop thin lines (paper edge, pencil)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    keep = np.zeros_like(fg, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 0.01 * H * W:
            keep |= lab == i
    # holes inside fish / hand / forceps smaller than 1.5 % of the image are kept as foreground (never whiten the fish)
    hole = (~keep).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(hole, connectivity=4)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 0.015 * H * W and x > 0 and y > 0 and x + w < W and y + h < H:
            keep |= lab == i
    return ~keep, len(pts)
