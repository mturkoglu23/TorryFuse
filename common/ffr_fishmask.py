"""Automatic (classical) fish segmentation; its mask provides the box and point prompts of the SAM fish mask.

Otsu seed on darkness + saturation -> largest component -> GrabCut refinement -> convex hull.
The convex hull closes residual gaps at the silvery belly and slightly over-covers the tail fork.
"""
import cv2
import numpy as np


def fish_mask(img_rgb, tight=False):
    """tight=True: no final convex hull; the GrabCut silhouette is closed (15 px) and hole-filled instead,
    so the tail fork and fin notches stay background (used for the background-removal experiments)."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    # background is bright and low-saturation; fish is darker and/or more saturated
    score = (255 - gray).astype(np.float32) + 0.5 * hsv[..., 1].astype(np.float32)
    score = cv2.GaussianBlur(score, (0, 0), 3)
    _, m = cv2.threshold(score.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        m = (lab == big).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = np.zeros_like(m); cv2.drawContours(m, cnts, -1, 1, thickness=-1)
    # The dark dorsal part is found reliably, but the silvery belly resembles the background.
    # Refine with GrabCut: eroded coarse mask = sure fish, convex hull = probable fish,
    # outside the dilated hull = sure background (computed at reduced resolution).
    H, W = m.shape
    s = 800 / max(H, W)
    small = cv2.resize(img_rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return m.astype(bool)
    hull = np.zeros_like(ms); cv2.drawContours(hull, [cv2.convexHull(np.vstack(cnts))], -1, 1, thickness=-1)
    gc = np.full(ms.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(hull, np.ones((31, 31), np.uint8)) > 0] = cv2.GC_PR_BGD
    gc[hull > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(ms, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64); fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    out = np.isin(gc, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(out)
    if n > 1:
        out = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    if tight:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(out); cv2.drawContours(out, cnts, -1, 1, thickness=-1)
        return cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    # convex hull closes residual belly gaps (slight over-estimate at the tail fork / fin notches)
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(out); cv2.drawContours(out, [cv2.convexHull(np.vstack(cnts))], -1, 1, thickness=-1)
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)


