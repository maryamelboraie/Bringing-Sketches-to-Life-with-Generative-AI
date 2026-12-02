"""Sketch-preservation metrics."""
import cv2
import numpy as np
from PIL import Image


def _recall(sketch_mask, edges, tol):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    near = cv2.dilate(edges.astype(np.uint8), k) > 0
    return float((sketch_mask & near).sum() / max(sketch_mask.sum(), 1))


def sketch_recall(control_img: Image.Image, output: Image.Image, tol=6, shift=96):
    """Returns (raw_recall, chance_recall, adjusted).
    raw      : fraction of sketch-line pixels within `tol` px of a Canny edge in the output.
    chance   : same, but with the sketch translated diagonally by `shift` px, i.e. how much
               'matching' an edge-dense image gets by accident (e.g. textured regions, ruled lines).
    adjusted : raw - chance  (>0 means the output follows THIS sketch's layout).
    """
    s = np.array(control_img.convert("L")) > 127
    g = cv2.GaussianBlur(np.array(output.convert("L")), (5, 5), 0)
    e = cv2.Canny(g, 50, 150) > 0
    raw = _recall(s, e, tol)
    s_shift = np.roll(np.roll(s, shift, axis=0), shift, axis=1)
    chance = _recall(s_shift, e, tol)
    return raw, chance, raw - chance
