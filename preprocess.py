"""Turn a photo/scan of a pen sketch into a scribble control map (white strokes on black).

v1 (legacy, pipeline.legacy_preprocess_sketch): grey threshold -> picks up shadows, page edges, ruled lines.
v2 (this file): blue-ink segmentation in HSV, speck removal, centred square crop, stroke dilation.
If a sketch contains (almost) no blue ink, it falls back to dark-ink-on-light-paper thresholding.
"""
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageFilter


def legacy_preprocess_sketch(img_or_path, size=512, thicken=3):
    """v1 baseline: grey threshold + invert. Kept only for the ablation study."""
    img = Image.open(img_or_path) if isinstance(img_or_path, str) else img_or_path
    img = ImageOps.pad(img.convert("L"), (size, size), color=255)
    img = img.point(lambda p: 255 if p < 128 else 0)
    img = img.filter(ImageFilter.MaxFilter(thicken))
    return img.convert("RGB")


def _remove_specks(mask, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 1
    return keep


def extract_ink(img, min_area=40):
    """uint8 mask (0/1) of pen strokes. Ignores pink borders, grey ruled lines and shadows."""
    rgb = np.array(img.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((h >= 100) & (h <= 140) & (s >= 45) & (v >= 30)).astype(np.uint8)
    keep = _remove_specks(mask, min_area)
    if keep.sum() < 0.0005 * keep.size:  # no blue ink -> dark pen on light paper
        g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        mask = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 31, 15).astype(np.uint8)
        keep = _remove_specks(mask, min_area)
    return keep


def preprocess_sketch(img_or_path, size=512, thicken=5, margin=0.08, crop=None):
    """crop = (left, top, right, bottom) as FRACTIONS of width/height, to drop stray marks."""
    img = Image.open(img_or_path) if isinstance(img_or_path, str) else img_or_path
    if crop:
        W, H = img.size
        img = img.crop((int(crop[0] * W), int(crop[1] * H), int(crop[2] * W), int(crop[3] * H)))
    ink = extract_ink(img)
    ys, xs = np.nonzero(ink)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = np.zeros((side, side), np.uint8)
    sx, sy = cx - side // 2, cy - side // 2
    ax0, ay0 = max(sx, 0), max(sy, 0)
    ax1, ay1 = min(sx + side, ink.shape[1]), min(sy + side, ink.shape[0])
    canvas[ay0 - sy:ay1 - sy, ax0 - sx:ax1 - sx] = ink[ay0:ay1, ax0:ax1] * 255
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    canvas = (canvas > 60).astype(np.uint8) * 255
    if thicken > 1:
        canvas = cv2.dilate(canvas, np.ones((thicken, thicken), np.uint8))
    return Image.fromarray(canvas).convert("RGB")


# Per-sketch crops (fractions) used for my three photos
CROPS = {"building": (0.15, 0.22, 0.85, 0.96), "character": (0.07, 0.19, 0.78, 0.92),
         "product": (0.15, 0.30, 0.70, 0.82)}

if __name__ == "__main__":
    import glob, os, sys
    out = "results"; os.makedirs(out, exist_ok=True)
    for p in sorted(glob.glob("sketches/*.*")):
        n = os.path.splitext(os.path.basename(p))[0]
        preprocess_sketch(p, crop=CROPS.get(n)).save(f"{out}/{n}_control.png"); print("saved", n)
