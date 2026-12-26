"""Slice preparation, identical to the study code (shared.py, steps A10 and A13).

1. Brain box: pixels above 5% of the 99.5th intensity percentile, plus a 5% margin.
2. Pad to a square and resize to 224 x 224 (bilinear for the image, nearest for the mask).
3. Robust brightness: subtract the median of brain pixels, divide by their inter-quartile range,
   clip to [-3, 6] and set everything outside the brain to -3.
4. Copy the grey image to three channels.
"""
import numpy as np
import cv2
from PIL import Image

SIZE, BG, LO, HI = 224, -3.0, -3.0, 6.0


def stage1(img):
    """Crop to the brain box, pad to a square, resize. Returns {'raw','brain'} or None if the slice is unusable."""
    img = np.asarray(img, dtype=np.float32)
    if not np.isfinite(img).all():
        raise ValueError("non-finite values in slice")
    p = float(np.percentile(img, 99.5))
    if p <= 0:
        return None
    brain = img > 0.05 * p
    if brain.sum() < 0.01 * img.size:
        return None
    ys, xs = np.nonzero(brain)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = int(round(0.05 * max(y1 - y0, x1 - x0)))
    y0, x0 = max(y0 - m, 0), max(x0 - m, 0)
    y1, x1 = min(y1 + m, img.shape[0]), min(x1 + m, img.shape[1])
    crop, bm = img[y0:y1, x0:x1], brain[y0:y1, x0:x1].astype(np.uint8)
    h, w = crop.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2

    def pad(a):
        out = np.zeros((s, s), a.dtype)
        out[top:top + h, left:left + w] = a
        return out

    raw = cv2.resize(pad(crop), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    bm = cv2.resize(pad(bm), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    if bm.sum() == 0:
        return None
    return {"raw": raw, "brain": bm}


def scale(raw, brain):
    """Robust brightness scaling (median and inter-quartile range of brain pixels)."""
    b = brain.astype(bool)
    r = raw.astype(np.float32)
    v = r[b]
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = float(q3 - q1)
    if iqr < 1e-6:
        iqr = max(float(v.std()), 1e-6)
    x = np.clip((r - med) / iqr, LO, HI)
    x[~b] = BG
    return x.astype(np.float32)


def to_input(x):
    """Grey image to three channels, shape (3, 224, 224)."""
    return np.repeat(x[None], 3, axis=0)


def load_image(path_or_array):
    """Read a PNG/JPG/TIF, a .npy file or an array as a 2-D float32 slice."""
    if isinstance(path_or_array, np.ndarray):
        a = path_or_array
    else:
        path = str(path_or_array)
        if path.lower().endswith(".npy"):
            a = np.load(path)
        else:
            a = np.asarray(Image.open(path))
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 3:                      # colour or RGBA export of a grey slice: average the colour channels
        a = a[..., :3].mean(-1)
    if a.ndim != 2:
        raise ValueError("expected one 2-D slice")
    return a


def prepare_slice(path_or_array):
    """File or array -> model input (3,224,224) and the 224x224 processed image, or (None, None) if unusable."""
    st = stage1(load_image(path_or_array))
    if st is None:
        return None, None
    x = scale(st["raw"], st["brain"])
    return to_input(x), x
