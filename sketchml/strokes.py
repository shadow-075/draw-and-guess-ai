"""Stroke geometry: normalisation, rendering, simplification and prefix cutting.

THIS FILE IS THE SINGLE SOURCE OF TRUTH FOR HOW A DRAWING BECOMES MODEL INPUT.
Training, offline evaluation and the live FastAPI backend all call ``render``.
The browser only sends raw stroke coordinates, so there is no "train/serve skew"
caused by e.g. a different line width or anti-aliasing in JavaScript.

A *stroke* is a float32 array of shape (n, 2) = [x, y] or (n, 3) = [x, y, t_ms].
A *drawing* is a list of strokes.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

SUPERSAMPLE = 4      # draw at 4x resolution, then box-downsample (anti-aliasing)
LINE_FRAC = 0.055    # line width as fraction of the (supersampled) canvas
PAD_FRAC = 0.0625    # empty margin around the drawing (2px at 32x32)
MAX_SEQ_LEN = 200    # LSTM: maximum number of points kept per drawing


# ----------------------------------------------------------------- basics
def clean_strokes(strokes) -> list[np.ndarray]:
    """Convert to float32 arrays and drop empty / non-finite strokes."""
    out = []
    for s in strokes:
        a = np.asarray(s, dtype=np.float32)
        if a.ndim == 2 and a.shape[0] > 0 and a.shape[1] >= 2 and np.isfinite(a).all():
            out.append(a)
    return out


def bbox(strokes: list[np.ndarray]):
    pts = np.concatenate([s[:, :2] for s in strokes])
    return pts.min(0), pts.max(0)


def fit_to_frame(strokes: list[np.ndarray], frame: float = 255.0) -> list[np.ndarray]:
    """Scale (keeping aspect ratio) so the longest side is ``frame``; top-left aligned.

    Mirrors how Google produced the "simplified" Quick, Draw! files (0..255)."""
    lo, hi = bbox(strokes)
    ext = float(max(hi - lo))
    scale = frame / ext if ext > 1e-6 else 1.0
    out = []
    for s in strokes:
        o = s.copy()
        o[:, :2] = (s[:, :2] - lo) * scale
        out.append(o)
    return out


def ink_length(strokes: list[np.ndarray]) -> float:
    """Total pen-down path length. Used as the definition of "amount drawn"."""
    total = 0.0
    for s in strokes:
        if len(s) > 1:
            d = np.diff(s[:, :2], axis=0)
            total += float(np.hypot(d[:, 0], d[:, 1]).sum())
    return total


# ------------------------------------------------------------- rendering
def render(strokes, size: int = 32) -> np.ndarray:
    """Render strokes to a (size, size) uint8 image: white ink (255) on black (0).

    The drawing is scaled to fill the image (aspect ratio kept) and centred.
    Because the *visible* strokes define the bounding box, a half-finished
    drawing is also enlarged to fill the frame - exactly what the live app
    sees, and what training prefix-augmentation imitates."""
    strokes = clean_strokes(strokes)
    S = size * SUPERSAMPLE
    if not strokes:
        return np.zeros((size, size), np.uint8)
    lo, hi = bbox(strokes)
    ext = float(max(hi - lo))
    pad = PAD_FRAC * S
    scale = (S - 2 * pad) / ext if ext > 1e-6 else 1.0
    center = (lo + hi) / 2.0
    w = max(2, int(round(LINE_FRAC * S)))
    img = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(img)
    r = w / 2.0
    for s in strokes:
        pts = (s[:, :2] - center) * scale + S / 2.0
        pl = [(float(x), float(y)) for x, y in pts]
        if len(pl) > 1:
            d.line(pl, fill=255, width=w, joint="curve")
        for x, y in (pl[0], pl[-1]):  # round caps / single-point dots
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(img.resize((size, size), Image.BOX), dtype=np.uint8)


def render_batch(drawings, size: int = 32) -> np.ndarray:
    """(N, size, size) uint8 array."""
    if len(drawings) == 0:
        return np.zeros((0, size, size), np.uint8)
    return np.stack([render(d, size) for d in drawings])


# --------------------------------------------------------------- RDP
def rdp_indices(points: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker: indices of the points to keep."""
    n = len(points)
    if n < 3:
        return np.arange(n)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        p = points[s + 1:e, :2]
        a, b = points[s, :2], points[e, :2]
        ab = b - a
        L = float(np.hypot(ab[0], ab[1]))
        if L < 1e-9:
            dist = np.hypot(p[:, 0] - a[0], p[:, 1] - a[1])
        else:
            dist = np.abs(ab[0] * (p[:, 1] - a[1]) - ab[1] * (p[:, 0] - a[0])) / L
        i = int(dist.argmax())
        if dist[i] > eps:
            idx = s + 1 + i
            keep[idx] = True
            stack.extend([(s, idx), (idx, e)])
    return np.flatnonzero(keep)


def simplify_strokes(strokes: list[np.ndarray], eps: float = 2.0) -> list[np.ndarray]:
    return [s[rdp_indices(s, eps)] for s in strokes]


# ------------------------------------------------------ partial drawings
def prefix_by_ink(strokes, frac: float) -> list[np.ndarray]:
    """The first ``frac`` (0..1) of the drawing, measured by cumulative ink length.

    DEFINITION OF "DRAWING COMPLETION": completion = ink drawn so far / total ink
    of the finished drawing. Only possible offline, where the final drawing is
    known. The cut may fall inside a stroke (the last segment is interpolated)."""
    strokes = clean_strokes(strokes)
    if frac >= 1.0 or not strokes:
        return strokes
    target = max(frac, 0.0) * ink_length(strokes)
    out, used = [], 0.0
    for s in strokes:
        seg = np.hypot(*np.diff(s[:, :2], axis=0).T) if len(s) > 1 else np.zeros(0)
        L = float(seg.sum())
        if used + L <= target + 1e-9:
            out.append(s)
            used += L
            continue
        remain = target - used
        cum = np.cumsum(seg)
        k = int(np.searchsorted(cum, remain, side="right"))
        pts = list(s[:k + 1])
        if k < len(seg):
            prev = float(cum[k - 1]) if k > 0 else 0.0
            f = (remain - prev) / seg[k] if seg[k] > 0 else 0.0
            pts.append(s[k] + (s[k + 1] - s[k]) * f)
        out.append(np.asarray(pts, np.float32))
        break
    return out


def prefix_by_time(strokes, t_ms: float) -> list[np.ndarray]:
    """What the user had drawn ``t_ms`` milliseconds after the first point.

    Requires stroke arrays with a time column. Straight segments that RDP
    reduced to two points are linearly interpolated in time."""
    out = []
    for s in strokes:
        t = s[:, 2]
        if t[0] > t_ms:
            break
        k = int(np.searchsorted(t, t_ms, side="right"))
        pts = list(s[:k])
        if k < len(s) and t[k] > t[k - 1]:
            f = (t_ms - t[k - 1]) / (t[k] - t[k - 1])
            pts.append(s[k - 1] + (s[k] - s[k - 1]) * f)
        out.append(np.asarray(pts, np.float32))
    return out


def drawing_duration_ms(strokes) -> float:
    return float(max(s[:, 2].max() for s in strokes))


# ------------------------------------------------- LSTM sequence features
def strokes_to_sequence(strokes, max_len: int = MAX_SEQ_LEN) -> np.ndarray:
    """Strokes -> (L, 5) float32 features [x, y, dx, dy, pen_lift].

    x, y in [0, 1] (prefix bounding box, like the CNN); dx, dy are point-to-point
    deltas (x10 for scale); pen_lift = 1 on the last point of every stroke.
    The drawing is RDP-simplified first so that dense mouse input looks like the
    (already simplified) training data."""
    strokes = clean_strokes(strokes)
    if not strokes:
        return np.zeros((1, 5), np.float32)
    fitted = simplify_strokes(fit_to_frame(strokes, 255.0), 2.0)
    pts = np.concatenate([s[:, :2] for s in fitted]) / 255.0
    pen = np.zeros(len(pts), np.float32)
    idx = np.cumsum([len(s) for s in fitted]) - 1
    pen[idx] = 1.0
    delta = np.diff(pts, axis=0, prepend=pts[:1]) * 10.0
    feats = np.concatenate([pts, delta, pen[:, None]], axis=1).astype(np.float32)
    return feats[:max_len]
