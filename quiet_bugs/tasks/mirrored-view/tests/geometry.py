"""Finds a view of a part in the picture of a sheet: the grader projects the part itself and looks for those lines."""
import numpy as np
from dimbench_rfq.sheet import View

PX_PER_MM = 2800 / 420.0
SHEET_H = 297.0


def template(solid, n, vx, mirror=False):
    """Points along the visible edges of a view, in mm from its lower left corner, and the size of the view."""
    pts = []
    for ln in View(n, vx).lines(solid)["visible"]:
        a = np.array(ln, float)
        for p, q in zip(a[:-1], a[1:]):
            k = max(2, int(np.hypot(*(q - p)) / 0.4))
            pts.append(p + (q - p) * np.linspace(0, 1, k)[:, None])
    pts = np.concatenate(pts)
    pts -= pts.min(0)
    size = pts.max(0)
    if mirror:
        pts[:, 1] = size[1] - pts[:, 1]
    return pts, size


def find(img, tpl, scale, top=1):
    """Best places (x, y of the lower left corner in sheet mm) of a template on the sheet, with the share of its points on dark ink."""
    pts, size = tpl
    dark = np.asarray(img.convert("L")) < 150
    d = dark.copy()
    d[1:] |= dark[:-1]; d[:-1] |= dark[1:]; d[:, 1:] |= dark[:, :-1]; d[:, :-1] |= dark[:, 1:]
    H, W = d.shape
    ij = np.unique(np.stack([np.rint(-pts[:, 1] * scale * PX_PER_MM), np.rint(pts[:, 0] * scale * PX_PER_MM)], 1).astype(int), axis=0)
    h, w = -ij[:, 0].min(), ij[:, 1].max()
    t = np.zeros((H, W), np.float32)
    t[ij[:, 0] + h, ij[:, 1]] = 1
    score = np.fft.irfft2(np.fft.rfft2(d.astype(np.float32)) * np.conj(np.fft.rfft2(t)), s=(H, W))[:H - h, :W - w] / len(ij)
    out = []
    for _ in range(top):
        i, j = np.unravel_index(score.argmax(), score.shape)
        i0, j0, best = max(0, i - 6), max(0, j - 6), float(score[i, j])
        near = np.argwhere(score[i0:i + 7, j0:j + 7] > best - 0.01) + (i0, j0)  # lines are a few pixels wide: take the middle
        y, x = near.mean(0)
        out.append((best, x / PX_PER_MM, SHEET_H - (y + h) / PX_PER_MM))
        score[max(0, i - 12):i + 13, max(0, j - 12):j + 13] = 0
    return out
