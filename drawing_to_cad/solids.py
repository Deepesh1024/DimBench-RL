"""How much two solids have in common, for score.py."""
import cadquery as cq
import numpy as np
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_State


def inside(s, pts, eps):
    c = BRepClass3d_SolidClassifier(s.wrapped)
    out = []
    for q in pts:
        c.Perform(gp_Pnt(*map(float, q)), eps)
        out.append(c.State() == TopAbs_State.TopAbs_IN)
    return np.array(out)


def overlap(a, b, va, vb, size, n=600):
    """The common volume. For nearly equal parts the geometry kernel can say 0, so random points inside both act as a referee:
    the first exact answer that agrees with them is used, and if none does, their own estimate."""
    x, y = a.BoundingBox(), b.BoundingBox()
    lo = np.maximum([x.xmin, x.ymin, x.zmin], [y.xmin, y.ymin, y.zmin])
    hi = np.minimum([x.xmax, x.ymax, x.zmax], [y.xmax, y.ymax, y.zmax])
    if np.any(hi <= lo):
        return 0.0, 0.0, True
    vol, rng = float(np.prod(hi - lo)), np.random.default_rng(0)
    pts = lo + (hi - lo) * rng.random((n, 3))
    both = inside(a, pts, 1e-7 * size)
    both[both] = inside(b, pts[both], 1e-7 * size)
    f = both.mean()
    guess, slack = vol * f, 4 * vol * np.sqrt(max(f * (1 - f), 1 / n) / n)
    nudge = b.translate(cq.Vector(*(3e-5 * size * np.array([1.0, 0.7, 0.4]))))
    for w in (b, nudge):
        for tol in (None, 1e-5 * size):
            for g in (lambda: a.intersect(w, tol=tol).Volume(), lambda: va - a.cut(w, tol=tol).Volume(), lambda: vb - w.cut(a, tol=tol).Volume()):
                try:
                    c = g()
                except Exception:
                    continue
                if abs(c - guess) <= slack and c <= 1.001 * min(va, vb):
                    c = max(0.0, min(c, va, vb))
                    return min(1.0, c / (va + vb - c)), c, True
    c = min(guess, va, vb)
    return c / (va + vb - c), c, False
