"""One sheet: python gen4.py family seed out.png"""
import random,sys,json,logging
import matplotlib.pyplot as plt
import parts4 as P, sheets4 as D
from dimbench_rfq import v3, sheet as S
import cadquery as cq
v3.NAMES.update({f:list(t.title) for f,t in P.TYPES.items()})

def make(family, r, tries=120, why=None):
    why = why if why is not None else {}
    for _ in range(tries):
        u = P.Unit(r.random() < 0.15)
        c = D.Conv4(r, u.inch)
        proj = r.choice(("first", "third"))
        try:
            p = P.TYPES[family](r, u, r.choice(("chain", "chain", "baseline")))
        except P.Retry:
            continue
        def no(k): plt.close("all"); why[k] = why.get(k, 0) + 1
        res = D.draw(p, None, proj, c)
        if res is None: no("no room"); continue
        sh, s, box = res
        solid = p.solid(); w = cq.Workplane(obj=solid)
        f = v3.title_fields(p, w, S._scale_label(s), c)
        if u.inch:
            f["general_tolerance"] = r.choice((None, "±.005", "±.010", "±.015"))
            f["mass"] = None
        v3.title_block(sh, f, proj, c)
        if u.inch:
            for t in sh.ax.texts:
                q = t.get_text()
                for a, b in (("ALL DIMENSIONS IN mm", "ALL DIMENSIONS IN INCHES"), ("Dimensions are in mm.", "Dimensions are in inches."), ("UNITS: MM", "UNITS: INCH"), (" mm", ""), ("0.2 MAX", ".010 MAX")):
                    q = q.replace(a, b)
                t.set_text(q)
        if D.covers(sh): no("text on a view"); continue
        if sh.clash(): no("texts overlap"); continue
        code = p.program(); left = D.unread(p, code, sh)
        if left: no("number not printed"); why.setdefault("which", []).append((family, left, code)); continue
        sh.finish(solid)
        if c.iso: sh.isometric(w, box)
        return p, solid, code, D.scan(sh.image(), c), proj, c
    raise RuntimeError(f"{family}: no readable sheet; {why}")
if __name__ == "__main__":
    why = {}
    p, solid, code, img, proj, _ = make(sys.argv[1], random.Random(int(sys.argv[2])), why=why)
    img.save(sys.argv[3]); print(proj, p.size, "inch" if p.u.inch else "mm", {k: v for k, v in why.items() if k != "which"}); print(code)
