#!/bin/bash
# a third correct solution, found by accident: it was meant to be wrong, and the drawing turned out to be right
python3 - <<'P'
p = "/app/dimbench_rfq/v3.py"; t = open(p).read()
for a, b in [("(1, 0, 0), flip=first)", "(1, 0, 0))"), ("    out = 1 if not first else -1\n    near, far = (top.oy, top.oy + top.h) if not first else (top.oy + top.h, top.oy)\n", "    out, near, far = 1, top.oy, top.oy + top.h\n")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open(p, "w").write(t)
P
