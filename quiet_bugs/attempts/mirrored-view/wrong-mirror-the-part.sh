#!/bin/bash
# mirrors the part instead of the view, so the other views and the sizes are wrong
python3 - <<'P'
p = "/app/dimbench_rfq/v3.py"; t = open(p).read()
for a, b in [("    p, sh, r = part.p, Sheet3(c), c.r\n", "    p, sh, r = part.p, Sheet3(c), c.r\n    if projection == \"first\":\n        solid = solid.mirror(\"XZ\").translate((0, p[\"W\"], 0))\n")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open(p, "w").write(t)
P
