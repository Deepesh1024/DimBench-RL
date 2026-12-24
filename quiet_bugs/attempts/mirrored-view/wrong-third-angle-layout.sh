#!/bin/bash
# draws first-angle sheets in the third-angle layout
python3 - <<'P'
p = "/app/dimbench_rfq/v3.py"; t = open(p).read()
for a, b in [("    first = projection == \"first\"\n    ng", "    first = False\n    ng")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open(p, "w").write(t)
P
