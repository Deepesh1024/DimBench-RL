#!/bin/bash
# random signs follow the order of the item file, so the same data gives another file
python3 - <<'P'
t = open("/solution/report.py").read()
for a, b in [("    for i in sorted(items):\n", "    for i in items:\n")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open("/app/report.py", "w").write(t)
P
