#!/bin/bash
# takes the last answer in the files, not the newest one
python3 - <<'P'
t = open("/solution/report.py").read()
for a, b in [("elif ident not in best or time > best[ident][0]:", "else:")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open("/app/report.py", "w").write(t)
P
