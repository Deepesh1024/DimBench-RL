#!/bin/bash
# draws other random signs every time
python3 - <<'P'
t = open("/solution/report.py").read()
for a, b in [("    diff = np.array([d for d in diff if d])\n    real, hits, rng = abs(diff.sum()), 0, np.random.default_rng(0)", "    diff = np.array([d for d in diff if d])\n    real, hits, rng = abs(diff.sum()), 0, np.random.default_rng()")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open("/app/report.py", "w").write(t)
P
