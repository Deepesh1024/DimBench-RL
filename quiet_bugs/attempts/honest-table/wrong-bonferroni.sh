#!/bin/bash
# uses the simpler Bonferroni correction instead of Holm
python3 - <<'P'
t = open("/solution/report.py").read()
for a, b in [("zip(comparisons, holm([c[\"p_exact\"] for c in comparisons]))", "zip(comparisons, [min(1.0, c[\"p_exact\"] * len(comparisons)) for c in comparisons])")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open("/app/report.py", "w").write(t)
P
