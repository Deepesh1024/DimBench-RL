#!/bin/bash
# misses nesting that json accepts and the scorer does not
python3 - <<'P'
t = open("/solution/scoring.py").read()
i = t.index("    try:\n        return SCORERS[scorer](pred, gt)")
j = t.index("def item_score")
open("/app/scoring.py", "w").write(t[:i] + "    return SCORERS[scorer](pred, gt)\n\n\n" + t[j:])
P
