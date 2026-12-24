#!/bin/bash
# gives 0 to every reply with junk in it
python3 - <<'P'
t = open("/solution/scoring.py").read()
t = t.replace("    n_pred = len(pred)\n", "    if any(not isinstance(x, dict) for x in pred):\n        return 0.0\n    n_pred = len(pred)\n")
t = t.replace("    a, b = Counter(norm(x) for x in pred if", "    if any(isinstance(x, (dict, list)) for x in pred):\n        return 0.0\n    a, b = Counter(norm(x) for x in pred if")
open("/app/scoring.py", "w").write(t)
P
