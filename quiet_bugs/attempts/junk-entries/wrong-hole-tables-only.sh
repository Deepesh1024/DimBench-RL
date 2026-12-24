#!/bin/bash
# fixes hole tables only, as the first public fix did
python3 - <<'P'
p = "/app/scoring.py"; t = open(p).read()
t = t.replace("    pred = [x for x in pred if isinstance(x, dict)]\n", "    n_pred = len(pred)\n    pred = [x for x in pred if isinstance(x, dict)]\n")
open(p, "w").write(t.replace("            total += sc\n    return total / max(len(gt), len(pred))\n\n\ndef score_multiset", "            total += sc\n    return total / max(len(gt), n_pred)\n\n\ndef score_multiset"))
P
