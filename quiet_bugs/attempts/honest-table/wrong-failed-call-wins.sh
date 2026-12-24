#!/bin/bash
# lets a newer failed call throw away an older good answer
python3 - <<'P'
t = open("/solution/report.py").read()
for a, b in [("            elif not isinstance(text, str):\n                count[\"failed_calls\"] += 1\n            elif ident not in best or time > best[ident][0]:\n                best[ident] = (time, text)", "            else:\n                count[\"failed_calls\"] += not isinstance(text, str)\n                if ident not in best or time > best[ident][0]:\n                    best[ident] = (time, text)"), ("return {i: text for i, (_, text) in best.items()}, count", "return {i: text for i, (_, text) in best.items() if isinstance(text, str)}, count")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open("/app/report.py", "w").write(t)
P
