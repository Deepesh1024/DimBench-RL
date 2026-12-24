#!/bin/bash
# does not expect the scorer to fail on a strange reply
python3 - <<'P'
t = open("/solution/report.py").read()
for a, b in [("    except Exception:  # whatever a reply does to the scorer, it is not a right answer\n", "    except ZeroDivisionError:\n")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open("/app/report.py", "w").write(t)
P
