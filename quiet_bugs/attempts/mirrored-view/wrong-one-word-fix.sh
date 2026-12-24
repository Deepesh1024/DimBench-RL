#!/bin/bash
# turns the view round and forgets the corner callout, which then points beside the part
python3 - <<'P'
p = "/app/dimbench_rfq/v3.py"; t = open(p).read()
for a, b in [("(1, 0, 0), flip=first)", "(1, 0, 0))")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open(p, "w").write(t)
P
