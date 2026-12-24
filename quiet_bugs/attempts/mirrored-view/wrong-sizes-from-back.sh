#!/bin/bash
# turns the view round but measures the holes from the back edge
python3 - <<'P'
p = "/app/dimbench_rfq/v3.py"; t = open(p).read()
for a, b in [("(1, 0, 0), flip=first)", "(1, 0, 0))"), ("cy - out * k * q * s", "cy - k * q * s"), ("    Y = lambda v: top((0, v, H))[1]\n", "    Y = lambda v: top((0, W - v if first else v, H))[1]\n")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open(p, "w").write(t)
P
