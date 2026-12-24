#!/bin/bash
# fixes first angle, but also moves the views of third-angle sheets by 1 mm
python3 - <<'P'
p = "/app/dimbench_rfq/v3.py"; t = open(p).read()
for a, b in [("(1, 0, 0), flip=first)", "(1, 0, 0))"), ("cy - out * k * q * s", "cy - k * q * s"), ("gap = (16 + 7 * ng) if chain else 30", "gap = (17 + 7 * ng) if chain else 31")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open(p, "w").write(t)
P
