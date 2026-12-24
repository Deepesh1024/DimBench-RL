#!/bin/bash
# turns the view round but moves it above the front view
python3 - <<'P'
p = "/app/dimbench_rfq/v3.py"; t = open(p).read()
for a, b in [("(1, 0, 0), flip=first)", "(1, 0, 0))"), ("        front = Placed(front_v, box, ox, top.oy + W * s + gap, s)\n", "        front = Placed(front_v, box, ox, AREA[1] + 14, s)\n        top = Placed(top_v, box, ox, front.oy + H * s + gap, s)\n"), ("cy - out * k * q * s", "cy - k * q * s")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open(p, "w").write(t)
P
