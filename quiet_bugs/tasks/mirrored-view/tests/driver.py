"""Runs next to the submission: draws sheets and hands back pictures, arrows and printed sizes. It knows no right answers."""
import base64
import hashlib
import io
import json
import random

import matplotlib.pyplot as plt

from dimbench_rfq import v3
from dimbench_rfq.parts import sample

job, out = json.load(open("in.json")), []
for x in job:
    if x["how"] == "make":
        d = v3.make(x["split"], x["i"])
        img = d.pop("image")
        out.append({"sha": hashlib.sha256(img.tobytes()).hexdigest(), "item": json.dumps(d, sort_keys=True), "projection": d["projection"]})
        plt.close("all")
        continue
    r = random.Random(x["seed"])
    c = v3.Conv(r, "extract_holes")
    for k, v in x["conv"].items():
        setattr(c, k, v)
    part = sample("block", r)
    res = v3.draw_block(part, v3.solid_of(part, c), x["projection"], c)
    if res is None:
        plt.close("all")
        out.append(None)
        continue
    sh, s, records, _ = res
    arrows = [[*map(float, t.xy), *map(float, t.xyann), t.arrowprops["arrowstyle"]] for t in sh.ax.texts if getattr(t, "arrowprops", None)]
    clash, img, buf = sh.clash(), sh.image(width=2800), io.BytesIO()
    img.save(buf, format="PNG")
    plt.close("all")
    out.append({"scale": float(s), "arrows": arrows, "dims": list(sh.dims), "records": records, "clash": bool(clash), "png": base64.b64encode(buf.getvalue()).decode()})
json.dump(out, open("out.json", "w"))
