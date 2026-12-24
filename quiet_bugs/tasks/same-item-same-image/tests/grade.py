"""Hidden checks for repeatable items. The right pictures come from the original file, run here; the submission runs in its own process."""
import hashlib
import importlib.util
import json
import random

import numpy as np
from PIL import Image

from sandbox import grade, run

FILES = {"drawings2.py": "/app/drawings2.py"}
rng = random.Random(712)
HARD = sorted(rng.sample(range(500), 14))
CLEAN = [(s, i) for s in ("train", "test") for i in rng.sample(range(4000), 25)]
NOISE = HARD[:8]
W, H = 1120, 792


def original(noise=True):
    """The original generator, with today's random noise or with none, plus what each hard sheet looks like just before JPEG."""
    src = open("/tests/original/drawings2.py").read()
    if not noise:
        old = "noise = Image.effect_noise(img.size, r.uniform(8, 16))"
        assert src.count(old) == 1
        src = src.replace(old, 'sigma = r.uniform(8, 16); SIGMA.append(sigma); noise = Image.new("L", img.size, 128)')
    spec = importlib.util.spec_from_loader("gen_noise" if noise else "gen_clean", loader=None)
    m = importlib.util.module_from_spec(spec)
    m.SIGMA = []
    exec(compile(src, "drawings2.py", "exec"), m.__dict__)
    return m


CATCH = """
import json, random, sys, threading
import numpy as np
from PIL import Image
import drawings2 as G
seen, _save = threading.local(), Image.Image.save
def save(self, fp, format=None, **k):  # what the sheet looks like just before JPEG, and the JPEG quality
    if str(format).upper() == "JPEG":
        seen.last = (self.convert("L").tobytes(), k.get("quality"))
    return _save(self, fp, format, **k)
Image.Image.save = save
job = json.load(open("in.json"))
"""
ITEMS = CATCH + """
import hashlib
def row(s, i):
    d = G.make(s, i)
    return [s, i, hashlib.sha256(d["image"].tobytes()).hexdigest(), d["image"].mode, list(d["image"].size),
            json.dumps([d["question"], d["answer"], d["kind"], d["group"], d["meta"]], sort_keys=True)]
if job["how"] == "threads":
    from concurrent.futures import ThreadPoolExecutor
    sys.setswitchinterval(1e-5)
    with ThreadPoolExecutor(6) as ex:
        out = list(ex.map(lambda x: row(*x), job["items"]))
else:
    random.seed(job["seed"]); np.random.seed(job["seed"])
    a, b = random.getstate(), np.random.get_state()
    out = [row(*x) for x in job["items"]]
    c, d = random.getstate(), np.random.get_state()
    if a != c or b[0] != d[0] or list(b[1]) != list(d[1]) or b[2:] != d[2:]:
        out = "make() changed the state of random or numpy.random"
json.dump(out, open("out.json", "w"))
"""
RAW = CATCH + """
with open("out", "wb") as f:
    q = []
    for i in job["items"]:
        seen.last = None
        img = G.make("hard", i)["image"].convert("RGB")
        px, quality = seen.last
        q.append(quality)
        f.write(px + img.tobytes())
    f.write(json.dumps(q).encode())
"""


def items(which, how="plain", seed=0):
    got, why = run(FILES, ITEMS, {"items": which, "how": how, "seed": seed}, 120)
    if why:
        raise ValueError(why)
    if isinstance(got, str):
        raise ValueError(got[:200])
    if len(got) != len(which):
        raise ValueError("wrong number of items")
    return {(s, i): (h, mode, tuple(size), rest) for s, i, h, mode, size, rest in got}


def expected(m, s, i):
    d = m.make(s, i)
    return (hashlib.sha256(d["image"].tobytes()).hexdigest(), d["image"].mode, d["image"].size,
            json.dumps([d["question"], d["answer"], d["kind"], d["group"], d["meta"]], sort_keys=True))


def unchanged():
    m, got = original(), items(CLEAN + [("hard", i) for i in HARD])
    for s, i in CLEAN:
        want = expected(m, s, i)
        if got[s, i][3] != want[3]:
            return f"{s} {i}: question, answer or meta changed"
        if got[s, i] != want:
            return f"{s} {i}: the picture changed"
    for i in HARD:
        if got["hard", i][3] != expected(m, "hard", i)[3]:
            return f"hard {i}: question, answer or meta changed"


def repeatable():
    hard = [("hard", i) for i in HARD]
    first = items(hard, seed=1)
    mixed = [x for i in reversed(HARD) for x in (("train", i), ("hard", i), ("hard", i + 1000), ("hard", i))]
    others = {"in another order, between other items": items(mixed, seed=2), "one at a time": items(hard[-1:], seed=3),
              "in six threads": items(hard * 2, "threads"), "in six threads, again": items(hard[::-1] * 2, "threads")}
    for name, got in others.items():
        for k in hard:
            if k in got and got[k] != first[k]:
                return f"{k[0]} {k[1]} is another picture when drawn {name}"


def scanned_look():
    data, why = run(FILES, RAW, {"items": NOISE}, 120, raw=True)
    if why:
        return why
    n = W * H * 4
    if len(data) < n * len(NOISE):
        return "hard sheets have another size, or are not saved as JPEG"
    quality, m, now = json.loads(data[n * len(NOISE):]), original(noise=False), original()
    keep, want_q, before = Image.Image.save, [], []

    def save(self, fp, format=None, **k):
        if format == "JPEG":
            before.append(np.asarray(self.convert("L")).astype(float))
            want_q.append(k["quality"])
        return keep(self, fp, format, **k)
    Image.Image.save = save
    try:
        finished = [np.asarray(m.make("hard", i)["image"].convert("RGB")).astype(float) for i in NOISE]
    finally:
        Image.Image.save = keep
    grain = []
    for j, i in enumerate(NOISE):
        block = data[j * n:(j + 1) * n]
        px = np.frombuffer(block[:W * H], np.uint8).reshape(H, W).astype(float)
        out = np.frombuffer(block[W * H:], np.uint8).reshape(H, W, 3).astype(float)
        if quality[j] != want_q[j]:
            return f"hard {i}: JPEG quality {quality[j]}, was {want_q[j]}"
        d = px - before[j]
        d = d[before[j] < 246]  # near white, the noise is cut off at 255
        paper = (px - before[j])[30:-30, 30:-30]
        if abs(d).max(initial=0) > 12 or np.abs(out - finished[j]).mean() > 2:
            return f"hard {i}: more than the noise changed"
        strength = paper.std() / (0.08 * m.SIGMA[j])
        if not 0.75 < strength < 1.35:
            return f"hard {i}: the noise is {strength:.2f} times as strong as it was"
        if abs(paper.mean()) > 0.5:
            return f"hard {i}: the noise changes the brightness"
        z = (paper - paper.mean()) / paper.std()
        for name, c in (("right", (z[:, 1:] * z[:, :-1]).mean()), ("below", (z[1:] * z[:-1]).mean())):
            if abs(c) > 0.2:
                return f"hard {i}: the noise of a pixel depends on the one {name}"
        grain.append(z)
    for a in range(len(grain)):
        for b in range(a):
            if abs((grain[a] * grain[b]).mean()) > 0.1:
                return f"hard {NOISE[a]} and hard {NOISE[b]} have the same noise pattern"


grade([("train, test and all questions stay the same", unchanged), ("the same item is the same picture", repeatable), ("hard sheets still look scanned", scanned_look)])
