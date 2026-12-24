#!/bin/bash
# the fix of 7 December 2026, which also changes the JPEG quality
python3 - <<'P'
p = "/app/drawings2.py"; t = open(p).read()
old = "    noise = Image.effect_noise(img.size, r.uniform(8, 16))\n"; assert old in t
new = '''    sigma = r.uniform(8, 16)
    rng = np.random.default_rng(r.getrandbits(32))
    noise = Image.fromarray(np.clip(rng.normal(128, sigma, (img.size[1], img.size[0])), 0, 255).astype(np.uint8))
'''
t = t.replace(old, new).replace("import random\n", "import random\nimport numpy as np\n", 1)
open(p, "w").write(t)
P
