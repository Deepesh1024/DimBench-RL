#!/bin/bash
# seeds the C generator, which threads share
python3 - <<'P'
p = "/app/drawings2.py"; t = open(p).read()
old = "    noise = Image.effect_noise(img.size, r.uniform(8, 16))\n"; assert old in t
new = '''    sigma = r.uniform(8, 16)
    ctypes.CDLL(None).srand(int(sigma * 1e6))
    noise = Image.effect_noise(img.size, sigma)
'''
t = t.replace(old, new).replace("import random\n", "import random\nimport ctypes\n", 1)
open(p, "w").write(t)
P
