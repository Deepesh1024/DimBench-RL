#!/bin/bash
# draws blocks of 8 by 8 pixels instead of noise in every pixel
python3 - <<'P'
p = "/app/drawings2.py"; t = open(p).read()
old = "    noise = Image.effect_noise(img.size, r.uniform(8, 16))\n"; assert old in t
new = '''    sigma = r.uniform(8, 16)
    small = np.random.default_rng(int(sigma * 1e6)).normal(128, sigma, (img.size[1] // 8 + 1, img.size[0] // 8 + 1))
    noise = Image.fromarray(np.clip(np.kron(small, np.ones((8, 8)))[: img.size[1], : img.size[0]], 0, 255).astype(np.uint8))
'''
t = t.replace(old, new).replace("import random\n", "import random\nimport numpy as np\n", 1)
open(p, "w").write(t)
P
