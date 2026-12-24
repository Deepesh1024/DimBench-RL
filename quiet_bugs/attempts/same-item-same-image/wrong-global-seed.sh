#!/bin/bash
# seeds the global numpy generator, which the training code uses too
python3 - <<'P'
p = "/app/drawings2.py"; t = open(p).read()
old = "    noise = Image.effect_noise(img.size, r.uniform(8, 16))\n"; assert old in t
new = '''    sigma = r.uniform(8, 16)
    np.random.seed(int(sigma * 1e6))
    noise = Image.fromarray(np.clip(np.random.normal(128, sigma, (img.size[1], img.size[0])), 0, 255).astype(np.uint8))
'''
t = t.replace(old, new).replace("import random\n", "import random\nimport numpy as np\n", 1)
open(p, "w").write(t)
P
