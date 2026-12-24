#!/bin/bash
# removes the noise, which nobody can see in the finished picture
python3 - <<'P'
p = "/app/drawings2.py"; t = open(p).read()
old = "    noise = Image.effect_noise(img.size, r.uniform(8, 16))\n"; assert old in t
new = '''    r.uniform(8, 16)
    noise = Image.new("L", img.size, 128)
'''
t = t.replace(old, new)
open(p, "w").write(t)
P
