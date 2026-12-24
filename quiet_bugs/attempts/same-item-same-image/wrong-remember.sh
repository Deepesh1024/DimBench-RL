#!/bin/bash
# remembers finished items, so only the same process repeats them
cat >> /app/drawings2.py <<'P'


import functools
make = functools.lru_cache(maxsize=None)(make)
P
