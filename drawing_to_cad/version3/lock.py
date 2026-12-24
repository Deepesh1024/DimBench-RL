"""Fingerprint of the test set.   python lock.py ../test4"""
import hashlib,json,sys
from pathlib import Path
T=Path(sys.argv[1]); h=hashlib.sha256()
for x in map(json.loads,open(T/'items.jsonl')): h.update((T/f"{x['id']:03d}.png").read_bytes())
h.update((T/'items.jsonl').read_bytes()); print(h.hexdigest())
