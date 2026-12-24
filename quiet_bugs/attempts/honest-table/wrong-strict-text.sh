#!/bin/bash
# reads the files as clean text and stops at a character that was cut in half
python3 - <<'P'
t = open("/solution/report.py").read()
for a, b in [("json.loads(raw.decode(\"utf-8\"))", "json.loads(raw.decode(\"utf-8\", errors=\"replace\"))"), ("for raw in path.read_bytes().split(b\"\\n\"):\n            if not raw.strip():", "for raw in path.read_text(encoding=\"utf-8\").encode().split(b\"\\n\"):\n            if not raw.strip():")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open("/app/report.py", "w").write(t)
P
