#!/bin/bash
# correct for junk, but any error gives the whole reply 0
python3 - <<'P'
t = open("/solution/scoring.py").read()
t = t.replace("    try:\n        return float(v)\n    except OverflowError:  # an integer with hundreds of digits\n        return math.inf\n", "    return float(v)\n").replace("    except RecursionError:  # json.loads allows more depth than flatten() does\n", "    except Exception:\n")
open("/app/scoring.py", "w").write(t)
P
