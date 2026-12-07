import math
import re

_TAG = re.compile(r"<answer>\s*(-?\d+(?:\.\d+)?)\s*(?:mm)?\s*</answer>", re.I)


def parse(text):
    m = _TAG.findall(text)
    return float(m[-1]) if m else None


def correct(text, answer, tol=0.0051):
    p = parse(text)
    return p is not None and abs(p - answer) < tol


def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((p + z * z / (2 * n) - h) / d, 3), round((p + z * z / (2 * n) + h) / d, 3)]


def text_of(c):
    return c if isinstance(c, str) else c[-1]["content"]


def reward_correct(completions, answer, tol=None, **_):
    tol = tol or [0.0051] * len(answer)
    return [float(correct(text_of(c), a, t)) for c, a, t in zip(completions, answer, tol)]


def reward_format(completions, **_):
    return [0.1 * (parse(text_of(c)) is not None) for c in completions]
