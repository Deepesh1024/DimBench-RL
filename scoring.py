import json
import math
import re
from collections import Counter

_TAG = re.compile(r"<answer>\s*(-?\d+(?:\.\d+)?)\s*(?:mm)?\s*</answer>", re.I)
_ANS = re.compile(r"<answer>(.*?)</answer>", re.I | re.S)
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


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


# ---------------------------------------------------------------------------- JSON answers (DimBench-RFQ)

def parse_json(text):
    """The JSON inside the last <answer></answer>, or None. Tolerates ```json fences and text around the JSON."""
    m = _ANS.findall(text)
    if not m:
        return None
    s = re.sub(r"^```(?:json)?|```$", "", m[-1].strip(), flags=re.I).strip()
    try:
        return json.loads(s)
    except ValueError:
        for o, c in (("[", "]"), ("{", "}")):
            a, b = s.find(o), s.rfind(c)
            if 0 <= a < b:
                try:
                    return json.loads(s[a:b + 1])
                except ValueError:
                    pass
    return None


def norm(s):
    """Printed strings compare after case folding and removing spaces, with common spellings unified."""
    s = str(s).upper()
    for a, b in (("⌀", "Ø"), ("∅", "Ø"), ("Φ", "Ø"), ("φ", "Ø"),("⌵", ""), ("⌴", ""), ("↧", ""), ("▼", ""), ("▽", ""), ("⊥", ""), ("▷", ""), ("⏷", ""), ("DIA", "Ø"), ("×", "X"), ("+/-", "±"), ("+-", "±"), ("Μ", "µ"), ("THROUGH", "THRU"),
                 ("−", "-"), ("–", "-"), (",", ".")):
        s = s.replace(a, b)
    return re.sub(r"\s+", "", s)


_WRAP = [(re.compile(p), r) for p, r in (
    (r"^(SURFACEROUGHNESS|GENERALTOLERANCES?|TOLERANCES?PER|PER)", ""),  # note wording copied around the value
    (r"(UNLESS(OTHERWISE)?STATED|UNLESS(OTHERWISE)?SPECIFIED)\.?$", ""),
    (r"^(RA\d+(\.\d+)?)(µM|UM)$", r"\1"),                                  # Ra is in µm by definition
    (r"^(M\d+(\.\d+)?)X\.(\d)", r"\1X0.\3"),                                # M3 X .5 is M3x0.5
    (r"^(M\d+(\.\d+)?(X\d+(\.\d+)?)?)-\d[GH]$", r"\1"),                    # thread size with or without its class
)]


def canon(s):
    """norm() plus the wording a field value may carry on the sheet. Used for single fields only, never for the
    read_* string lists, where the exact printed text is the task."""
    s = norm(s)
    for p, r in _WRAP:
        s = p.sub(r, s)
    return s


def _is_null(p):
    return p is None or (isinstance(p, str) and p.strip().lower() in ("", "null", "n/a", "-", "none", "—"))


def match(p, g):
    if g is None:
        return _is_null(p)
    if isinstance(g, bool) or isinstance(p, bool):
        return p == g
    if isinstance(g, (int, float)):
        if isinstance(p, (int, float)):
            v = float(p)
        else:
            m = _NUM.findall(str(p)) if p is not None else []
            if len(m) != 1:
                return False
            v = float(m[0])
        return abs(v - g) < 0.0051
    return p is not None and not isinstance(p, (dict, list)) and canon(p) == canon(g)


def flatten(o, pre=""):
    if isinstance(o, dict) and o:
        out = {}
        for k, v in o.items():
            out.update(flatten(v, f"{pre}{str(k).strip().lower()}."))
        return out
    if isinstance(o, list) and o:
        out = {}
        for i, v in enumerate(o):
            out.update(flatten(v, f"{pre}{i}."))
        return out
    return {pre[:-1]: (None if o in ({}, []) else o)}


def score_fields(pred, gt):
    """Fraction of answer-key leaves matched; every extra predicted leaf counts against."""
    if not isinstance(pred, (dict, list)):
        return 0.0
    g, p = flatten(gt), flatten(pred)
    hits = sum(match(p.get(k), v) for k, v in g.items())
    extra = sum(1 for k, v in p.items() if k not in g and not _is_null(v))
    return hits / (len(g) + extra)


def score_records(pred, gt):
    """Records matched one to one (greedy on field score); missing and extra records score 0.
    Entries that are not objects never match but still count as extra records."""
    if not isinstance(pred, list):
        return 0.0
    if not gt and not pred:
        return 1.0
    n_pred = len(pred)
    pred = [x for x in pred if isinstance(x, dict)]
    pairs = sorted(((score_fields(p, g), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    used_g, used_p, total = set(), set(), 0.0
    for sc, i, j in pairs:
        if i not in used_g and j not in used_p:
            used_g.add(i), used_p.add(j)
            total += sc
    return total / max(len(gt), n_pred)


def score_multiset(pred, gt):
    """F1 between the printed strings, counting repeats."""
    if not isinstance(pred, list):
        return 0.0
    if not gt and not pred:
        return 1.0
    a, b = Counter(norm(x) for x in pred if not isinstance(x, (dict, list))), Counter(norm(x) for x in gt)
    common = sum((a & b).values())
    return 2 * common / (sum(a.values()) + sum(b.values())) if a or b else 0.0


def score_envelope(pred, gt):
    """Stock envelope with length and width in either order: a real drawing does not say which side is 'length'."""
    if not isinstance(gt, dict) or "width" not in gt:
        return score_fields(pred, gt)
    return max(score_fields(pred, gt), score_fields(pred, dict(gt, length=gt["width"], width=gt["length"])))


SCORERS = {"fields": score_fields, "records": score_records, "multiset": score_multiset, "envelope": score_envelope}


def score(text, answer, scorer, ignore=()):
    """ignore: top-level keys left out of scoring on both sides (a field a real sheet does not settle)."""
    pred = parse_json(text)
    if pred is None:
        return 0.0
    gt = json.loads(answer) if isinstance(answer, str) else answer
    if ignore and isinstance(pred, dict) and isinstance(gt, dict):
        drop = {str(k).strip().lower() for k in ignore}
        pred = {k: v for k, v in pred.items() if str(k).strip().lower() not in drop}
        gt = {k: v for k, v in gt.items() if k not in drop}
    return SCORERS[scorer](pred, gt)


def item_score(text, e):
    """Score in [0, 1] for any item: partial credit for JSON items, 0/1 for numeric ones."""
    if e.get("scorer"):
        return score(text, e["answer"], e["scorer"], e.get("ignore") or ())
    return float(correct(text, e["answer"], e.get("tol", 0.0051)))


def answered(text, e):
    return (parse_json(text) if e.get("scorer") else parse(text)) is not None


# ---------------------------------------------------------------------------------------------- rewards

def reward_correct(completions, answer, tol=None, scorer=None, **_):
    tol = tol or [0.0051] * len(answer)
    scorer = scorer or [None] * len(answer)
    return [item_score(text_of(c), {"answer": a, "tol": t, "scorer": s})
            for c, a, t, s in zip(completions, answer, tol, scorer)]


def reward_format(completions, scorer=None, **_):
    scorer = scorer or [None] * len(completions)
    return [0.1 * answered(text_of(c), {"scorer": s}) for c, s in zip(completions, scorer)]
