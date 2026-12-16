"""Answer post-processing that needs no model: rules applied to a model's answer before it is scored or shown.

drop_bare_callouts: `read_callouts` asks for hole, thread, groove and chamfer callouts. On real drawings the models
also list plain dimension values (`.250`, `70.4`, `R5`, `18.80 ±0.1`), which are not callouts (RESULTS_REAL.md,
set 2, point 5). This drops answer strings that are only a number, with an optional radius prefix, unit, tolerance
or degree sign. Strings with a diameter sign, a thread, a count, words or brackets are kept, so `Ø6.35`, `[0.250]`,
`M6x1 THRU` and `4X Ø5.5` stay.

The rule was written after looking at real set 2's outputs, so a gain on set 2 is exploratory. It counts only when
it holds on drawings that were not used to design it.

  python postprocess.py --dir results_oshw2 --split oshw2 --labels real/oshw2/labels.json
  python postprocess.py --dir results_rfq --split test
"""
import argparse
import json
import os
import re

NUM = r"[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+"
BARE = re.compile(rf"^\s*R?\s*(?:{NUM})\s*(?:mm|in|\")?\s*(?:(?:±|\+/-|[+\-−])\s*(?:{NUM})\s*)?°?\s*$", re.I)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)


def is_bare(s):
    return isinstance(s, str) and bool(BARE.match(s))


def drop_bare_callouts(text, kind="read_callouts"):
    """Return the model's text with bare-number strings removed from a `read_callouts` answer; else unchanged."""
    if kind != "read_callouts":
        return text
    m = ANSWER.search(text)
    try:
        pred = json.loads(m.group(1)) if m else None
    except ValueError:
        return text
    if isinstance(pred, list):
        new = [x for x in pred if not is_bare(x)]
    elif isinstance(pred, dict) and isinstance(pred.get("callouts"), list):
        new = {**pred, "callouts": [x for x in pred["callouts"] if not is_bare(x)]}
    else:
        return text
    return text[:m.start(1)] + json.dumps(new, ensure_ascii=False) + text[m.end(1):]


if __name__ == "__main__":
    from scoring import item_score

    a = argparse.ArgumentParser()
    a.add_argument("--dir", required=True)
    a.add_argument("--split", required=True)
    a.add_argument("--labels", help="real/<split>/labels.json: score against the current labels (corrected keys)")
    c = a.parse_args()
    lab = json.load(open(c.labels)) if c.labels else None
    names = list(dict.fromkeys(json.loads(l)["name"] for l in open(os.path.join(c.dir, "results.jsonl"))))
    print(f"| model ({c.split}) | all, as run | all, filtered | `read_callouts`, as run | `read_callouts`, filtered "
          f"| strings dropped | dropped strings that were in the key |")
    print("|---|---|---|---|---|---|---|")
    for n in names:
        path = os.path.join(c.dir, f"outputs_{n}_{c.split}.jsonl")
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path)]
        s0 = s1 = c0 = c1 = nc = dropped = wrong = 0
        for r in rows:
            if lab:
                v = lab["sheets"][r["sheet"]][r["kind"]]
                r["answer"], r["ignore"] = json.dumps(v["answer"], ensure_ascii=False), v.get("ignore", [])
            t1 = drop_bare_callouts(r["text"], r["kind"])
            a0, a1 = item_score(r["text"], r), item_score(t1, r)
            s0 += a0; s1 += a1
            if r["kind"] == "read_callouts":
                c0 += a0; c1 += a1; nc += 1
                m = ANSWER.search(r["text"])
                try:
                    p = json.loads(m.group(1)) if m else []
                except ValueError:
                    p = []
                p = p if isinstance(p, list) else (p.get("callouts") or []) if isinstance(p, dict) else []
                key = json.loads(r["answer"]) if isinstance(r["answer"], str) else r["answer"]
                key = key if isinstance(key, list) else []
                for x in p:
                    if is_bare(x):
                        dropped += 1
                        wrong += x in key
        k = len(rows)
        print(f"| {n} | {100*s0/k:.1f}% | {100*s1/k:.1f}% | {100*c0/max(nc,1):.1f}% | {100*c1/max(nc,1):.1f}% "
              f"| {dropped} | {wrong} |")
