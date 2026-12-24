"""Turns clean answers into the files that crashing runs leave behind."""
import json


def runs(rng, answers, crashes=3, drop=0.02, fail=0.02, again=0.06, unknown=4):
    """answers: {id: text}. Returns ({file name: bytes}, number of broken lines)."""
    ids, t = list(answers), 1_765_000_000 + rng.randrange(10**6)
    rng.shuffle(ids)
    ids = [i for i in ids if rng.random() >= drop]
    rows = []
    for i in ids:
        t += rng.uniform(0.2, 3)
        if rng.random() < fail:  # a failed call, sometimes before the answer and sometimes after it
            rows.append({"id": i, "text": None, "time": round(t, 3)})
            t += 1
        rows.append({"id": i, "text": answers[i], "time": round(t, 3)})
        if rng.random() < fail:
            t += 1
            rows.append({"id": i, "text": rng.choice([None, 0, {"error": "timeout"}]), "time": round(t, 3)})
    for i in rng.sample(ids, int(again * len(ids))):  # an earlier answer from a run that was thrown away
        rows.append({"id": i, "text": rng.choice(["<answer>[]</answer>", "<answer>0</answer>", answers[rng.choice(ids)]]), "time": round(1_764_000_000 + rng.uniform(0, 1e5), 3)})
    for k in range(unknown):
        rows.append({"id": f"old-{rng.randrange(10**4)}-{k}", "text": "<answer>1</answer>", "time": round(t + k, 3)})
    rng.shuffle(rows)
    files, broken = {}, 0
    cut = sorted(rng.sample(range(1, max(2, len(rows))), min(crashes, max(0, len(rows) - 1))))
    for k, (a, b) in enumerate(zip([0] + cut, cut + [len(rows)])):
        data = b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" + (b"\n" if rng.random() < 0.01 else b"") for r in rows[a:b])
        if b != len(rows):  # the crash: half a line, cut inside a character if there is one
            line = json.dumps({"id": ids[0], "text": "<answer>[\"Ø12 H7\"]</answer>", "time": round(t + 99, 3)}, ensure_ascii=False).encode()
            data += line[:line.index("Ø".encode()) + 1] if rng.random() < 0.6 else line[:rng.randrange(1, len(line) - 1)]
            broken += 1
        if rng.random() < 0.3:
            data = b'["not", "a", "row"]\n{"id": "x"}\n' + data
            broken += 2
        files[f"part-{rng.randrange(10**6):06d}.jsonl"] = data
    return files, broken
