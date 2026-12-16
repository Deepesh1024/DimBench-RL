"""How much does checking answers against the PDF's text help? Re-scores saved model replies on the real drawing sets.

The check is the one in CADGlance (github.com/Deepesh1024/cad-glance); ingest.py and snap.py here are copies of it.

  python -m pdf_check --set oshw --outputs results_real2/outputs_grpo4b_rfq2_tok512_oshw.jsonl [--report out.md]

No GPU: it takes replies the model already gave (eval_vllm.py outputs), snaps them to each sheet's PDF text, and
scores before and after against the current labels in real/<set>/labels.json. Source PDFs: real/oshw/pdf/ (local),
and for oshw2 real/oshw2/pdf/, where a copy named after the sheet is used first and the URL in the labels second. The
Zenodo and Mendeley drawings (14 sheets) have no direct link: download them from the pages in the labels.
"""
import collections
import json
import os
import re
import urllib.request

from dimbench_rfq.real import SCORER
from scoring import parse_json, score

from .ingest import load
from .snap import Index, snap_answer

SNAPPED = ("read_title", "read_dims", "read_callouts")


def _pdf_for(set_name, sheet, labels):
    m = re.match(r"(.+)_p(\d+)$", sheet)
    base, page = m.group(1), int(m.group(2))
    d = os.path.join("real", set_name, "pdf")
    if set_name == "oshw":
        return os.path.join(d, base + ".pdf"), page
    plain = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
    local = {plain(f[:-4]): os.path.join(d, f) for f in (os.listdir(d) if os.path.isdir(d) else [])
             if f.lower().endswith(".pdf")}
    path = local.get(plain(base[len(set_name) + 1:]))  # a copy saved under the sheet's own name
    if path is None:
        url = re.sub(r"^https://github\.com/([^/]+)/([^/]+)/(?:blob|tree)/",
                     r"https://raw.githubusercontent.com/\1/\2/", labels["sources"][sheet]["url"])
        name = os.path.basename(url.rstrip("/"))
        path = os.path.join(d, name if name.lower().endswith(".pdf") else name + ".pdf")
        if not os.path.exists(path):
            os.makedirs(d, exist_ok=True)
            try:
                urllib.request.urlretrieve(url, path)
            except OSError as e:
                print(f"no PDF for {sheet} ({e}); its answers are scored unchecked")
                return None, page
    with open(path, "rb") as f:  # checked on every run: a web page saved as .pdf once passed as a PDF without text
        if f.read(5) != b"%PDF-":
            print(f"{path} is not a PDF; {sheet} is scored unchecked")
            return None, page
    return path, page


def _wrap(pred):
    return "<answer>" + json.dumps(pred, ensure_ascii=False) + "</answer>"


def run(set_name, outputs, report=None):
    labels = json.load(open(os.path.join("real", set_name, "labels.json")))
    index = {}
    lines = ["| model | question | n | model alone | + PDF check | + PDF check, unfound title values → null |",
             "|---|---|---|---|---|---|"]
    stats_lines = []
    for path in outputs:
        name = re.sub(r"^outputs_|\.jsonl$", "", os.path.basename(path))
        rows = [json.loads(x) for x in open(path)]
        by = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])
        st = collections.Counter()
        moved = collections.Counter()
        for r in rows:
            lab = labels["sheets"][r["sheet"]][r["kind"]]
            ans, ign, sc = lab["answer"], lab.get("ignore", []), SCORER[r["kind"]]
            pred = parse_json(r["text"])
            s0 = score(r["text"], ans, sc, ign)
            s1 = s2 = s0
            if pred is not None and r["kind"] in SNAPPED:
                if r["sheet"] not in index:
                    pdf, page = _pdf_for(set_name, r["sheet"], labels)
                    sheet = load(pdf, page) if pdf else None
                    index[r["sheet"]] = Index(sheet.texts) if sheet is not None and sheet.has_text else None
                ix = index[r["sheet"]]
            else:
                ix = None
            if ix is not None:
                p1, items = snap_answer(r["kind"], pred, ix, "keep")
                p2, _ = snap_answer(r["kind"], pred, ix, "null")
                s1, s2 = score(_wrap(p1), ans, sc, ign), score(_wrap(p2), ans, sc, ign)
                st.update(it["status"] for it in items)
                moved["better" if s1 > s0 + 1e-9 else "worse" if s1 < s0 - 1e-9 else "same"] += 1
            for k in (r["kind"], "all"):
                b = by[k]
                b[0] += s0
                b[1] += s1
                b[2] += s2
                b[3] += 1
        for k in sorted(by, key=lambda k: (k == "all", k)):
            s0, s1, s2, n = by[k]
            lines.append(f"| {name} | {'**all**' if k == 'all' else k} | {n} | {100 * s0 / n:.1f}% | "
                         f"{100 * s1 / n:.1f}% | {100 * s2 / n:.1f}% |")
        stats_lines.append(f"- `{name}`: checked strings {dict(st)}; items whose score changed with the PDF check: "
                           f"{moved['better']} better, {moved['worse']} worse, {moved['same']} unchanged.")
    have = [ix for ix in index.values() if ix is not None]
    stats_lines.append(f"- sheets with text strings to check: {len(index)}, of which {len(have)} had a readable PDF.")
    out = "\n".join(lines) + "\n\n" + "\n".join(stats_lines) + "\n"
    print(out)
    if report:
        with open(report, "w") as f:
            f.write(out)
    return out


def main():
    import argparse
    p = argparse.ArgumentParser(prog="python -m pdf_check")
    p.add_argument("--set", required=True, help="real drawing set under real/, e.g. oshw or oshw2")
    p.add_argument("--outputs", nargs="+", required=True, help="saved model outputs (eval_vllm.py jsonl files)")
    p.add_argument("--report", default=None, help="write the table as Markdown here")
    a = p.parse_args()
    run(a.set, a.outputs, a.report)


if __name__ == "__main__":
    main()
