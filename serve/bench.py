"""Benchmark the served model through its OpenAI-compatible endpoint (vLLM).

  python serve/bench.py parity            # the 500 test + 500 hard eval drawings, via the server
  python serve/bench.py load              # closed-loop load test, concurrency 1 -> 128
  python serve/bench.py report            # results_serving/summary.md

parity: same drawings, prompt and greedy decoding as evaluate.py, so accuracy should match the offline
        GRPO numbers. Agreement with results_l40s/outputs_grpo_*.jsonl is reported item by item.
load:   each level sends fresh drawings (never repeated across levels, so no cache hits on images),
        streams the reply to measure time to first token, and samples GPU use with nvidia-smi.
Every request is logged (see reqlog.py); logging happens between levels, never inside the timed window.
"""
import argparse, asyncio, base64, datetime, hashlib, io, json, os, statistics, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from analyze_outputs import mcnemar  # noqa: E402
from drawings import make  # noqa: E402
from reqlog import RequestLog  # noqa: E402
from scoring import correct, parse, wilson  # noqa: E402

OUT = os.path.join(ROOT, "results_serving")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def build(split, idx):
    e = make(split, idx)
    buf = io.BytesIO()
    e["image"].save(buf, format="PNG")
    b = buf.getvalue()
    return dict(split=split, idx=idx, kind=e["kind"], question=e["question"], answer=e["answer"],
                b64=base64.b64encode(b).decode(), sha=hashlib.sha256(b).hexdigest())


async def one(client, model, it, max_tokens):
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{it['b64']}"}},
        {"type": "text", "text": it["question"]}]}]
    ts, t0 = now(), time.perf_counter()
    ttft, text, usage, err = None, "", None, None
    try:
        stream = await client.chat.completions.create(
            model=model, messages=msgs, max_tokens=max_tokens, temperature=0,
            stream=True, stream_options={"include_usage": True})
        async for ch in stream:
            if ch.choices and ch.choices[0].delta.content:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                text += ch.choices[0].delta.content
            if getattr(ch, "usage", None):
                usage = ch.usage
    except Exception as ex:  # keep going; errors are counted and logged
        err = repr(ex)[:500]
    lat = time.perf_counter() - t0
    p = parse(text)
    return dict(ts=ts, split=it["split"], idx=it["idx"], kind=it["kind"], image_sha256=it["sha"],
                question=it["question"], output=text, parsed=p, answer=it["answer"],
                correct=bool(err is None and correct(text, it["answer"])), latency_ms=lat * 1000,
                ttft_ms=None if ttft is None else ttft * 1000,
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None), model=model, error=err)


async def run_level(client, model, items, conc, max_tokens):
    q = asyncio.Queue()
    for it in items:
        q.put_nowait(it)
    res = []

    async def worker():
        while True:
            try:
                it = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            res.append(await one(client, model, it, max_tokens))

    t0 = time.perf_counter()
    await asyncio.gather(*[worker() for _ in range(conc)])
    return res, time.perf_counter() - t0


class GpuSampler(threading.Thread):
    """nvidia-smi every 0.5 s while a level runs; silently empty if there is no nvidia-smi."""

    def __init__(self):
        super().__init__(daemon=True)
        self.util, self.mem, self.stop = [], [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits", "-i", os.environ.get("GPU_INDEX", "0")],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
                u, m = (float(x) for x in o.split(","))
                self.util.append(u)
                self.mem.append(m)
            except Exception:
                return
            self.stop.wait(0.5)


def check(res, what):
    errs = [r["error"] for r in res if r["error"]]
    if errs:
        print(f"{what}: {len(errs)}/{len(res)} requests failed; first error: {errs[0]}", flush=True)
    if len(errs) > len(res) // 2:
        raise SystemExit(f"{what}: too many failed requests, stopping")


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def client_for(c):
    from openai import AsyncOpenAI
    return AsyncOpenAI(base_url=c.url, api_key="unused", timeout=600, max_retries=0)


async def parity(c, log, run_id):
    client = client_for(c)
    rows = []
    for split in ("test", "hard"):
        items = [build(split, i) for i in range(c.n)]
        res, wall = await run_level(client, c.model, items, c.parity_conc, c.max_tokens)
        res.sort(key=lambda r: r["idx"])
        check(res, f"parity {split}")
        for r in res:
            log.add(dict(r, run_id=run_id, mode="parity", concurrency=c.parity_conc))
        log.flush()
        k = sum(r["correct"] for r in res)
        row = dict(split=split, n=len(res), accuracy=round(k / len(res), 3), ci95=wilson(k, len(res)),
                   answered=round(sum(r["parsed"] is not None for r in res) / len(res), 3),
                   errors=sum(r["error"] is not None for r in res), wall_s=round(wall, 1))
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"outputs_served_{split}.jsonl"), "w") as f:
            for r in res:
                f.write(json.dumps(dict(kind=r["kind"], answer=r["answer"], ok=r["correct"], text=r["output"])) + "\n")
        ref = os.path.join(ROOT, "results_l40s", f"outputs_grpo_{split}.jsonl")
        if os.path.exists(ref):
            off = [json.loads(l) for l in open(ref)][: len(res)]
            a = [o["ok"] for o in off]
            b = [r["correct"] for r in res]
            only_off, only_srv, p = mcnemar(a, b)
            row.update(offline_accuracy=round(sum(a) / len(a), 3),
                       same_correctness=round(sum(x == y for x, y in zip(a, b)) / len(a), 3),
                       same_text=round(sum(o["text"].strip() == r["output"].strip() for o, r in zip(off, res)) / len(a), 3),
                       only_offline_right=only_off, only_served_right=only_srv, mcnemar_p=round(p, 4))
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump(rows, open(os.path.join(OUT, "parity.json"), "w"), indent=1)


async def load(c, log, run_id):
    client = client_for(c)
    levels = [int(x) for x in c.levels.split(",")]
    nxt = 100_000  # load drawings come from indices the eval sets never use
    warm = [build("test", nxt + i) for i in range(16)]
    nxt += 16
    check((await run_level(client, c.model, warm, 8, c.max_tokens))[0], "warm-up")  # not recorded
    os.makedirs(OUT, exist_ok=True)
    out = open(os.path.join(OUT, "load.jsonl"), "w")
    for conc in levels:
        n = min(c.max_requests, max(c.min_requests, c.per_conc * conc))
        items = [build("test" if i % 2 else "hard", nxt + i) for i in range(n)]
        nxt += n
        gpu = GpuSampler()
        gpu.start()
        res, wall = await run_level(client, c.model, items, conc, c.max_tokens)
        gpu.stop.set()
        gpu.join()
        for r in res:
            log.add(dict(r, run_id=run_id, mode="load", concurrency=conc))
        log.flush()
        check(res, f"load c={conc}")
        ok = [r for r in res if r["error"] is None]
        lat = [r["latency_ms"] / 1000 for r in ok]
        ttft = [r["ttft_ms"] / 1000 for r in ok if r["ttft_ms"] is not None]
        toks = sum(r["completion_tokens"] or 0 for r in ok)
        rps = len(ok) / wall
        row = dict(concurrency=conc, requests=n, errors=n - len(ok), wall_s=round(wall, 2),
                   req_per_s=round(rps, 2), drawings_per_hour=round(rps * 3600),
                   p50_s=pct(lat, .5), p95_s=pct(lat, .95), p99_s=pct(lat, .99),
                   ttft_p50_s=pct(ttft, .5), ttft_p95_s=pct(ttft, .95),
                   out_tok_per_s=round(toks / wall, 1),
                   mean_out_tokens=round(toks / max(1, len(ok)), 1),
                   mean_prompt_tokens=round(statistics.mean(r["prompt_tokens"] or 0 for r in ok), 1) if ok else None,
                   accuracy=round(sum(r["correct"] for r in res) / n, 3),
                   gpu_util_mean=round(statistics.mean(gpu.util), 1) if gpu.util else None,
                   gpu_mem_max_mib=max(gpu.mem) if gpu.mem else None)
        for k in ("p50_s", "p95_s", "p99_s", "ttft_p50_s", "ttft_p95_s"):
            row[k] = None if row[k] is None else round(row[k], 3)
        if c.usd_per_hour and rps:
            row["usd_per_1k"] = round(c.usd_per_hour / (rps * 3600) * 1000, 4)
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(json.dumps(row), flush=True)


def report(c):
    L = [json.loads(l) for l in open(os.path.join(OUT, "load.jsonl"))] if os.path.exists(os.path.join(OUT, "load.jsonl")) else []
    P = json.load(open(os.path.join(OUT, "parity.json"))) if os.path.exists(os.path.join(OUT, "parity.json")) else []
    env = open(os.path.join(OUT, "env.txt")).read().strip() if os.path.exists(os.path.join(OUT, "env.txt")) else ""
    s = ["# Serving the GRPO model: parity and load test", ""]
    if env:
        s += ["```", env, "```", ""]
    if P:
        s += ["## Parity: same eval drawings through the server", "",
              "| split | served acc [95% CI] | offline acc | same correctness | identical text | only offline right | only served right | McNemar p | errors |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in P:
            s.append(f"| {r['split']} | {r['accuracy']:.1%} {r['ci95']} | {r.get('offline_accuracy', '-')} | "
                     f"{r.get('same_correctness', '-')} | {r.get('same_text', '-')} | {r.get('only_offline_right', '-')} | "
                     f"{r.get('only_served_right', '-')} | {r.get('mcnemar_p', '-')} | {r['errors']} |")
        s.append("")
    if L:
        cost = "usd_per_1k" in L[0]
        s += ["## Load: closed loop, fresh drawings per level, 256 max new tokens, greedy", "",
              "| concurrency | requests | req/s | drawings/hour | p50 s | p95 s | p99 s | TTFT p50 s | out tok/s | GPU util % | GPU mem MiB |"
              + (" $ per 1k |" if cost else "") + " acc | errors |",
              "|---" * (13 + cost) + "|"]
        for r in L:
            s.append(f"| {r['concurrency']} | {r['requests']} | {r['req_per_s']} | {r['drawings_per_hour']:,} | {r['p50_s']} | "
                     f"{r['p95_s']} | {r['p99_s']} | {r['ttft_p50_s']} | {r['out_tok_per_s']} | {r['gpu_util_mean']} | "
                     f"{r['gpu_mem_max_mib']} |" + (f" {r['usd_per_1k']} |" if cost else "") + f" {r['accuracy']:.1%} | {r['errors']} |")
        best = max(L, key=lambda r: r["req_per_s"])
        s += ["", f"Peak throughput: {best['req_per_s']} req/s ({best['drawings_per_hour']:,} drawings/hour) at concurrency "
                  f"{best['concurrency']}, p95 latency {best['p95_s']} s."]
        for slo in (2.0, 5.0):
            ok = [r for r in L if r["p95_s"] is not None and r["p95_s"] <= slo and not r["errors"]]
            if ok:
                r = max(ok, key=lambda r: r["req_per_s"])
                s.append(f"Best throughput with p95 <= {slo:g} s: {r['req_per_s']} req/s at concurrency {r['concurrency']}.")
        if cost:
            s.append(f"Cost assumes ${c.usd_per_hour}/hour for the GPU; it is GPU time only.")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(s) + "\n")
    print("\n".join(s))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["parity", "load", "report"])
    a.add_argument("--url", default=os.environ.get("SERVE_URL", "http://127.0.0.1:8000/v1"))
    a.add_argument("--model", default="dimbench-grpo")
    a.add_argument("--max-tokens", type=int, default=256)
    a.add_argument("--n", type=int, default=500, help="parity: drawings per split")
    a.add_argument("--parity-conc", type=int, default=32)
    a.add_argument("--levels", default="1,2,4,8,16,32,64,128")
    a.add_argument("--per-conc", type=int, default=8, help="load: requests per level = per_conc x concurrency ...")
    a.add_argument("--min-requests", type=int, default=32)
    a.add_argument("--max-requests", type=int, default=512)
    a.add_argument("--usd-per-hour", type=float, default=0.0, help="GPU price used for $ per 1k drawings (0 = omit)")
    c = a.parse_args()
    if c.mode == "report":
        return report(c)
    log = RequestLog(os.path.join(OUT, "requests.sqlite"))
    print(f"logging requests to {log.where}", flush=True)
    run_id = f"{c.mode}-{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}"
    try:
        asyncio.run(parity(c, log, run_id) if c.mode == "parity" else load(c, log, run_id))
    finally:
        log.close()


if __name__ == "__main__":
    main()
