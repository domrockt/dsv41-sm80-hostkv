#!/usr/bin/env python3
"""sessions.py OUTDIR [--users 16] [--duration 300] [--unique] - long sessions that behave like coding agents.

Default: every session starts with a prefix (40k-150k tokens) of ONE document that was sent once before, so the prefix cache
serves it. With --unique every session has its own document of --doc-chars characters (about 3.6 characters per token), and
the total context can be made larger than the resident region.

  phase A   all sessions decode --a-tokens tokens at the same time, --a-rounds times (with --unique, round 0 is the cold fill)
  phase B   for --duration seconds every session appends a code chunk (log-normal, median about 300 tokens) and decodes a
            log-normal number of tokens (median about 280), with 0.3 s between turns

Temperature 0, ignore_eos, fixed seeds: the same arguments give the same workload. Published settings:
  shared context     --users 16 --duration 300
  3x over capacity   --users 12 --unique --doc-chars 630000 --a-tokens 300 --duration 75    (RESIDENT_TOKENS=672000)
  5.4M tokens        --users 20 --unique --doc-chars 1010000 --a-tokens 300 --duration 180
With the original prompt text these are about 168k and 270k tokens per session; check "ctx_p50" in the output.

Writes OUTDIR/requests.jsonl and OUTDIR/summary.json and prints one line per phase.
"""
import argparse
import json
import math
import os
import random
import threading
import time

from common import NO_THINKING, events, get_json, model_id, percentile, request, text

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("outdir")
ap.add_argument("--users", type=int, default=16)
ap.add_argument("--duration", type=float, default=300.0)
ap.add_argument("--unique", action="store_true", help="every session gets its own document")
ap.add_argument("--doc-chars", type=int, default=540000, help="length of the document, default about 150k tokens")
ap.add_argument("--min-chars", type=int, default=144000, help="shortest prefix of the shared document")
ap.add_argument("--offset", type=int, default=0, help="start position in the prompt text, in units of 430000 characters")
ap.add_argument("--a-tokens", type=int, default=600)
ap.add_argument("--a-rounds", type=int, default=2)
ap.add_argument("--seed", type=int, default=1214)
ap.add_argument("--pause", type=float, default=0.3)
A = ap.parse_args()

HEAD = "You are reviewing a large Python code base. The repository dump follows.\n\n"
COUNTERS = ("vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total", "vllm:num_preemptions_total",
            "vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total")
LOCK = threading.Lock()
RECORDS: list[dict] = []
MODEL = model_id()


def metrics() -> dict:
    out: dict[str, float] = {}
    try:
        with request("/metrics", timeout=10) as r:
            lines = r.read().decode().splitlines()
    except OSError:
        return out
    for line in lines:
        name = line.split("{")[0].split(" ")[0]
        if name in COUNTERS:
            out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def chat(messages: list, max_tokens: int, tag: str, user: int) -> tuple[dict, str]:
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}, "chat_template_kwargs": NO_THINKING}
    rec = {"tag": tag, "user": user, "t0": time.time(), "ok": False}
    start = time.perf_counter()
    first = None
    tokens = prompt = cached = 0
    out: list[str] = []
    try:
        with request("/v1/chat/completions", body, 1800) as r:
            for ev in events(r):
                u = ev.get("usage") or {}
                tokens = u.get("completion_tokens") or tokens
                if u.get("prompt_tokens"):
                    prompt = u["prompt_tokens"]
                    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                ch = ev.get("choices") or []
                if ch:
                    out.append((ch[0].get("delta") or {}).get("content") or "")
                if first is None and tokens:
                    first = time.perf_counter()
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001 - failed requests are counted, the load goes on
        rec["err"] = repr(e)[:300]
    end = time.perf_counter()
    rec.update(e2e_s=round(end - start, 4), ttft_s=round(first - start, 4) if first else None, prompt_tokens=prompt,
               cached_tokens=cached, completion_tokens=tokens,
               tok_s=round((tokens - 1) / (end - first), 2) if first and end > first and tokens > 1 else None)
    with LOCK:
        RECORDS.append(rec)
        with open(os.path.join(A.outdir, "requests.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec, "".join(out)


def summarize(rs: list[dict], wall: float) -> dict:
    ok = [r for r in rs if r["ok"]]
    n = max(1, len(ok))
    return {"requests": len(ok), "errors": len(rs) - len(ok), "wall_s": round(wall, 1),
            "turns_per_h": round(len(ok) / wall * 3600), "output_tok_s": round(sum(r["completion_tokens"] for r in ok) / wall, 1),
            "ttft_p50": percentile([r["ttft_s"] for r in ok], 0.5), "ttft_p95": percentile([r["ttft_s"] for r in ok], 0.95),
            "tok_s_per_stream_p50": percentile([r["tok_s"] for r in ok], 0.5),
            "uncached_per_request": round(sum(r["prompt_tokens"] - r["cached_tokens"] for r in ok) / n, 1),
            "ctx_p50": percentile([r["prompt_tokens"] for r in ok], 0.5), "ctx_max": percentile([r["prompt_tokens"] for r in ok], 1)}


def each_user(fn) -> None:
    threads = [threading.Thread(target=fn, args=(i,)) for i in range(A.users)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main() -> None:
    os.makedirs(A.outdir, exist_ok=True)
    out: dict = {"args": vars(A)}
    base = A.offset * 430000
    if A.unique:
        docs = [text(base + i * A.doc_chars, A.doc_chars) for i in range(A.users)]
        chunks = text(base + A.users * A.doc_chars, 6_000_000)
    else:
        doc = text(base, A.doc_chars)
        chunks = text(base + A.doc_chars, 6_000_000)
        step = (A.doc_chars - A.min_chars) / max(1, A.users - 1)
        docs = [doc[:int(A.min_chars + step * i)] for i in range(A.users)]
    before = metrics()

    if not A.unique:
        r, _ = chat([{"role": "user", "content": HEAD + doc + "\n\nReply with the single word: ready"}], 4, "seed", -1)
        out["seed"] = {k: r[k] for k in ("ok", "prompt_tokens", "cached_tokens", "ttft_s")}
        print("SEED", json.dumps(out["seed"]), flush=True)

    sessions = [[{"role": "user", "content": HEAD + d + "\n\n[session %d] Which module in this dump has the most complex "
                  "control flow, and why? Answer in detail." % i}] for i, d in enumerate(docs)]

    def turn(i: int, max_tokens: int, tag: str) -> dict:
        rec, answer = chat(sessions[i], max_tokens, tag, i)
        sessions[i].append({"role": "assistant", "content": answer or "(no answer)"})
        return rec

    out["phase_a"] = []
    for rnd in range(A.a_rounds):
        if rnd:
            for s in sessions:
                s.append({"role": "user", "content": "Go on: describe the next most complex module the same way."})
        n0, t0 = len(RECORDS), time.perf_counter()
        each_user(lambda i, tag="A%d" % rnd: turn(i, A.a_tokens, tag))
        out["phase_a"].append(summarize(RECORDS[n0:], time.perf_counter() - t0))
        print("PHASE A%d" % rnd, json.dumps(out["phase_a"][-1]), flush=True)

    rngs = [random.Random(A.seed * 1000 + i) for i in range(A.users)]
    n0, t0 = len(RECORDS), time.perf_counter()

    def agent(i: int) -> None:
        rng = rngs[i]
        while time.perf_counter() < t0 + A.duration:
            n = int(min(16000, max(200, rng.lognormvariate(math.log(1100), 1.2))))
            pos = rng.randrange(0, len(chunks) - n)
            sessions[i].append({"role": "user", "content": "Tool result (read_file):\n```python\n" + chunks[pos:pos + n]
                                + "\n```\nExplain briefly what this code does and name one risk."})
            if not turn(i, int(min(1200, max(48, rng.lognormvariate(math.log(280), 0.9)))), "B")["ok"]:
                time.sleep(1.0)
            time.sleep(A.pause)

    each_user(agent)
    out["phase_b"] = summarize(RECORDS[n0:], time.perf_counter() - t0)
    after = metrics()
    out["counters"] = {k.removeprefix("vllm:"): after[k] - before.get(k, 0) for k in after}
    with open(os.path.join(A.outdir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("PHASE B", json.dumps(out["phase_b"]), flush=True)
    print("COUNTERS", json.dumps(out["counters"]), flush=True)


if __name__ == "__main__":
    # fail early when the server is not there
    get_json("/v1/models", timeout=30)
    main()
