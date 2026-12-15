#!/usr/bin/env python3
"""long_decode.py OUT.jsonl [--levels 20,19,...,1] [--doc-chars 1010000] - decode speed while the context does not fit on the GPUs.

Every stream has its own long document in front of the prompts of text_kinds.py. As soon as streams x document is larger than
RESIDENT_TOKENS, decoding has to read KV records from the host pool (DDR). First all documents are sent once (cold fill, not
measured). Then every level runs --rounds batches for code, structured output and prose, with the documents from the prefix cache.

--control-chars N repeats the levels of --control-levels with only the first N characters of every document. Choose N so that all
streams fit into the resident region: the difference to the same level above is the price of reading from the host.

Two totals per batch:
  total    sum of the speeds of all streams, each from its own first token (the same method as text_kinds.py)
  overlap  tokens per second in the time in which all streams decode at once (empty when there is no such time)

The engine log shows whether records really came from the host: "steps fast=... mixed=..." and "miss/step" in the lines HKV16/UNI1.
"""
import argparse
import concurrent.futures as cf
import json
import statistics
import time

from common import NO_THINKING, events, model_id, percentile, request, text
from text_kinds import KINDS

HEAD = "You are reviewing a large Python code base. The repository dump follows.\n\n"


def stream(model: str, content: str, max_tokens: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "chat_template_kwargs": NO_THINKING}
    marks: list[tuple[float, int]] = []
    prompt = cached = 0
    start = time.perf_counter()
    try:
        with request("/v1/chat/completions", body, 1800) as r:
            for ev in events(r):
                u = ev.get("usage") or {}
                if u.get("prompt_tokens"):
                    prompt = u["prompt_tokens"]
                    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or cached
                n = u.get("completion_tokens") or 0
                if n and (not marks or n > marks[-1][1]):
                    marks.append((time.perf_counter(), n))
    except Exception as e:  # noqa: BLE001 - failed requests are counted
        return {"err": repr(e)[:200]}
    if not marks:
        return {"err": "no tokens"}
    (t0, n0), (t1, n1) = marks[0], marks[-1]
    return {"ttft": t0 - start, "speed": (n1 - n0) / (t1 - t0) if t1 > t0 else 0.0, "tokens": n1, "prompt": prompt,
            "cached": cached, "marks": marks}


def overlap(rs: list[dict]) -> float | None:
    a, b = max(r["marks"][0][0] for r in rs), min(r["marks"][-1][0] for r in rs)
    if b - a < 0.5:
        return None
    return sum(n - m for r in rs for (_, m), (t, n) in zip(r["marks"], r["marks"][1:]) if a < t <= b) / (b - a)


def level(model: str, docs: list[str], n: int, name: str, a: argparse.Namespace, out) -> None:
    for kind, prompts in KINDS.items():
        runs, t0 = [], time.time()
        for rnd in range(a.rounds):
            texts = ["%s%s\n\nThe dump above is only background. Do not refer to it. New task: %s (variant %d)" % (
                HEAD, docs[i], prompts[i % len(prompts)], i // len(prompts) * 10 + rnd + 1) for i in range(n)]
            with cf.ThreadPoolExecutor(n) as pool:
                runs.append(list(pool.map(lambda t: stream(model, t, a.max_tokens), texts)))
        good = [[r for r in run if "err" not in r] for run in runs]
        ok = [r for run in good for r in run]
        d = {"test": name, "streams": n, "kind": kind, "errors": sum(len(r) for r in runs) - len(ok), "t0": t0, "t1": time.time()}
        if ok:
            both = [x for x in (overlap(run) for run in good if run) if x]
            d.update(total=round(statistics.mean(sum(r["speed"] for r in run) for run in good), 1),
                     per_stream=round(statistics.mean(r["speed"] for r in ok), 1),
                     overlap=round(statistics.mean(both), 1) if both else None,
                     ttft_p50=percentile([r["ttft"] for r in ok], 0.5), ttft_max=percentile([r["ttft"] for r in ok], 1),
                     context=sum(r["prompt"] for r in good[0]), uncached_max=max(r["prompt"] - r["cached"] for r in ok),
                     short=sum(r["tokens"] < a.max_tokens for r in ok))
        out.write(json.dumps(d) + "\n")
        out.flush()
        print(json.dumps({k: v for k, v in d.items() if k not in ("t0", "t1")}), flush=True)


def main() -> None:
    def numbers(s: str) -> list[int]:
        return [int(x) for x in s.split(",") if x]

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--levels", type=numbers, default=list(range(20, 0, -1)))
    ap.add_argument("--doc-chars", type=int, default=1010000)
    ap.add_argument("--control-levels", type=numbers, default=[20, 16, 12, 8])
    ap.add_argument("--control-chars", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0, help="start position in the prompt text, in units of 430000 characters")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    model = model_id()
    users = max(a.levels)
    docs = [text(a.offset * 430000 + i * a.doc_chars, a.doc_chars) for i in range(users)]
    t = time.time()
    with cf.ThreadPoolExecutor(4) as pool:
        fill = list(pool.map(lambda d: stream(model, HEAD + d + "\n\nReply with the single word: ready", 4), docs))
    bad = [r["err"] for r in fill if "err" in r]
    print("FILL %d documents, %d tokens, %.0f s, errors %s" % (users, sum(r.get("prompt", 0) for r in fill), time.time() - t, bad),
          flush=True)
    with open(a.out, "w", encoding="utf-8") as out:
        for n in a.levels:
            level(model, docs, n, "long", a, out)
        if a.control_chars:
            for n in a.control_levels:
                level(model, [d[:a.control_chars] for d in docs], n, "control", a, out)
    print("LONG DECODE DONE", flush=True)


if __name__ == "__main__":
    main()
