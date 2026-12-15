#!/usr/bin/env python3
"""decode.py [--streams 1] [--max-tokens 512] [--rounds 3] - decode speed after the first token.

Fixed short coding prompts, temperature 0, thinking off, ignore_eos. A warm-up round is not counted. Run it on an idle server.
Published settings: --streams 1 --max-tokens 512 --rounds 3 and --streams 16 --max-tokens 256 --rounds 4.
"""
import argparse
import statistics
import threading
import time

from common import NO_THINKING, events, model_id, request

TASKS = [
    "Write a Python function that parses an ISO-8601 duration string and returns total seconds, with tests.",
    "Implement a thread-safe LRU cache in Go with TTL support and explain the design.",
    "Write a Rust CLI that counts word frequencies in a file and prints the top 20.",
    "Write a TypeScript debounce and throttle utility with full type signatures and unit tests.",
]


def one(model: str, i: int, max_tokens: int, out: list) -> None:
    body = {"model": model, "messages": [{"role": "user", "content": f"{TASKS[i % len(TASKS)]} (variant {i})"}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": True, "chat_template_kwargs": NO_THINKING,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    first = None
    tokens = 0
    with request("/v1/chat/completions", body, 900) as r:
        for ev in events(r):
            tokens = (ev.get("usage") or {}).get("completion_tokens") or tokens
            if first is None and tokens:
                first = time.perf_counter()
    end = time.perf_counter()
    out[i] = (tokens - 1) / (end - first) if first and end > first and tokens > 1 else 0.0


def run(model: str, n: int, max_tokens: int) -> list[float]:
    out = [0.0] * n
    threads = [threading.Thread(target=one, args=(model, i, max_tokens, out)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    model = model_id()
    run(model, min(a.streams, len(TASKS)), a.max_tokens)
    per_stream, total = [], []
    for _ in range(a.rounds):
        r = run(model, a.streams, a.max_tokens)
        per_stream.append(statistics.mean(r))
        total.append(sum(r))
    print("DECODE streams=%d max_tokens=%d | tok/s per stream %s (median %.1f) | total %s (median %.0f)" % (
        a.streams, a.max_tokens, " ".join("%.1f" % x for x in per_stream), statistics.median(per_stream),
        " ".join("%.0f" % x for x in total), statistics.median(total)))


if __name__ == "__main__":
    main()
