#!/usr/bin/env python3
"""text_kinds.py [--streams 1,8,16] [--max-tokens 512] [--rounds 3] - decode speed for code, structured output and prose.

Speculative decoding guesses predictable text well and free prose badly, so one number does not describe the decode speed. Four
fixed prompts per kind, temperature 0, thinking off, natural end (no ignore_eos). Run it on an idle server.

With more than one stream the prompts repeat with a different number at the end. "total" is the sum of the speeds of all streams,
each counted from its own first token. Waiting time before the first token is not part of it.
"""
import argparse
import concurrent.futures as cf
import re
import statistics
import time

from common import NO_THINKING, events, model_id, request

KINDS = {
    "code": [
        "Write a Python function that parses an ISO-8601 duration string and returns total seconds, with extensive tests.",
        "Implement a thread-safe LRU cache in Go with TTL support, including unit tests.",
        "Write a Rust CLI that counts word frequencies in a file and prints the top 20, with tests.",
        "Write a TypeScript debounce and throttle utility with full type signatures and unit tests."],
    "structured": [
        "Output only JSON: an array of 40 fictional employees with id, name, email, department, salary, hire_date and skills (array).",
        "Output only YAML: an OpenAPI 3.1 spec for a bookstore API with books, authors and orders, full schemas and CRUD paths.",
        "Output only CSV with header: 60 rows of fictional orders with order_id, date, customer, product, quantity, unit_price, "
        "total, country.",
        "Output only JSON: a catalogue of 30 fictional laptops with nested specs (cpu, ram_gb, storage, display), price and ratings."],
    "prose": [
        "Write a long short story about a lighthouse keeper who finds a letter in a bottle. No lists, no headings.",
        "Write a detailed essay on how railways changed daily life in the 19th century. Flowing prose only.",
        "Write a long reflective travel report about a winter journey through Norway. Flowing prose only.",
        "Write a detailed essay on why people keep diaries. Flowing prose only."],
}


def accepted() -> tuple[float, float]:
    with request("/metrics", timeout=10) as r:
        text = r.read().decode()
    return tuple(sum(float(v) for v in re.findall(r"^vllm:spec_decode_num_%s_tokens_total(?:\{[^}]*\})? (\S+)$" % n, text, re.M))
                 for n in ("accepted", "draft"))


def speed(model: str, prompt: str, max_tokens: int) -> float:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "chat_template_kwargs": NO_THINKING}
    start = None
    first = tokens = 0
    end = 0.0
    with request("/v1/chat/completions", body) as r:
        for ev in events(r):
            tokens = (ev.get("usage") or {}).get("completion_tokens") or tokens
            end = time.perf_counter()
            if start is None and tokens:
                start, first = end, tokens
    return (tokens - first) / (end - start) if start and end > start else 0.0


def batch(model: str, prompts: list[str], streams: int, rnd: int, max_tokens: int) -> list[float]:
    texts = ["%s (variant %d)" % (prompts[i % len(prompts)], i // len(prompts) * 10 + rnd + 1) for i in range(streams)]
    with cf.ThreadPoolExecutor(streams) as pool:
        return list(pool.map(lambda t: speed(model, t, max_tokens), texts))


def many(model: str, streams: int, rounds: int, max_tokens: int) -> None:
    for kind, prompts in KINDS.items():
        runs = [batch(model, prompts, streams, r, max_tokens) for r in range(rounds)]
        total = statistics.mean(sum(r) for r in runs)
        print("KIND %-10s | streams %d | per stream %.0f tok/s | total %.0f tok/s" % (kind, streams, total / streams, total), flush=True)


def single(model: str, rounds: int, max_tokens: int) -> None:
    means = []
    for kind, prompts in KINDS.items():
        for p in prompts:
            speed(model, p, min(64, max_tokens))  # warm-up, not counted
        before = accepted()
        v = [speed(model, p, max_tokens) for _ in range(rounds) for p in prompts]
        after = accepted()
        draft = after[1] - before[1]
        means.append(statistics.mean(v))
        print("KIND %-10s | mean %.0f tok/s | per prompt %s | draft acceptance %s" % (
            kind, means[-1], " ".join("%.0f" % statistics.mean(v[i::len(prompts)]) for i in range(len(prompts))),
            "%.1f %%" % (100 * (after[0] - before[0]) / draft) if draft else "unknown"), flush=True)
    print("KIND all three  | mean %.0f tok/s" % statistics.mean(means))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", type=lambda s: [int(x) for x in s.split(",")], default=[1])
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    model = model_id()
    for n in a.streams:
        if n > 1:
            many(model, n, a.rounds, a.max_tokens)
        else:
            single(model, a.rounds, a.max_tokens)


if __name__ == "__main__":
    main()
