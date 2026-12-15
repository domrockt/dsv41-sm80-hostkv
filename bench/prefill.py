#!/usr/bin/env python3
"""prefill.py SLICE [--chars 430000] [--salt TEXT] - time to first token of one long prompt.

A random salt in the first line makes the prompt unique, so nothing is cached: a cold prefill. With a fixed --salt the same
prompt can be sent again to time a reload. 430000 characters are 115-123k tokens of Python source.

  python3 prefill.py 82                                                   cold
  python3 prefill.py 82 --salt demo; python3 prefill.py 82 --salt demo    second run: from the GPU cache

Reload from the RAM tier or from NVMe: start the engine with EXTRA_ENV="VLLM_SERVER_DEV_MODE=1" and call between the two runs
  curl -X POST http://127.0.0.1:8000/reset_prefix_cache                        GPU cache empty, RAM tier kept
  curl -X POST 'http://127.0.0.1:8000/reset_prefix_cache?reset_external=true'  RAM tier emptied as well, the files stay
The development mode opens administrative endpoints. Do not use it on a server that others can reach.
"""
import argparse
import secrets
import time

from common import NO_THINKING, events, model_id, request, text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slice", type=int)
    ap.add_argument("--chars", type=int, default=430000)
    ap.add_argument("--salt")
    a = ap.parse_args()
    salt = a.salt or secrets.token_hex(8)
    prompt = "run %s\nReview this code and list the three most serious problems.\n\n%s" % (salt, text(a.slice * a.chars, a.chars))
    body = {"model": model_id(), "messages": [{"role": "user", "content": prompt}], "max_tokens": 16, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": NO_THINKING}
    start = time.perf_counter()
    ttft = None
    prompt_tokens = cached = 0
    with request("/v1/chat/completions", body, 900) as r:
        for ev in events(r):
            u = ev.get("usage") or {}
            if u.get("prompt_tokens"):
                prompt_tokens = u["prompt_tokens"]
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            ch = ev.get("choices") or []
            if ttft is None and ch and (ch[0].get("delta") or {}).get("content"):
                ttft = time.perf_counter() - start
    if ttft is None:
        raise SystemExit("the server sent no text")
    print("PREFILL slice=%d salt=%s prompt_tokens=%d cached=%d ttft=%.2f s, %.0f uncached tok/s" % (
        a.slice, salt, prompt_tokens, cached, ttft, (prompt_tokens - cached) / ttft))


if __name__ == "__main__":
    main()
