#!/usr/bin/env python3
"""logprobs.py - compare next-token distributions after a long prompt, to check changes of prefill, pool or tiers.

  logprobs.py dump OUT.json [--slice 80] [--chars 430000] [--positions 48] [--step 97]
  logprobs.py cmp REF.json CAND.json

dump prefills one long raw-text prompt and asks for the top-20 next-token logprobs at several points of the text that follows.
Request 0 prefills the whole prefix, the others reuse its KV, so every distribution depends on the KV that was written (or
reloaded) for the prefix. Dump once cold, then again after a cache reset, a reload from a tier or a restart, and compare.

cmp prints the mean KL divergence over the reference's top-20 (a token missing in the candidate counts with its 20th
logprob, the rest is one tail bucket) and the top-1 agreement. Two cold dumps of the same engine are not identical either:
measure that noise first. Published acceptance limit for cold against reloaded: 0.03.
"""
import argparse
import json
import math
import time

from common import get_json, model_id, text


def dump(a: argparse.Namespace) -> None:
    model = model_id()
    start = a.slice * a.chars
    prefix = "Source files of a Python environment follow.\n\n" + text(start, a.chars)
    rest = text(start + a.chars, a.positions * a.step)
    rows, first = [], None
    t0 = time.time()
    for j in range(a.positions):
        r = get_json("/v1/completions", {"model": model, "prompt": prefix + rest[:j * a.step], "max_tokens": 1, "temperature": 0,
                                         "logprobs": 20})
        rows.append(((r["choices"][0].get("logprobs") or {}).get("top_logprobs") or [None])[0])
        if first is None:
            u = r.get("usage") or {}
            first = {"prompt_tokens": u.get("prompt_tokens"), "seconds": round(time.time() - t0, 2),
                     "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}
            print("request 0:", json.dumps(first), flush=True)
    meta = {"slice": a.slice, "chars": a.chars, "positions": a.positions, "step": a.step}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "model": model, "first": first, "top": rows}, f)
    print(f"{a.out}: {len(rows)} positions, {sum(not r for r in rows)} without logprobs, {time.time() - t0:.1f} s")


def kl20(ref: dict, cand: dict) -> float:
    floor = min(cand.values())
    kl = mass_ref = mass_cand = 0.0
    for token, lp in ref.items():
        lc = cand.get(token, floor)
        kl += math.exp(lp) * (lp - lc)
        mass_ref += math.exp(lp)
        mass_cand += math.exp(lc)
    tail_ref = max(1e-9, 1 - mass_ref)
    tail_cand = max(1e-9, 1 - min(mass_cand, 1 - 1e-9))
    return max(kl + tail_ref * math.log(tail_ref / tail_cand), 0.0)


def compare(a: argparse.Namespace) -> None:
    with open(a.ref, encoding="utf-8") as f, open(a.cand, encoding="utf-8") as g:
        ref, cand = json.load(f), json.load(g)
    if ref["meta"] != cand["meta"]:
        raise SystemExit(f"the dumps were made with different settings: {ref['meta']} / {cand['meta']}")
    pairs = [(x, y) for x, y in zip(ref["top"], cand["top"]) if x and y]
    if not pairs:
        raise SystemExit("no position has logprobs in both dumps")
    kls = [kl20(x, y) for x, y in pairs]
    top1 = sum(max(x, key=x.get) == max(y, key=y.get) for x, y in pairs)
    print(json.dumps({"positions": len(pairs), "kl_mean": round(sum(kls) / len(kls), 5), "kl_max": round(max(kls), 5),
                      "kl_first_position": round(kls[0], 5), "top1_agree": f"{top1}/{len(pairs)}",
                      "identical": sum(x == y for x, y in pairs), "ref_first": ref["first"], "cand_first": cand["first"]}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("out")
    d.add_argument("--slice", type=int, default=80)
    d.add_argument("--chars", type=int, default=430000)
    d.add_argument("--positions", type=int, default=48)
    d.add_argument("--step", type=int, default=97)
    d.set_defaults(fn=dump)
    c = sub.add_parser("cmp")
    c.add_argument("ref")
    c.add_argument("cand")
    c.set_defaults(fn=compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
