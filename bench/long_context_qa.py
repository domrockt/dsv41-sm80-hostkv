#!/usr/bin/env python3
"""long_context_qa.py - questions on facts hidden in very long contexts, read back from wherever the KV is kept.

  long_context_qa.py run OUT.jsonl [--ctx 200,300,400,500,600,700,800,400] [--per 25] [--concurrency 2] [--salt TEXT]
  long_context_qa.py score OUT.jsonl [OUT2.jsonl ...]
  long_context_qa.py build            size check without a server

Every context (--ctx, thousands of tokens, estimated with 3.65 characters per token) is Python source text with 60 unit facts
and 12 staff facts written as comment lines at random depths. The questions stand at the end of the prompt, so a context is
one shared prefix: the first question computes it, every later one reads it back. The contexts are asked in turn, so when
they are larger than the GPU cache in total, every question reads a context that was moved out in between.

  single (60 %)  item code of a named unit
  hop    (24 %)  item code of the unit whose supervisor reports to a named manager (two facts in a row)
  sum    (16 %)  sum of the item codes of two named units

An answer is right when the expected number is one of the integers in it. Temperature 0, thinking off, 24 output tokens. The
contexts and questions depend only on --seed and on the prompt text; --salt changes the first line, so a second run is cold.
"""
import argparse
import concurrent.futures as cf
import json
import random
import re
import time

from common import NO_THINKING, events, model_id, percentile, request, text

CHARS_PER_TOKEN = 3.65
WORDS = ("amber basalt cedar delta ember flint garnet harbor indigo juniper kestrel lumen marlin nimbus onyx pewter quartz raven "
         "saffron tundra umber vesper willow xenon yarrow zephyr").split()
FIRST = ("Anja Bruno Carla Dario Edda Falk Greta Henrik Ines Jonas Katja Lars Mira Nils Oda Pavel Runa Sven Tilda Ulf Vera Wim "
         "Yara Zeno").split()
LAST = ("Albrecht Brandt Classen Dorn Ebert Fuchs Gerlach Hartung Imhoff Jansen Kessler Lindner Mertens Nolte Oswald Petzold "
        "Quandt Reuter Seidel Thoma Ulbrich Vogt Wenzel Zander").split()


def build(ctx_k: list[int], per: int, seed: int, offset: int) -> list[dict]:
    rnd = random.Random(seed)
    out, pos = [], offset
    for k in ctx_k:
        size = int(k * 1000 * CHARS_PER_TOKEN)
        lines = text(pos, size).split("\n")
        pos += size
        units = ["%s-%d" % (w.capitalize(), n) for w, n in rnd.sample([(w, n) for w in WORDS for n in range(100, 1000)], 60)]
        people = rnd.sample([f + " " + s for f in FIRST for s in LAST], 72)
        supervisors, managers = people[:60], people[60:]
        codes = rnd.sample(range(10000, 100000), 60)
        facts = ['# NOTE[inventory]: storage unit "%s" holds item code %d; its supervisor is %s.' % x
                 for x in zip(units, codes, supervisors)]
        hops = rnd.sample(range(60), 12)
        facts += ["# NOTE[staff]: %s reports to %s." % (supervisors[i], m) for i, m in zip(hops, managers)]
        rnd.shuffle(facts)
        for at, fact in zip(sorted(rnd.sample(range(1, len(lines)), len(facts)), reverse=True), facts):
            lines.insert(at, fact)
        n_hop, n_sum = min(12, round(per * 0.24)), round(per * 0.16)
        items = [{"type": "single", "q": 'What item code does storage unit "%s" hold?' % units[i], "gold": codes[i]}
                 for i in rnd.sample(range(60), per - n_hop - n_sum)]
        items += [{"type": "hop", "q": "What item code is held by the storage unit whose supervisor reports to %s?" % managers[j],
                   "gold": codes[hops[j]]} for j in rnd.sample(range(12), n_hop)]
        for _ in range(n_sum):
            a, b = rnd.sample(range(60), 2)
            items.append({"type": "sum", "gold": codes[a] + codes[b],
                          "q": 'What is the sum of the item codes held by storage units "%s" and "%s"?' % (units[a], units[b])})
        rnd.shuffle(items)
        out.append({"text": "\n".join(lines), "items": items})
    return out


def ask(model: str, salt: str, ci: int, ctx: dict, qi: int) -> dict:
    item = ctx["items"][qi]
    prompt = ('run %s context %d\nThe source files below contain notes written as comment lines: "# NOTE[inventory]: ..." and '
              '"# NOTE[staff]: ...". Read all of them. One question follows after the files.\n\n%s\n\nQuestion: %s\n'
              "Answer with the number only." % (salt, ci, ctx["text"], item["q"]))
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 24, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": NO_THINKING}
    rec = {"ctx": ci, "q": qi, "type": item["type"], "gold": item["gold"], "ok": False}
    start = time.perf_counter()
    answer, ttft = "", None
    try:
        with request("/v1/chat/completions", body, 1800) as r:
            for ev in events(r):
                u = ev.get("usage") or {}
                if u.get("prompt_tokens"):
                    rec["prompt_tokens"] = u["prompt_tokens"]
                    rec["cached"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                ch = ev.get("choices") or []
                piece = (ch[0].get("delta") or {}).get("content") if ch else None
                if piece:
                    answer += piece
                    ttft = ttft or round(time.perf_counter() - start, 3)
    except Exception as e:  # noqa: BLE001 - counted in the score
        return {**rec, "err": repr(e)[:200]}
    numbers = [x.replace(",", "") for x in re.findall(r"\d[\d,]*\d|\d", answer)]
    return {**rec, "ok": str(item["gold"]) in numbers, "got": numbers[0] if numbers else "", "answer": answer[:80], "ttft": ttft}


def summary(name: str, res: list[dict]) -> str:
    def by(key: str) -> dict:
        return {k: "%d/%d" % (sum(r["ok"] for r in res if r[key] == k), sum(r[key] == k for r in res))
                for k in sorted({r[key] for r in res})}

    first = min(r["q"] for r in res)
    later = [r for r in res if r["q"] > first and "err" not in r]
    right = sum(r["ok"] for r in res)
    return "%s: %d/%d = %.1f %% | type %s | context %s | errors %d | after round 0: cached %.4f, ttft p50 %s p90 %s s" % (
        name, right, len(res), 100 * right / len(res), by("type"), by("ctx"), sum("err" in r for r in res),
        sum(r["cached"] for r in later) / max(1, sum(r["prompt_tokens"] for r in later)),
        percentile([r["ttft"] for r in later], 0.5), percentile([r["ttft"] for r in later], 0.9))


def run(a: argparse.Namespace) -> None:
    contexts = build(a.ctx, a.per, a.seed, a.offset)
    model = model_id()
    res: list[dict] = []
    t0 = time.time()
    with open(a.files[0], "w") as f:
        for qi in range(a.per):
            with cf.ThreadPoolExecutor(a.concurrency) as pool:
                for r in pool.map(lambda ci, q=qi: ask(model, a.salt, ci, contexts[ci], q), range(len(contexts))):
                    res.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
            if qi == 0:
                n = sum(r.get("prompt_tokens", 0) for r in res)
                print("round 0: %d prompt tokens in %.0f s = %.0f tok/s" % (n, time.time() - t0, n / (time.time() - t0)), flush=True)
    print(summary(a.files[0], res))


def score(files: list[str]) -> None:
    runs = []
    for name in files:
        with open(name) as f:
            runs.append([json.loads(line) for line in f])
        print(summary(name, runs[-1]))
    ref = {(r["ctx"], r["q"]): r for r in runs[0]}
    for name, rs in zip(files[1:], runs[1:]):
        other = {(r["ctx"], r["q"]): r for r in rs}
        common = sorted(set(ref) & set(other))
        print("%s against %s: %d common questions, right only in the first %d, only in the second %d" % (
            files[0], name, len(common), sum(ref[k]["ok"] and not other[k]["ok"] for k in common),
            sum(other[k]["ok"] and not ref[k]["ok"] for k in common)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "score", "build"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--ctx", type=lambda s: [int(x) for x in s.split(",")], default=[200, 300, 400, 500, 600, 700, 800, 400])
    ap.add_argument("--per", type=int, default=25, help="questions per context")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1214)
    ap.add_argument("--offset", type=int, default=0, help="start position in the prompt text, in characters")
    ap.add_argument("--salt", default="qa")
    a = ap.parse_args()
    if a.cmd == "build":
        cs = build(a.ctx, a.per, a.seed, a.offset)
        print(json.dumps({"contexts": len(cs), "chars": [len(c["text"]) for c in cs], "questions": sum(len(c["items"]) for c in cs),
                          "sample": cs[0]["items"][:3]}))
    elif not a.files:
        ap.error("an output or input file is needed")
    elif a.cmd == "score":
        score(a.files)
    else:
        run(a)


if __name__ == "__main__":
    main()
