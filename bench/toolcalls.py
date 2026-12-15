#!/usr/bin/env python3
"""toolcalls.py [RUNS] - smoke test of parallel tool calls (default 5 runs).

Every run sends one non-streaming and one streaming request that should produce four tool calls (weather and time for two
cities), checks names and JSON arguments, returns tool results and expects a final text answer. Prints one JSON line.
Good result: invalid 0, errors 0, followup_ok equal to runs.
"""
import json
import sys
import time

from common import events, get_json, model_id, request


def tool(name: str, description: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


TOOLS = [tool("get_weather", "Current weather for a city"), tool("get_time", "Current local time for a city")]
QUESTION = [{"role": "user", "content": "I need the current weather AND the local time for both Berlin and Tokyo. "
             "Use the tools; you may call several tools at once."}]
RESULTS = {("get_weather", False): "7 C, cloudy", ("get_weather", True): "12 C, clear",
           ("get_time", False): "14:05 CET", ("get_time", True): "22:05 JST"}


def ask(model: str, messages: list, stream: bool) -> tuple[dict, str | None]:
    body = {"model": model, "messages": messages, "tools": TOOLS, "max_tokens": 4096, "temperature": 0.6, "stream": stream}
    if not stream:
        ch = get_json("/v1/chat/completions", body, 600)["choices"][0]
        return ch["message"], ch["finish_reason"]
    calls: dict[int, dict] = {}
    content, finish = "", None
    with request("/v1/chat/completions", body, 600) as r:
        for ev in events(r):
            if not ev.get("choices"):
                continue
            ch = ev["choices"][0]
            finish = ch.get("finish_reason") or finish
            delta = ch.get("delta") or {}
            content += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                c = calls.setdefault(tc["index"], {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                c["id"] = tc.get("id") or c["id"]
                fn = tc.get("function") or {}
                c["function"]["name"] += fn.get("name") or ""
                c["function"]["arguments"] += fn.get("arguments") or ""
    return {"content": content, "tool_calls": [c for _, c in sorted(calls.items())]}, finish


def valid(call: dict) -> bool:
    try:
        args = json.loads(call["function"]["arguments"])
    except ValueError:
        return False
    return call["function"]["name"] in ("get_weather", "get_time") and isinstance(args.get("city"), str)


def main() -> None:
    if len(sys.argv) > 1 and not sys.argv[1].isdigit():
        raise SystemExit(__doc__)
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    model = model_id()
    res = {"runs": runs, "calls": [], "calls_streamed": [], "invalid": 0, "followup_ok": 0, "finish": [], "errors": 0}
    t0 = time.time()
    for _ in range(runs):
        for stream in (False, True):
            try:
                msg, finish = ask(model, QUESTION, stream)
                calls = msg.get("tool_calls") or []
                good = [c for c in calls if valid(c)]
                res["calls_streamed" if stream else "calls"].append(len(good))
                res["invalid"] += len(calls) - len(good)
                res["finish"].append(finish)
                if stream or not good:
                    continue
                follow = QUESTION + [{"role": "assistant", "content": msg.get("content") or "", "tool_calls": good}]
                for c in good:
                    city = json.loads(c["function"]["arguments"])["city"]
                    follow.append({"role": "tool", "tool_call_id": c["id"],
                                   "content": f"{city}: {RESULTS[c['function']['name'], 'tokyo' in city.lower()]}"})
                answer, _ = ask(model, follow, False)
                content = answer.get("content") or ""
                res["followup_ok"] += "Berlin" in content and "Tokyo" in content and not answer.get("tool_calls")
            except Exception as e:  # noqa: BLE001 - a probe reports every failure and goes on
                res["errors"] += 1
                res.setdefault("first_error", repr(e)[:200])
    res["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
