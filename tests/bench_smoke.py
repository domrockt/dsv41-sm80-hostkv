#!/usr/bin/env python3
"""bench_smoke.py - run every script in bench/ against a small stand-in server. Checks the scripts, measures nothing."""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BENCH = pathlib.Path(__file__).resolve().parent.parent / "bench"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/metrics":
            self.send(b'vllm:prompt_tokens_total{engine="0"} 10\nvllm:num_preemptions_total{engine="0"} 0\n', "text/plain")
        else:
            self.send(json.dumps({"data": [{"id": "stand-in"}]}).encode(), "application/json")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/completions":
            top = {" a": -0.5, " b": -1.5, " c": -3.0}
            self.send(json.dumps({"choices": [{"text": " a", "logprobs": {"top_logprobs": [top]}}],
                                  "usage": {"prompt_tokens": len(body["prompt"]) // 4}}).encode(), "application/json")
            return
        prompt = body["messages"][0]["content"]
        calls, text = [], "Berlin 7 C, Tokyo 12 C"
        if body.get("tools") and body["messages"][-1]["role"] == "user":
            text = ""
            calls = [{"index": i, "id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps({"city": c})}}
                     for i, (n, c) in enumerate((n, c) for c in ("Berlin", "Tokyo") for n in ("get_weather", "get_time"))]
        asked = re.findall(r'Question: What item code does storage unit "([^"]+)" hold', prompt)
        if asked:
            text = re.search(r'unit "%s" holds item code (\d+)' % re.escape(asked[0]), prompt).group(1)
        if not body.get("stream"):
            msg = {"content": text, "tool_calls": calls}
            self.send(json.dumps({"choices": [{"message": msg, "finish_reason": "tool_calls" if calls else "stop"}]}).encode(),
                      "application/json")
            return
        n = len(prompt) // 4
        usage = {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": n // 2}}
        events = [{"choices": [{"delta": {"content": text, "tool_calls": calls}}], "usage": {**usage, "completion_tokens": 1}},
                  {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {**usage, "completion_tokens": body["max_tokens"]}}]
        self.send(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n", "text/event-stream")


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp, "text")
        src.mkdir()
        for i in range(80):
            (src / f"m{i:02d}.py").write_text("".join(f"def f{i}_{j}(x):\n    return x + {j}\n\n" for j in range(4000)))
        env = {**os.environ, "BENCH_URL": f"http://127.0.0.1:{server.server_port}", "BENCH_TEXT_DIR": str(src)}

        def run(name: str, expect: str, *args: str) -> None:
            nonlocal failed
            p = subprocess.run([sys.executable, str(BENCH / name), *args], env=env, cwd=tmp, capture_output=True, text=True, timeout=300)
            good = p.returncode == 0 and re.search(expect, p.stdout) is not None
            print(("ok   " if good else "FAIL ") + " ".join([name, *args]))
            if not good:
                failed += 1
                print(p.stdout[-1500:], p.stderr[-1500:])

        run("decode.py", r"DECODE streams=2", "--streams", "2", "--max-tokens", "8", "--rounds", "1")
        run("text_kinds.py", r"KIND all three[\s\S]*KIND prose +\| streams 3", "--streams", "1,3", "--max-tokens", "8", "--rounds", "1")
        run("long_decode.py", r"LONG DECODE DONE", "long.jsonl", "--levels", "2,1", "--doc-chars", "20000", "--control-levels", "2",
            "--control-chars", "8000", "--max-tokens", "8", "--rounds", "1")
        run("prefill.py", r"prompt_tokens=\d+ cached=\d+ ttft=", "1", "--chars", "20000", "--salt", "x")
        run("toolcalls.py", r'"calls": \[4\], "calls_streamed": \[4\], "invalid": 0, "followup_ok": 1', "1")
        small = ("--users", "3", "--duration", "1", "--a-tokens", "8", "--doc-chars", "40000", "--min-chars", "10000")
        run("sessions.py", r'PHASE B .*"errors": 0', "out1", *small)
        run("sessions.py", r'PHASE B .*"errors": 0', "out2", "--unique", *small)
        run("logprobs.py", r"3 positions, 0 without", "dump", "a.json", "--chars", "20000", "--slice", "1", "--positions", "3")
        run("logprobs.py", r'"kl_mean": 0.0,', "cmp", "a.json", "a.json")
        run("long_context_qa.py", r'"questions": 10', "build", "--ctx", "10,10", "--per", "5")
        run("long_context_qa.py", r"'single': '(\d+)/\1'", "run", "qa.jsonl", "--ctx", "10,10", "--per", "5")
        run("long_context_qa.py", r"10 common questions, right only in the first 0", "score", "qa.jsonl", "qa.jsonl")
        run("run_suite.py", r"Failed steps: none", "run", "suite-a", "--profile", "smoke")
        run("run_suite.py", r"Failed steps: none", "run", "suite-b", "--profile", "smoke", "--run-index", "1")
        run("run_suite.py", r"Decode, 1 stream .*%", "compare", "suite-a/report.json", "suite-b/report.json")
        report = json.loads(pathlib.Path(tmp, "suite-a", "report.json").read_text())
        missing = [k for k, v in report["results"].items() if v is None]
        if missing or len(report["results"]) != 18:
            failed += 1
            print("FAIL  suite report incomplete:", missing, len(report["results"]))
    server.shutdown()
    print("ALL BENCH SMOKE TESTS PASSED" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
