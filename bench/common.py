"""Shared helpers of the benchmark scripts (standard library only).

Environment:
  BENCH_URL       server, default http://127.0.0.1:8000
  BENCH_KEY       API key, if the server has one
  BENCH_TEXT_DIR  directory with *.py files used as prompt text, several separated by ':'.
                  Default: the standard library and site-packages of the running Python.

Prompt text: all *.py files of at least 2 KiB below BENCH_TEXT_DIR, sorted by path, joined with a header line per file. A
"slice" is a window of that text, so different slices are different prompts and the same slice is the same prompt in every run.
The published numbers used a directory with 467 MB of Python files. Token counts per character and the hit rate of the Engram
row cache depend on the text, so compare numbers only when they were measured with the same directory.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import sysconfig
import urllib.request

URL = os.environ.get("BENCH_URL", "http://127.0.0.1:8000").rstrip("/")
KEY = os.environ.get("BENCH_KEY", "")
HEADERS = {"Content-Type": "application/json", **({"Authorization": f"Bearer {KEY}"} if KEY else {})}
NO_THINKING = {"enable_thinking": False}

_text = {"files": None, "next": 0, "parts": [], "chars": 0, "joined": ""}


def _files() -> list[tuple[str, str]]:
    roots = os.environ.get("BENCH_TEXT_DIR")
    dirs = roots.split(":") if roots else [sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["purelib"]]
    out, seen = [], set()
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*.py"), recursive=True)):
            if f not in seen:
                seen.add(f)
                out.append((d, f))
    return out


def text(start: int, length: int) -> str:
    """Characters [start, start + length) of the prompt text; exits when the directory has too little text."""
    t = _text
    if t["files"] is None:
        t["files"] = _files()
    while t["chars"] < start + length and t["next"] < len(t["files"]):
        d, f = t["files"][t["next"]]
        t["next"] += 1
        try:
            if os.path.getsize(f) < 2048:
                continue
            with open(f, encoding="utf-8", errors="replace") as fh:
                body = fh.read()
        except OSError:
            continue
        t["parts"].append("# file: %s\n%s\n" % (os.path.relpath(f, d), body))
        t["chars"] += len(t["parts"][-1])
    if t["chars"] < start + length:
        sys.exit("not enough prompt text: %d characters needed, %d found - set BENCH_TEXT_DIR to a directory with more "
                 "*.py files" % (start + length, t["chars"]))
    if t["parts"]:
        t["joined"] += "".join(t["parts"])
        t["parts"] = []
    return t["joined"][start:start + length]


def request(path: str, body: dict | None = None, timeout: float = 3600):
    """Open a request (POST when there is a body) and return the response object."""
    data = json.dumps(body).encode() if body is not None else None
    return urllib.request.urlopen(urllib.request.Request(URL + path, data, HEADERS), timeout=timeout)


def get_json(path: str, body: dict | None = None, timeout: float = 3600):
    with request(path, body, timeout) as r:
        return json.load(r)


def model_id() -> str:
    return get_json("/v1/models", timeout=30)["data"][0]["id"]


def events(response):
    """Yield the decoded JSON objects of a server-sent event stream."""
    for line in response:
        line = line.strip()
        if line.startswith(b"data:") and line != b"data: [DONE]":
            yield json.loads(line[5:])


def percentile(values, q: float):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo = math.floor(k)
    hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 3)
