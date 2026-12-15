#!/usr/bin/env python3
"""run_suite.py run OUTDIR [--profile quick|full] [--container NAME] [--run-index N] - the whole benchmark with one command.
run_suite.py compare A/report.json B/report.json

run      checks that the server is idle, warms it up, starts the other scripts in a fixed order with fixed settings and writes
         OUTDIR/report.json, OUTDIR/report.md and the raw output of every step.
compare  prints the difference between two reports in percent.

Profiles:
  quick   decode with 1 and 16 streams, cold and cached prefill, 16 sessions with a shared document, tool calls
  full    quick, then 20 sessions with 5.4M unshared tokens, long-context questions, cold against cached logprobs
  smoke   tiny requests that only check this script; the numbers mean nothing

Repeat the suite with --run-index 1, 2, ... up to 4: every index uses other prompt text, so the caches filled by an earlier run do
not help a later one. Compare only reports with the same corpus fingerprint and the same profile.

The report contains hardware, driver, kernel, image and repository version. It contains no host name, path or address.
Run it on the server itself, with BENCH_TEXT_DIR from make-corpus.sh. BENCH_URL and BENCH_KEY work as in the other scripts.
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import time

import common

HERE = pathlib.Path(__file__).resolve().parent
SLICES_PER_RUN = 200  # text windows of 430000 characters reserved for one run index

# key, unit, name, better direction
METRICS = [
    ("decode_1", "tok/s", "Decode, 1 stream", "higher"),
    ("decode_16", "tok/s", "Decode, 16 streams, total", "higher"),
    ("prefill_cold", "tok/s", "Cold prefill, median of 3", "higher"),
    ("ttft_cold", "s", "Time to first token, cold, median of 3", "lower"),
    ("ttft_cached", "s", "Time to first token, same prompt again", "lower"),
    ("shared_turns_per_h", "turns/h", "16 users, shared document", "higher"),
    ("shared_ttft_p50", "s", "- time to first token p50", "lower"),
    ("shared_ttft_p95", "s", "- time to first token p95", "lower"),
    ("shared_uncached", "tokens", "- uncached tokens per turn", "lower"),
    ("shared_errors", "", "- failed requests", "lower"),
    ("toolcalls_ok", "of 5", "Tool calls, complete rounds", "higher"),
    ("unique_turns_per_h", "turns/h", "20 users, 5.4M unshared tokens", "higher"),
    ("unique_ttft_p50", "s", "- time to first token p50", "lower"),
    ("unique_ttft_p95", "s", "- time to first token p95", "lower"),
    ("unique_errors", "", "- failed requests", "lower"),
    ("preemptions", "", "Preemptions in both session loads", "lower"),
    ("qa_right", "of 200", "Long-context questions answered right", "higher"),
    ("kl_cached", "", "KL divergence, cold against cached", "lower"),
]


def sh(*cmd: str) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return p.stdout.strip() if p.returncode == 0 else ""


def first_match(path: str, pattern: str) -> str:
    try:
        m = re.search(pattern, pathlib.Path(path).read_text(), re.M)
    except OSError:
        return ""
    return m.group(1).strip() if m else ""


def corpus() -> str:
    """The same fingerprint as make-corpus.sh, or a note that other text is used."""
    root = os.environ.get("BENCH_TEXT_DIR", "")
    if not root or ":" in root:
        return "other text"
    lines = []
    files = [p for p in pathlib.Path(root).rglob("*.py") if p.is_file() and not p.is_symlink()]
    for p in sorted(files, key=lambda p: os.fsencode("./" + p.relative_to(root).as_posix())):
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(root).as_posix()}\n")
    got = hashlib.sha256(os.fsencode("".join(lines))).hexdigest()
    ref = (HERE / "corpus.sha256").read_text().split()[0]
    return got + (" (reference text)" if got == ref else " (not the reference text)")


def system(container: str) -> dict:
    gpu = sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit,pcie.link.gen.max,pcie.link.width.max",
             "--format=csv,noheader")
    info = {
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "gpus": gpu.splitlines(),
        "cpu": first_match("/proc/cpuinfo", r"^model name\s*:\s*(.+)$") or platform.processor(),
        "ram_gib": round(int(first_match("/proc/meminfo", r"^MemTotal:\s*(\d+)") or 0) / 2**20),
        "kernel": platform.release(),
        "repository": sh("git", "-C", str(HERE.parent), "describe", "--always", "--dirty", "--tags"),
        "corpus": corpus(),
    }
    if container:
        info["image_id"] = sh("docker", "inspect", "-f", "{{.Image}}", container)
        env = sh("docker", "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", container).splitlines()
        info["engine_env"] = sorted(e for e in env if e.startswith(("VLLM_DSV41_", "VLLM_KV_")) and "/" not in e)
        args = sh("docker", "inspect", "-f", "{{range .Args}}{{println .}}{{end}}", container).splitlines()
        keep = r"--(max-model-len|max-num-seqs|max-num-batched-tokens|kv-cache-memory(?:-bytes)?|long-prefill-token-threshold|prefill-schedule-interval|tensor-parallel-size)"
        info["engine_args"] = [" ".join(args[i:i + (1 if "=" in a else 2)]) for i, a in enumerate(args) if re.match(keep, a)]
    return info


def running() -> int:
    with common.request("/metrics", timeout=10) as r:
        text = r.read().decode()
    return int(sum(float(v) for v in re.findall(r"^vllm:num_requests_(?:running|waiting)(?:\{[^}]*\})? ([0-9.e+]+)$", text, re.M)))


class Suite:
    def __init__(self, out: pathlib.Path, smoke: bool):
        self.out, self.smoke, self.failed = out, smoke, []

    def step(self, name: str, script: str, *args: object) -> str:
        cmd = [sys.executable, str(HERE / script), *map(str, args)]
        print(f"== {name}", flush=True)
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        shown = " ".join([script] + [a.replace(str(self.out), "OUT") for a in map(str, args)])
        (self.out / f"{name}.log").write_text(f"$ {shown}\n{p.stdout}{p.stderr}", encoding="utf-8")
        if p.returncode:
            self.failed.append(name)
            print(f"   FAILED, see {name}.log")
        else:
            print(f"   {time.time() - t:.0f} s: {(p.stdout.strip().splitlines() or [''])[-1][:200]}", flush=True)
        return p.stdout


def number(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def median(values: list) -> float | None:
    return common.percentile(values, 0.5)


def run(a: argparse.Namespace) -> int:
    out = pathlib.Path(a.outdir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    if not 0 <= a.run_index <= 4:
        sys.exit("--run-index must be 0 to 4")
    common.model_id()  # fail early when the server is not there
    if running():
        sys.exit("the server is working on other requests; results would be wrong. Stop the other traffic first")
    out.mkdir(parents=True, exist_ok=True)
    smoke = a.profile == "smoke"
    s = Suite(out, smoke)
    base = 0 if smoke else a.run_index * SLICES_PER_RUN
    chars = ("--chars", 20000) if smoke else ()
    r: dict = {}
    info = system(a.container)

    s.step("00-warmup-prefill", "prefill.py", base, *chars)
    s.step("01-warmup-decode", "decode.py", "--streams", 16, "--max-tokens", 8 if smoke else 128, "--rounds", 1)

    n = ("--max-tokens", 8, "--rounds", 1) if smoke else ()
    t = s.step("10-decode-1", "decode.py", "--streams", 1, *(n or ("--max-tokens", 512, "--rounds", 3)))
    r["decode_1"] = number(r"total .*\(median ([0-9.]+)\)", t)
    t = s.step("11-decode-16", "decode.py", "--streams", 16, *(n or ("--max-tokens", 256, "--rounds", 4)))
    r["decode_16"] = number(r"total .*\(median ([0-9.]+)\)", t)

    cold = [s.step(f"2{i}-prefill-cold", "prefill.py", base + 2 + i, *chars, *(("--salt", f"suite-{time.time_ns()}") if i == 2 else ()))
            for i in range(3)]
    salt = re.search(r"salt=(\S+)", cold[2])
    again = s.step("23-prefill-cached", "prefill.py", base + 4, *chars, "--salt", salt.group(1) if salt else "missing")
    r["prefill_cold"] = median([number(r"([0-9.]+) uncached tok/s", c) for c in cold])
    r["ttft_cold"] = median([number(r"ttft=([0-9.]+)", c) for c in cold])
    r["ttft_cached"] = number(r"ttft=([0-9.]+)", again)

    def sessions(name: str, key: str, *args: object) -> None:
        s.step(name, "sessions.py", out / name, *args)
        try:
            d = json.loads((out / name / "summary.json").read_text())
        except (OSError, ValueError):
            return
        b = d["phase_b"]
        r.update({f"{key}_turns_per_h": b["turns_per_h"], f"{key}_ttft_p50": b["ttft_p50"], f"{key}_ttft_p95": b["ttft_p95"],
                  f"{key}_errors": b["errors"] + sum(x["errors"] for x in d["phase_a"])})
        if key == "shared":
            r["shared_uncached"] = b["uncached_per_request"]
        r["preemptions"] = r.get("preemptions", 0) + d["counters"].get("num_preemptions_total", 0)

    small = ("--users", 3, "--duration", 1, "--a-tokens", 8, "--doc-chars", 40000, "--min-chars", 10000)
    sessions("30-sessions-shared", "shared", *(small or ()) if smoke else ("--users", 16, "--duration", 300, "--offset", base + 10))
    t = s.step("40-toolcalls", "toolcalls.py", 5)
    r["toolcalls_ok"] = number(r'"followup_ok": (\d+)', t)

    if a.profile == "full" or smoke:
        sessions("50-sessions-unique", "unique", "--unique", *small if smoke else (
            "--users", 20, "--doc-chars", 1010000, "--a-tokens", 300, "--duration", 180, "--offset", base + 40))
        qa = ("--ctx", "10,10", "--per", 5) if smoke else ("--offset", (base + 110) * 430000)
        t = s.step("60-long-context-qa", "long_context_qa.py", "run", out / "qa.jsonl", *qa)
        r["qa_right"] = number(r": (\d+)/\d+", t)
        lp = ("--slice", base + 1, *chars, *(("--positions", 3) if smoke else ()))
        s.step("70-logprobs-cold", "logprobs.py", "dump", out / "lp-cold.json", *lp)
        s.step("71-logprobs-cached", "logprobs.py", "dump", out / "lp-cached.json", *lp)
        t = s.step("72-logprobs-compare", "logprobs.py", "cmp", out / "lp-cold.json", out / "lp-cached.json")
        r["kl_cached"] = number(r'"kl_mean": ([0-9.e-]+)', t)

    rep = {"profile": a.profile, "run_index": a.run_index, "system": info, "results": r, "failed_steps": s.failed}
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    md = [f"# Benchmark report ({a.profile}, run index {a.run_index})", "", "| | |", "|---|---|"]
    md += [f"| {k} | {'<br>'.join(v) if isinstance(v, list) else v} |" for k, v in info.items()]
    md += ["", "| Measurement | Result |", "|---|---|"]
    md += [f"| {name} | {r[k]:g} {unit} |" for k, unit, name, _ in METRICS if r.get(k) is not None]
    md += ["", "Failed steps: " + (", ".join(s.failed) or "none")]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    return 1 if s.failed else 0


def compare(a: argparse.Namespace) -> int:
    x, y = (json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in (a.a, a.b))
    for what, u, v in (("profile", x["profile"], y["profile"]), ("prompt text", x["system"]["corpus"], y["system"]["corpus"])):
        if u != v:
            print(f"warning: different {what}, the session and prefill results are not comparable")
    print("| Measurement | A | B | B against A |\n|---|---|---|---|")
    for k, unit, name, _ in METRICS:
        p, q = x["results"].get(k), y["results"].get(k)
        if p is not None and q is not None:
            print(f"| {name} ({unit}) | {p:g} | {q:g} | {f'{(q / p - 1) * 100:+.1f} %' if p else '-'} |".replace(" ()", ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("outdir")
    p.add_argument("--profile", choices=("quick", "full", "smoke"), default="quick")
    p.add_argument("--container", default="", help="name of the engine container, to record image and settings")
    p.add_argument("--run-index", type=int, default=0)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args()
    return run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
