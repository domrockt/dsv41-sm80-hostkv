#!/usr/bin/env python3
"""CPU-only unit tests of the Engram lookahead prefetch v2 (no GPU, no engine, no model files).

In the image (the installed modules are tested):
  docker run --rm --entrypoint python3 dsv41-sm80-hostkv /opt/dsv41-sm80-hostkv/patches/engram/tests/test_engram_lookahead.py -v
Offline (host): LA_PY_DIR=<dir with engram_lookahead.py> LA_SO=<_dsv41_engram_rowstore.so> python test_engram_lookahead.py
Groups: A = pure Python (fake targets, fake request data), B = real row-store .so (fake row store on temp files),
C = patched vLLM modules (engram_hostfunc.build_lookahead / stats line, model_state hooks, vLLM field names).
"""
from __future__ import annotations

import ctypes
import dataclasses
import gc
import logging
import mmap
import os
import sys
import tempfile
import threading
import time
import tracemalloc
import types
import unittest
import weakref

import numpy as np

PKG = "vllm.models.deepseek_v41.common"
if os.environ.get("LA_PY_DIR"):
    sys.path.insert(0, os.environ["LA_PY_DIR"])
    import engram_lookahead as ela  # noqa: E402
    HAVE_VLLM = False
else:
    from vllm.models.deepseek_v41.common import engram_lookahead as ela  # noqa: E402
    HAVE_VLLM = True


def _so_path() -> str | None:
    p = os.environ.get("LA_SO")
    if p:
        return p
    if HAVE_VLLM:
        return os.path.join(os.path.dirname(ela.__file__), "_dsv41_engram_rowstore.so")
    return None


# --------------------------------------------------------------------------- helpers

class ListLog:
    """Minimal logger double: records (level, formatted message)."""

    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    def _add(self, level: str, msg: str, *args) -> None:
        with self.lock:
            self.records.append((level, msg % args if args else msg))

    def info(self, msg, *args):
        self._add("INFO", msg, *args)

    def warning(self, msg, *args):
        self._add("WARNING", msg, *args)

    def error(self, msg, *args):
        self._add("ERROR", msg, *args)

    def lines(self, needle: str = "") -> list[tuple[str, str]]:
        with self.lock:
            return [r for r in self.records if needle in r[1]]


class TokList(list):
    """A list that supports weak references (to prove who frees the engine's token list)."""


class Recorder:
    """Fake target: token ids are encoded as slot * 10**6 + position, so it can verify every position and
    its lookback tokens. Optionally blocks on a gate."""

    def __init__(self, ctx: int, gate: threading.Event | None = None, fail: int = 0) -> None:
        self.ctx = ctx
        self.gate = gate
        self.fail = fail
        self.lock = threading.Lock()
        self.seen: dict[int, list[int]] = {}
        self.calls = 0
        self.entered = threading.Event()
        self.bad: list[str] = []

    def __call__(self, arr: np.ndarray, c: int, n: int) -> int:
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(10)
        with self.lock:
            self.calls += 1
            if self.fail and self.calls <= self.fail:
                raise OSError("injected target failure")
            if arr.dtype != np.int32 or not arr.flags.c_contiguous or arr.shape[0] != c + n:
                self.bad.append(f"layout {arr.dtype} {arr.shape} c={c} n={n}")
            slot = int(arr[c]) // 10**6
            pos = (arr.astype(np.int64) % 10**6).tolist()
            first = pos[c]
            if pos != list(range(first - c, first + n)):
                self.bad.append(f"not contiguous: {pos[:5]}... c={c}")
            if c != min(first, self.ctx):
                self.bad.append(f"lookback c={c} for first position {first}")
            self.seen.setdefault(slot, []).extend(range(first, first + n))
        return n

    def positions(self, slot: int) -> list[int]:
        with self.lock:
            return list(self.seen.get(slot, []))


def toks(slot: int, n: int, cls=list):
    return cls(slot * 10**6 + i for i in range(n))


def make_la(target, chunks=1, **kw) -> ela.EngramLookahead:
    kw.setdefault("ctx_tokens", 3)
    kw.setdefault("piece_tokens", 1024)
    kw.setdefault("min_tokens", 256)
    kw.setdefault("log", ListLog())
    targets = target if isinstance(target, list) else [target]
    return ela.EngramLookahead(targets, chunks, **kw)


def step(la, rows):
    """rows: [(slot, computed, scheduled, prefilling)]"""
    a = np.array(rows, dtype=np.int64).reshape(-1, 4)
    la.step(a[:, 0].astype(np.intp), a[:, 1].astype(np.int32), a[:, 2].astype(np.int32), a[:, 3].astype(bool))


def stepw(la, rows):
    """step + let the prefetcher finish (the GPU time of a real prefill step is far longer than a prefetch);
    without the wait, parts the next step reaches are skipped as stale (tested separately)."""
    step(la, rows)
    assert la.wait_idle(), "prefetcher did not finish"


@dataclasses.dataclass
class FakeNewReq:  # the NewRequestData fields EngineHooks reads (names checked against vLLM in group C)
    req_id: str
    prefill_token_ids: list
    num_computed_tokens: int


@dataclasses.dataclass
class FakeBatch:  # the InputBatch fields EngineHooks reads (names checked against vLLM in group C)
    num_reqs: int
    idx_mapping_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    num_scheduled_tokens: np.ndarray
    is_prefilling_np: np.ndarray
    has_prefill: bool


class FakeEngine:
    """A miniature of the V1 GPU runner's request bookkeeping (RequestState / InputBatch), enough to drive
    EngineHooks through realistic schedules."""

    def __init__(self, hooks: ela.EngineHooks, max_reqs: int = 16) -> None:
        self.hooks = hooks
        self.free = list(range(max_reqs))
        self.slot: dict[str, int] = {}
        self.prefill_len: dict[str, int] = {}
        self.computed: dict[str, int] = {}

    def add(self, req_id: str, tokens: list, computed: int = 0) -> int:
        s = self.free.pop()
        self.slot[req_id] = s
        self.prefill_len[req_id] = len(tokens)
        self.computed[req_id] = computed
        self.hooks.on_add(s, FakeNewReq(req_id, tokens, computed))
        return s

    def remove(self, req_id: str) -> None:  # finish / abort / preempt: model_state.remove_request first
        self.hooks.on_remove(req_id)
        self.free.append(self.slot.pop(req_id))
        del self.prefill_len[req_id], self.computed[req_id]

    def run(self, sched: dict[str, int]) -> None:
        ids = list(sched)
        idx = np.array([self.slot[r] for r in ids], dtype=np.intp)
        plen = np.array([self.prefill_len[r] for r in ids], dtype=np.int32)
        comp = np.array([self.computed[r] for r in ids], dtype=np.int32)
        cpp = np.minimum(comp, plen)
        pre = cpp < plen
        n = np.array([sched[r] for r in ids], dtype=np.int32)
        self.hooks.on_step(FakeBatch(len(ids), idx, cpp, n, pre, bool(pre.any())))
        if self.hooks.la is not None:
            self.hooks.la.wait_idle()  # the step's GPU time
        for r in ids:
            self.computed[r] += sched[r]


def hooks_with(la_factory, env=None, log=None):
    log = log or ListLog()
    env = env if env is not None else {ela.ENV: "1"}
    h = ela.EngineHooks.create(la_factory, rank=0, log=log, env=env)
    return h, log


# =========================================================================== A: pure Python

class A1Settings(unittest.TestCase):
    def test_values(self):
        rs = ela.read_settings
        self.assertEqual(rs({}).chunks, 0)
        self.assertIn("not set", rs({}).off_reason)
        self.assertEqual(rs({ela.ENV: ""}).chunks, 0)
        self.assertEqual(rs({ela.ENV: "0"}), ela.Settings(0, 0, "advise", f"{ela.ENV}=0", ()))
        self.assertEqual(rs({ela.ENV: " 2 "}).chunks, 2)
        s = rs({ela.ENV: "17"})
        self.assertEqual((s.chunks, len(s.problems)), (16, 1))
        for bad in ("${LA:-0}", "abc", "1.5", "-1"):
            s = rs({ela.ENV: bad})
            self.assertEqual(s.chunks, 0, bad)
            self.assertEqual(s.problems, (s.off_reason,), bad)
            self.assertIn(repr(bad), s.off_reason)
        self.assertIn("unexpanded", rs({ela.ENV: "${LA:-0}"}).off_reason)
        s = rs({ela.ENV: "1", ela.ENV_MODE: "read"})
        self.assertEqual((s.mode, s.mode_name, s.problems), (2, "read", ()))
        s = rs({ela.ENV: "1", ela.ENV_MODE: "fast"})
        self.assertEqual((s.chunks, s.mode, len(s.problems)), (1, 0, 1))

    def test_exc_summary(self):
        def inner():
            raise KeyError("x")
        try:
            inner()
        except KeyError:
            s = ela.exc_summary()
        self.assertIn("KeyError", s)
        self.assertIn("inner", s)
        self.assertEqual(ela.exc_summary(None) if sys.exc_info()[1] is None else "unknown error", "unknown error")


class A2OnOffLines(unittest.TestCase):
    """Exactly one on/off line per rank, WARNING when the value was unusable."""

    def onoff(self, log):
        return [r for r in log.records if ": on," in r[1] or ": off (" in r[1]]

    def test_unset_is_info_off(self):
        h, log = hooks_with(lambda s: None, env={})
        self.assertIsNone(h)
        self.assertEqual(self.onoff(log), [("INFO", f"engram lookahead rank 0: off ({ela.ENV} is not set)")])

    def test_literal_placeholder_is_warning(self):
        h, log = hooks_with(lambda s: None, env={ela.ENV: "${LA:-0}"})
        self.assertIsNone(h)
        self.assertEqual(len(log.records), 1)
        lvl, msg = log.records[0]
        self.assertEqual(lvl, "WARNING")
        self.assertIn("'${LA:-0}' is not an integer", msg)

    def test_other_problem_logged_separately(self):
        h, log = hooks_with(lambda s: None, env={ela.ENV: "0", ela.ENV_MODE: "x"})
        self.assertIsNone(h)
        self.assertEqual([r[0] for r in log.records], ["WARNING", "INFO"])
        self.assertEqual(len(self.onoff(log)), 1)

    def test_build_failure_logged_once(self):
        def boom(s):
            raise RuntimeError("no stores")
        h, log = hooks_with(boom)
        self.assertIsNotNone(h)
        self.assertEqual(log.records, [])  # nothing until the first request
        for i in range(3):
            h.on_add(i, FakeNewReq(f"r{i}", toks(1, 5000), 0))
            h.on_step(FakeBatch(1, np.array([i]), np.array([0]), np.array([10]), np.array([True]), True))
            h.on_remove(f"r{i}")
        self.assertEqual(len(log.records), 1)
        lvl, msg = log.records[0]
        self.assertEqual(lvl, "WARNING")
        self.assertIn("off (build failed: RuntimeError: no stores", msg)
        self.assertIn("boom", msg)  # traceback summary

    def test_build_returning_none(self):
        calls = []
        h, log = hooks_with(lambda s: calls.append(s) or None)
        h.on_add(0, FakeNewReq("a", toks(1, 5000), 0))
        h.on_add(1, FakeNewReq("b", toks(1, 5000), 0))
        self.assertEqual(len(calls), 1)  # built once only
        self.assertIsNone(h.la)

    def test_create_never_raises(self):
        class BadEnv(dict):
            def get(self, *a):
                raise ValueError("broken env")
        log = ListLog()
        self.assertIsNone(ela.EngineHooks.create(lambda s: None, 3, log, env=BadEnv()))
        self.assertEqual(len(log.records), 1)
        self.assertIn("rank 3: off (set-up failed: ValueError: broken env", log.records[0][1])


class A3Prefetch(unittest.TestCase):
    def setUp(self):
        self.las = []

    def tearDown(self):
        for la in self.las:
            self.assertTrue(la.close())

    def la(self, target, **kw):
        la = make_la(target, **kw)
        self.las.append(la)
        return la

    def test_window_and_lookback(self):
        r = Recorder(ctx=3)
        la = self.la(r, chunks=2)
        la.add_request(0, "a", toks(0, 10000), 0)
        step(la, [(0, 0, 2048, 1)])  # chunk 0 runs now: prefetch [2048, 6144)
        self.assertTrue(la.wait_idle())
        self.assertEqual(r.positions(0), list(range(2048, 6144)))
        stepw(la, [(0, 2048, 2048, 1)])  # window grows by one chunk: [6144, 8192)
        stepw(la, [(0, 4096, 2048, 1)])  # [8192, 10000)
        self.assertTrue(la.wait_idle())
        self.assertEqual(sorted(r.positions(0)), list(range(2048, 10000)))
        step(la, [(0, 8192, 1808, 1)])  # last chunk: request dropped
        self.assertEqual(la.counters()["live"], 0)
        self.assertEqual(la.counters()["done"], 1)
        self.assertEqual(r.bad, [])

    def test_request_start_lookback(self):
        r = Recorder(ctx=3)
        la = self.la(r, chunks=1, min_tokens=1, piece_tokens=1)
        la.add_request(0, "a", toks(0, 20), 0)
        stepw(la, [(0, 0, 1, 1)])  # chunk of 1 token: prefetch position 1 with lookback 1
        stepw(la, [(0, 1, 1, 1)])
        stepw(la, [(0, 2, 1, 1)])
        stepw(la, [(0, 3, 1, 1)])
        self.assertTrue(la.wait_idle())
        self.assertEqual(r.positions(0), [1, 2, 3, 4])
        self.assertEqual(r.bad, [])  # c = min(position, ctx) checked by the recorder

    def test_prefix_cache_and_kv_tier_hit(self):
        """Tokens covered by num_computed_tokens at add time are never prefetched."""
        r = Recorder(ctx=3)
        la = self.la(r, chunks=4)
        la.add_request(0, "a", toks(0, 30000), 12288)  # e.g. 12288 tokens from prefix cache / nvmekv
        step(la, [(0, 12288, 4096, 1)])
        self.assertTrue(la.wait_idle())
        pos = r.positions(0)
        self.assertEqual(min(pos), 12288 + 4096)
        self.assertEqual(max(pos), min(30000, 16384 + 4 * 4096) - 1)
        # fully cached prompt (only the last token is recomputed): nothing to do, not even registered
        la.add_request(1, "b", toks(1, 30000), 29999)
        self.assertEqual(la.counters()["skip"], 1)
        step(la, [(1, 29999, 1, 1)])
        self.assertTrue(la.wait_idle())
        self.assertEqual(r.positions(1), [])

    def test_short_prompt_skipped(self):
        r = Recorder(ctx=3)
        la = self.la(r)
        la.add_request(0, "a", toks(0, 200), 0)
        step(la, [(0, 0, 100, 1)])
        self.assertTrue(la.wait_idle())
        self.assertEqual((r.calls, la.counters()["live"], la.counters()["skip"]), (0, 0, 1))

    def test_concurrent_prefills(self):
        r = Recorder(ctx=3)
        la = self.la(r, chunks=1)
        for s in range(4):
            la.add_request(s, f"r{s}", toks(s, 8000 + 1000 * s), 0)
        comp = [0] * 4
        for it in range(20):
            rows = []
            for s in range(4):
                total = 8000 + 1000 * s
                if comp[s] >= total:
                    continue
                sched = min(1000 + 250 * s, total - comp[s])
                rows.append((s, comp[s], sched, 1))
                comp[s] += sched
            rows.append((9, 50, 1, 0))  # a decode row of an unknown slot is ignored
            if len(rows) > 1:
                stepw(la, rows)
        self.assertTrue(la.wait_idle())
        for s in range(4):
            total, first = 8000 + 1000 * s, 1000 + 250 * s
            self.assertEqual(sorted(r.positions(s)), list(range(first, total)), s)
        self.assertEqual(r.bad, [])
        self.assertEqual(la.counters()["live"], 0)

    def test_abort_mid_prefill_cancels_and_frees(self):
        gate = threading.Event()
        r = Recorder(ctx=3, gate=gate)
        la = self.la(r, chunks=8, piece_tokens=512)
        tl = TokList(toks(0, 100000))
        ref = weakref.ref(tl)
        la.add_request(0, "a", tl, 0)
        del tl
        step(la, [(0, 0, 2048, 1)])  # queues [2048, 18432) = 32 pieces
        self.assertTrue(r.entered.wait(5))  # the thread is inside the first piece now
        la.remove_request("a")  # abort: the engine thread drops the state ...
        gc.collect()
        self.assertIsNone(ref(), "the lookahead thread must not keep the engine's token list alive")
        gate.set()
        self.assertTrue(la.wait_idle())
        c = la.counters()
        self.assertEqual((c["live"], c["removed"]), (0, 1))
        self.assertEqual(r.calls, 1)  # only the piece that was already running
        self.assertEqual(c["cancel"], 16384 - 512)
        self.assertEqual(la._by_id, {})

    def test_preempt_and_resume(self):
        r = Recorder(ctx=3)
        la = self.la(r, chunks=1)
        la.add_request(3, "a", toks(0, 6000), 0)
        stepw(la, [(3, 0, 2000, 1)])
        la.remove_request("a")  # preempted (finish_requests -> model_state.remove_request)
        self.assertEqual(la.counters()["live"], 0)
        resumed = toks(0, 6050)  # prompt + 50 generated tokens: all are prefill tokens on resume
        la.add_request(5, "a", resumed, 4000)  # different slot; 4000 tokens still in the prefix cache
        self.assertEqual(la.counters()["live"], 1)
        stepw(la, [(5, 4000, 1500, 1)])
        self.assertEqual(r.positions(0), list(range(2000, 4000)) + list(range(5500, 6050)))
        self.assertEqual(r.bad, [])

    def test_slot_reuse_cancels_old(self):
        gate = threading.Event()
        r = Recorder(ctx=3, gate=gate)
        la = self.la(r, chunks=4, piece_tokens=512)
        la.add_request(0, "a", toks(0, 50000), 0)
        step(la, [(0, 0, 2048, 1)])
        self.assertTrue(r.entered.wait(5))
        la.add_request(0, "b", toks(1, 3000), 0)  # slot reused without a remove (defensive)
        self.assertEqual(la._by_id, {"b": 0})
        gate.set()
        self.assertTrue(la.wait_idle())
        self.assertEqual(r.positions(0), list(range(2048, 2560)))  # only the running piece

    def test_same_request_new_slot(self):
        r = Recorder(ctx=3)
        la = self.la(r, chunks=1)
        la.add_request(0, "a", toks(0, 5000), 0)
        la.add_request(1, "a", toks(1, 5000), 0)  # streaming re-add / missed remove: old slot forgotten
        self.assertEqual((la.counters()["live"], la._by_id), (1, {"a": 1}))

    def test_prefill_every_4th_step(self):
        """--prefill-schedule-interval 4: decode-only steps in between have has_prefill False."""
        r = Recorder(ctx=3)
        h, log = hooks_with(lambda s: self.la(r, chunks=1))
        eng = FakeEngine(h)
        eng.add("d0", toks(9, 300))
        eng.run({"d0": 300})  # d0 decodes from now on
        eng.add("p", toks(1, 9000))
        done = 0
        for it in range(40):
            sched = {"d0": 1}
            if it % 4 == 0 and done < 9000:
                sched["p"] = min(2048, 9000 - done)
                done += sched["p"]
            eng.run(sched)
        self.assertTrue(h.la.wait_idle())
        self.assertEqual(sorted(r.positions(1)), list(range(2048, 9000)))
        self.assertEqual(h.la.counters()["live"], 0)

    def test_queue_bounded_drops_oldest(self):
        gate = threading.Event()
        r = Recorder(ctx=3, gate=gate)
        la = self.la(r, chunks=1, max_queue=4, piece_tokens=100000)
        for s in range(10):
            la.add_request(s, f"r{s}", toks(s, 100000), 0)
        step(la, [(0, 0, 1000, 1)])
        self.assertTrue(r.entered.wait(5))  # the thread holds one range (blocked in the target)
        for k in range(1, 10):
            step(la, [(s, 1000 * k, 1000, 1) for s in range(10)])
        c = la.counters()
        self.assertLessEqual(c["queue"], 4)
        self.assertGreater(c["dropped"], 0)
        self.assertEqual(c["rng"] - c["dropped"], c["queue"] + 1)  # + the range the thread holds
        gate.set()
        self.assertTrue(la.wait_idle())

    def test_stale_parts_skipped(self):
        gate = threading.Event()
        r = Recorder(ctx=3, gate=gate)
        la = self.la(r, chunks=4, piece_tokens=1000)
        la.add_request(0, "a", toks(0, 40000), 0)
        step(la, [(0, 0, 1000, 1)])  # queues [1000, 5000)
        self.assertTrue(r.entered.wait(5))  # thread inside piece [1000, 2000)
        step(la, [(0, 1000, 3000, 1)])  # engine already runs [1000, 4000): [2000, 4000) is stale now
        gate.set()
        self.assertTrue(la.wait_idle())
        pos = r.positions(0)
        self.assertEqual(pos, list(range(1000, 2000)) + list(range(4000, 16000)))
        self.assertEqual(la.counters()["stale"], 2000)

    def test_rewind_after_invalid_kv_blocks(self):
        r = Recorder(ctx=3)
        la = self.la(r, chunks=1)
        la.add_request(0, "a", toks(0, 20000), 0)
        stepw(la, [(0, 0, 4000, 1)])  # [4000, 8000)
        stepw(la, [(0, 4000, 4000, 1)])  # [8000, 12000)
        stepw(la, [(0, 1000, 4000, 1)])  # KV load failed: recompute from 1000 (rows are warm): nothing new
        stepw(la, [(0, 5000, 4000, 1)])  # [12000, 13000)
        self.assertEqual(r.positions(0), list(range(4000, 13000)))
        self.assertEqual(r.bad, [])

    def test_kv_tier_load_failure_below_start(self):
        """Tokens announced as cached at add time but recomputed after a failed KV load are prefetched then."""
        r = Recorder(ctx=3)
        la = self.la(r, chunks=1)
        la.add_request(0, "a", toks(0, 20000), 12000)
        stepw(la, [(0, 12000, 2000, 1)])  # [14000, 16000)
        stepw(la, [(0, 2000, 2000, 1)])  # invalid blocks: recompute from 2000 -> [4000, 6000)
        stepw(la, [(0, 4000, 2000, 1)])  # [6000, 8000)
        self.assertEqual(r.positions(0), list(range(14000, 16000)) + list(range(4000, 8000)))

    def test_target_error_logged_once_then_breaker(self):
        r = Recorder(ctx=3, fail=10**6)
        log = ListLog()
        la = self.la(r, chunks=1, max_errors=3, log=log, rank=2)
        for s in range(5):
            la.add_request(s, f"r{s}", toks(s, 5000), 0)
            step(la, [(s, 0, 1000, 1)])
            la.wait_idle()
        w = log.lines("lookahead thread failed")
        self.assertEqual(len(w), 1)
        self.assertEqual(w[0][0], "WARNING")
        self.assertIn("rank 2", w[0][1])
        self.assertIn("OSError: injected target failure", w[0][1])
        self.assertIn("test_engram_lookahead.py", w[0][1])  # traceback summary
        self.assertEqual(len(log.lines("switched off after 3 errors")), 1)
        self.assertTrue(la.off)
        self.assertEqual(la.counters()["err"], 3)
        deadline = time.monotonic() + 5
        while la.thread_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(la.thread_alive())
        la.add_request(9, "z", toks(9, 5000), 0)  # off: a no-op
        self.assertEqual(la.counters()["live"], 0)

    def test_transient_error_forgets_request_only(self):
        r = Recorder(ctx=3, fail=1)
        la = self.la(r, chunks=1)
        la.add_request(0, "a", toks(0, 9000), 0)
        step(la, [(0, 0, 1000, 1)])
        self.assertTrue(la.wait_idle())
        self.assertEqual((la.counters()["err"], la.counters()["live"]), (1, 0))
        la.add_request(1, "b", toks(1, 9000), 0)
        step(la, [(1, 0, 1000, 1)])
        self.assertTrue(la.wait_idle())
        self.assertEqual(r.positions(1), list(range(1000, 2000)))
        self.assertFalse(la.off)

    def test_hook_errors_never_raise(self):
        r = Recorder(ctx=3)
        log = ListLog()
        la = self.la(r, log=log)
        h, _ = hooks_with(lambda s: la)
        h.on_add(0, FakeNewReq("a", toks(0, 5000), 0))
        h.on_add(1, object())  # no fields at all
        h.on_step(types.SimpleNamespace(has_prefill=True, num_reqs=1))  # missing arrays
        h.on_step(types.SimpleNamespace(has_prefill=True, num_reqs=1))
        self.assertEqual(len(log.lines("add_request failed")), 1)
        self.assertEqual(len(log.lines("step failed")), 1)
        self.assertEqual(la.counters()["err"], 3)
        self.assertIn("AttributeError", log.lines("step failed")[0][1])

    def test_state_bounded_under_churn(self):
        la = self.la(lambda arr, c, n: n, chunks=2)  # a target that keeps nothing
        h, _ = hooks_with(lambda s: la)
        eng = FakeEngine(h, max_reqs=8)
        tracemalloc.start()
        base = None
        for i in range(3000):
            rid = f"q{i}"
            eng.add(rid, toks(i % 50, 3000 + (i % 7) * 100), (i % 3) * 512)
            eng.run({rid: 1024})
            if i % 2:
                eng.run({rid: 1024})
            eng.remove(rid)  # abort (odd) or finish after 1-2 chunks
            if i == 500:
                la.wait_idle()
                gc.collect()
                base = tracemalloc.get_traced_memory()[0]
        la.wait_idle()
        gc.collect()
        grown = tracemalloc.get_traced_memory()[0] - base
        tracemalloc.stop()
        c = la.counters()
        self.assertEqual((c["live"], c["queue"], len(la._by_id)), (0, 0, 0))
        self.assertLess(grown, 256 * 1024, f"per-request state leaks: +{grown} bytes")

    def test_close_cancels_running_call(self):
        cancel_calls = []
        stuck = threading.Event()

        def target(arr, c, n):
            stuck.set()
            while not cancel_calls or cancel_calls[-1] != 1:  # a C call that honours ers_la_cancel
                time.sleep(0.001)
            return 0

        la = make_la(target, cancel=cancel_calls.append)
        la.add_request(0, "a", toks(0, 9000), 0)
        step(la, [(0, 0, 1000, 1)])
        self.assertTrue(stuck.wait(5))
        t0 = time.monotonic()
        self.assertTrue(la.close(timeout=2))
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(cancel_calls, [1, 0])
        self.assertTrue(la.off)
        la.add_request(0, "b", toks(0, 9000), 0)
        step(la, [(0, 0, 1000, 1)])  # after close: no-ops
        self.assertFalse(la.thread_alive())

    def test_untrack_long_token_list(self):
        seen = []
        la = self.la(Recorder(ctx=3), untrack=seen.append)
        lst = toks(0, 5000)
        la.add_request(0, "a", lst, 0)
        la.add_request(1, "b", toks(1, 100), 0)  # skipped (short): not touched
        la.add_request(2, "c", TokList(toks(2, 5000)), 0)  # not a plain list: not touched
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], lst)

    def test_daemon_thread(self):
        la = self.la(Recorder(ctx=3))
        self.assertTrue(la._thread.daemon)
        self.assertTrue(la._thread.name.startswith("engram-lookahead"))

    def test_step_ignores_non_prefill_and_unknown(self):
        r = Recorder(ctx=3)
        la = self.la(r)
        la.add_request(0, "a", toks(0, 5000), 0)
        step(la, [(0, 0, 1000, 0)])  # not prefilling
        step(la, [(7, 0, 1000, 1)])  # unknown slot
        step(la, [(0, 6000, 1, 1)])  # beyond the prompt (decode positions): dropped as done
        self.assertTrue(la.wait_idle())
        self.assertEqual(r.calls, 0)
        self.assertEqual(la.counters()["live"], 0)


# =========================================================================== B: real row-store .so

def _rand_hash_params(rng, num_layers=2, max_ngram=4, heads=8, vocab=129280, cvocab=100000):
    bound = (np.iinfo(np.int64).max // cvocab) // 2
    mult = rng.integers(0, bound, (num_layers, max_ngram), dtype=np.int64) * 2 + 1
    cols = (max_ngram - 1) * heads
    primes = rng.integers(200000, 900000, (num_layers, cols), dtype=np.int64) | 1
    offsets = np.zeros((num_layers, cols), dtype=np.int64)
    for li in range(num_layers):
        offsets[li] = np.concatenate([[0], np.cumsum(primes[li])[:-1]])
    token_map = rng.integers(0, cvocab, vocab).astype(np.int32)
    return token_map, int(token_map[1]), mult, primes, offsets


class _So:
    lib = None

    @classmethod
    def get(cls):
        if cls.lib is None:
            p = _so_path()
            if not p or not os.path.exists(p):
                raise unittest.SkipTest(f"row-store .so not found ({p})")
            lib = ctypes.CDLL(p)
            P, I32, I64, U32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32
            lib.ers_la_version.restype = I32
            lib.ers_la_hasher_new.argtypes = [P, I64, I64, I64, I32, I32, I32, P, P, P]
            lib.ers_la_hasher_new.restype = P
            lib.ers_la_hasher_free.argtypes = [P]
            lib.ers_la_hash.argtypes, lib.ers_la_hash.restype = [P, P, I64, I64, I32, I32, I32, P], I32
            lib.ers_la_prefetch_tokens.argtypes = [P, P, P, I64, I64, I32, I32, I32, I32]
            lib.ers_la_prefetch_tokens.restype = I64
            lib.ers_la_stats.argtypes = [P, P, I32]
            lib.ers_la_cancel.argtypes = [I32]
            lib.ers_open.argtypes = [I32, I32, I32, I32, I64, I64, I32, U32, ctypes.c_char_p, I32]
            lib.ers_open.restype = P
            lib.ers_add_segment.argtypes = [P, ctypes.c_char_p, ctypes.c_char_p, I64, I64, I64, ctypes.c_char_p, I32]
            lib.ers_finalize.argtypes = [P, ctypes.c_char_p, I32]
            lib.ers_lookup_sync.argtypes, lib.ers_lookup_sync.restype = [P, P, I64, P, P], I32
            lib.ers_close.argtypes = [P]
            cls.lib = lib
        return cls.lib


def new_hasher(lib, token_map, pad, mult, primes, offsets, dead):
    L, G = mult.shape
    H = primes.shape[1] // (G - 1)
    h = lib.ers_la_hasher_new(token_map.ctypes.data, token_map.shape[0], pad, dead, L, G, H, mult.ctypes.data,
                              primes.ctypes.data, offsets.ctypes.data)
    assert h
    return h


class B1HashTwin(unittest.TestCase):
    def test_cpp_equals_reference(self):
        lib = _So.get()
        self.assertEqual(lib.ers_la_version(), 2)
        rng = np.random.default_rng(7)
        dead = 129264
        for (L, G, H) in ((2, 4, 8), (1, 3, 5), (3, 5, 4)):
            tmap, pad, mult, primes, offsets = _rand_hash_params(rng, L, G, H)
            h = new_hasher(lib, tmap, pad, mult, primes, offsets, dead)
            try:
                tokens = rng.integers(0, tmap.shape[0], 5000).astype(np.int32)
                tokens[rng.integers(0, 5000, 60)] = dead  # image sentinels break n-grams
                tokens[100:104] = dead
                cols = (G - 1) * H
                for start, end in ((0, 1), (0, 7), (1, 9), (2, 3), (3, 400), (1000, 3071), (4990, 5000)):
                    c = min(start, G - 1)
                    seg = np.ascontiguousarray(tokens[start - c:end])
                    for li in range(L):
                        for col0, nc in ((0, cols), (H, H), (cols - 3, 3), (1, 1)):
                            out = np.full((end - start, nc), -7, dtype=np.int32)
                            self.assertEqual(lib.ers_la_hash(h, seg.ctypes.data, c, end - start, li, col0, nc,
                                                             out.ctypes.data), 0)
                            ref = ela.reference_hash(tokens, start, end, token_map=tmap, pad_id=pad,
                                                     multipliers=mult, primes=primes, offsets=offsets, layer=li,
                                                     col0=col0, ncols=nc, dead_token=dead)
                            np.testing.assert_array_equal(out, ref, err_msg=f"L{L}G{G}H{H} [{start},{end}) l{li} c{col0}+{nc}")
                # bad arguments are rejected, not crashed on
                out = np.empty((4, cols), dtype=np.int32)
                self.assertEqual(lib.ers_la_hash(h, tokens.ctypes.data, 0, 4, L, 0, cols, out.ctypes.data), -1)
                self.assertEqual(lib.ers_la_hash(h, tokens.ctypes.data, 0, 4, 0, 1, cols, out.ctypes.data), -1)
                self.assertEqual(lib.ers_la_hash(h, tokens.ctypes.data, -1, 4, 0, 0, cols, out.ctypes.data), -1)
            finally:
                lib.ers_la_hasher_free(h)

    def test_hasher_new_rejects_bad_params(self):
        lib = _So.get()
        rng = np.random.default_rng(1)
        tmap, pad, mult, primes, offsets = _rand_hash_params(rng)
        bad = primes.copy()
        bad[0, 3] = 0
        self.assertFalse(lib.ers_la_hasher_new(tmap.ctypes.data, tmap.shape[0], pad, -1, 2, 4, 8, mult.ctypes.data,
                                               bad.ctypes.data, offsets.ctypes.data))
        self.assertFalse(lib.ers_la_hasher_new(tmap.ctypes.data, tmap.shape[0], pad, -1, 2, 1, 8, mult.ctypes.data,
                                               primes.ctypes.data, offsets.ctypes.data))


class FakeTable:
    """A fake Engram shard on temp files: rows of row_bytes (weights) + scale rows, split in segments."""

    def __init__(self, tmp, rows=60000, row_bytes=256, scale_bytes=8, nseg=3, vocab_start=1000):
        self.rb, self.sb = row_bytes, scale_bytes
        self.v0, self.v1 = vocab_start, vocab_start + rows
        bounds = np.linspace(self.v0, self.v1, nseg + 1).astype(int)
        self.segments = []
        rng = np.random.default_rng(3)
        for k in range(nseg):
            g0, g1 = int(bounds[k]), int(bounds[k + 1])
            off = 5 * k  # file_row_off: rows before the segment's first row in its file
            w = os.path.join(tmp, f"w{k}.bin")
            s = os.path.join(tmp, f"s{k}.bin")
            with open(w, "wb") as f:
                f.write(rng.integers(0, 255, (off + g1 - g0) * row_bytes, dtype=np.uint8).tobytes())
            with open(s, "wb") as f:
                f.write(rng.integers(1, 255, (off + g1 - g0) * scale_bytes, dtype=np.uint8).tobytes())
            self.segments.append((w, s, g0, g1, off))

    def pages(self, ids: np.ndarray) -> set:
        out = set()
        for i in ids.ravel().tolist():
            if not (self.v0 <= i < self.v1):
                continue
            for k, (w, s, g0, g1, off) in enumerate(self.segments):
                if g0 <= i < g1:
                    o = (i - g0 + off) * self.rb
                    for p in range(o // 4096, (o + self.rb - 1) // 4096 + 1):
                        out.add((k, p))
        return out

    def evict(self):
        for w, *_ in self.segments:
            fd = os.open(w, os.O_RDONLY)
            os.fsync(fd)  # dirty pages are not dropped
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)

    def resident(self, pages: set) -> float:
        """Fraction of `pages` ((segment, page) pairs) in the page cache (mincore on a PROT_READ mapping)."""
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        by_seg: dict[int, list[int]] = {}
        for k, p in pages:
            by_seg.setdefault(k, []).append(p)
        hit = 0
        for k, plist in by_seg.items():
            w = self.segments[k][0]
            size = os.path.getsize(w)
            fd = os.open(w, os.O_RDONLY)
            try:
                addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
                assert addr not in (None, ctypes.c_void_p(-1).value), ctypes.get_errno()
                vec = (ctypes.c_ubyte * ((size + 4095) // 4096))()
                try:
                    assert libc.mincore(addr, size, vec) == 0, ctypes.get_errno()
                finally:
                    libc.munmap(addr, size)
                hit += sum(vec[p] & 1 for p in plist)
            finally:
                os.close(fd)
        return hit / max(1, len(pages))


def open_store(lib, t: FakeTable, valid_heads=6, part_heads=8):
    err = ctypes.create_string_buffer(512)
    flags = 2 | 8  # FADV_RANDOM | SCALES_RAM (engram_hostfunc.flags_from_env without NOWAIT/MLOCK)
    s = lib.ers_open(t.rb, t.sb, valid_heads, part_heads, t.v0, t.v1, 2, flags, err, 512)
    assert s, err.value
    for w, sc, g0, g1, off in t.segments:
        assert lib.ers_add_segment(s, w.encode(), sc.encode(), g0, g1, off, err, 512) == 0, err.value
    assert lib.ers_finalize(s, err, 512) == 0, err.value
    return s


class B2FakeRowStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _So.get()
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("LA_TEST_TMP"))
        cls.table = FakeTable(cls.tmp.name)
        rng = np.random.default_rng(11)
        # hash ids land in [0, 70000): partly below/inside/above this rank's rows [1000, 61000)
        cls.tmap, cls.pad, cls.mult, cls.primes, cls.offsets = _rand_hash_params(rng, 2, 4, 8)
        cls.primes[:] = 2003
        cls.offsets[:] = np.arange(24, dtype=np.int64)[None, :] * 2003
        cls.h = new_hasher(cls.lib, cls.tmap, cls.pad, cls.mult, cls.primes, cls.offsets, 129264)
        cls.tokens = rng.integers(0, cls.tmap.shape[0], 20000).astype(np.int32)

    @classmethod
    def tearDownClass(cls):
        cls.lib.ers_la_hasher_free(cls.h)
        cls.tmp.cleanup()

    def ids(self, a, b, layer, col0, nc):
        return ela.reference_hash(self.tokens, a, b, token_map=self.tmap, pad_id=self.pad, multipliers=self.mult,
                                  primes=self.primes, offsets=self.offsets, layer=layer, col0=col0, ncols=nc,
                                  dead_token=129264)

    def test_pages_match_independent_mapping(self):
        s = open_store(self.lib, self.table)
        try:
            ncalls = 0
            for mode in (0, 1, 2):
                # <= 170 tokens x 6 ids = one batch of kLaIdsBatch ids: the distinct page count is exact
                for (a, b, li, col0) in ((0, 170, 0, 6), (3000, 3170, 1, 18), (19990, 20000, 0, 0), (1, 2, 1, 0)):
                    c = min(a, 3)
                    seg = np.ascontiguousarray(self.tokens[a - c:b])
                    got = self.lib.ers_la_prefetch_tokens(s, self.h, seg.ctypes.data, c, b - a, li, col0, 6, mode)
                    self.assertEqual(got, len(self.table.pages(self.ids(a, b, li, col0, 6))), (mode, a, b, li, col0))
                    ncalls += 1
                # several batches: pages are deduplicated per batch, so the total is >= the distinct count
                a, b = 3000, 5048
                seg = np.ascontiguousarray(self.tokens[a - 3:b])
                got = self.lib.ers_la_prefetch_tokens(s, self.h, seg.ctypes.data, 3, b - a, 1, 18, 6, mode)
                ids = self.ids(a, b, 1, 18, 6)
                self.assertGreaterEqual(got, len(self.table.pages(ids)))
                self.assertLessEqual(got, int(((ids >= self.table.v0) & (ids < self.table.v1)).sum()))
                ncalls += 1
            st = (ctypes.c_uint64 * 5)()
            self.lib.ers_la_stats(s, st, 5)
            self.assertEqual(st[0], ncalls)
            self.assertEqual(st[4], 0)
            # bad arguments
            seg = np.ascontiguousarray(self.tokens[:100])
            self.assertEqual(self.lib.ers_la_prefetch_tokens(s, self.h, seg.ctypes.data, 0, 100, 0, 0, 5, 0), -1)
            self.assertEqual(self.lib.ers_la_prefetch_tokens(s, self.h, seg.ctypes.data, 0, 100, 0, 0, 6, 3), -1)
            self.assertEqual(self.lib.ers_la_prefetch_tokens(None, self.h, seg.ctypes.data, 0, 100, 0, 0, 6, 0), -1)
        finally:
            self.lib.ers_close(s)

    def test_prefetch_makes_pages_resident(self):
        s = open_store(self.lib, self.table)
        try:
            a, b = 6000, 9000
            pages = self.table.pages(self.ids(a, b, 1, 6, 6))
            for mode in (2, 0):
                self.table.evict()
                before = self.table.resident(pages)
                seg = np.ascontiguousarray(self.tokens[a - 3:b])
                self.assertGreater(self.lib.ers_la_prefetch_tokens(s, self.h, seg.ctypes.data, 3, b - a, 1, 6, 6, mode), 0)
                deadline = time.monotonic() + 3
                after = self.table.resident(pages)
                while after < 0.99 and time.monotonic() < deadline:  # mode 0 is asynchronous
                    time.sleep(0.02)
                    after = self.table.resident(pages)
                if before > 0.5:
                    self.skipTest(f"page cache eviction not effective here (resident before: {before:.0%})")
                self.assertGreaterEqual(after, 0.99, f"mode {mode}: {before:.0%} -> {after:.0%}")
        finally:
            self.lib.ers_close(s)

    def test_cancel_cuts_call(self):
        s = open_store(self.lib, self.table)
        try:
            seg = np.ascontiguousarray(self.tokens[:2000])
            self.lib.ers_la_cancel(1)
            self.assertEqual(self.lib.ers_la_prefetch_tokens(s, self.h, seg.ctypes.data, 0, 2000, 0, 0, 6, 0), 0)
            self.lib.ers_la_cancel(0)
            st = (ctypes.c_uint64 * 5)()
            self.lib.ers_la_stats(s, st, 5)
            self.assertEqual((st[0], st[4]), (1, 1))
            self.assertGreater(self.lib.ers_la_prefetch_tokens(s, self.h, seg.ctypes.data, 0, 2000, 0, 0, 6, 0), 0)
        finally:
            self.lib.ers_la_cancel(0)
            self.lib.ers_close(s)

    def test_close_waits_for_running_call(self):
        """ers_close while another thread is inside ers_la_prefetch_tokens: no crash, the call is cut short."""
        for _ in range(20):
            s = open_store(self.lib, self.table)
            big = np.ascontiguousarray(np.tile(self.tokens, 10))  # 200k tokens, mode 2 (blocking reads)
            res = []
            go = threading.Event()

            def call():
                go.set()
                res.append(self.lib.ers_la_prefetch_tokens(s, self.h, big.ctypes.data, 0, big.shape[0], 0, 0, 6, 2))

            th = threading.Thread(target=call)
            th.start()
            go.wait(5)
            time.sleep(0.02)  # the call (~1 s of blocking reads) is running now
            self.lib.ers_close(s)  # sets closing, waits for the call to leave
            th.join(10)
            self.assertFalse(th.is_alive())
            self.assertEqual(len(res), 1)
            self.assertGreaterEqual(res[0], 0)

    def test_lookup_path_unchanged(self):
        s = open_store(self.lib, self.table)
        try:
            T, vh, part = 64, 6, 8
            ids = np.random.default_rng(5).integers(0, 70000, (T, vh)).astype(np.int32)
            w = np.zeros((T * part, self.table.rb), np.uint8)
            sc = np.zeros((T * part, self.table.sb), np.uint8)
            self.assertEqual(self.lib.ers_lookup_sync(s, ids.ctypes.data, T, w.ctypes.data, sc.ctypes.data), 0)
            for t in range(T):
                for hh in range(part):
                    row = w[t * part + hh]
                    i = int(ids[t, hh]) if hh < vh else -1
                    if not (self.table.v0 <= i < self.table.v1):
                        self.assertFalse(row.any())
                        continue
                    for wpath, _, g0, g1, off in self.table.segments:
                        if g0 <= i < g1:
                            with open(wpath, "rb") as f:
                                f.seek((i - g0 + off) * self.table.rb)
                                self.assertEqual(row.tobytes(), f.read(self.table.rb))
        finally:
            self.lib.ers_close(s)


# =========================================================================== C: patched vLLM modules

def _need_vllm():
    if not HAVE_VLLM:
        raise unittest.SkipTest("vLLM modules not importable here (offline mode)")


class C1VllmFields(unittest.TestCase):
    """Every engine field the hooks rely on exists in this vLLM (names are not guessed)."""

    def test_input_batch_and_new_request_fields(self):
        _need_vllm()
        from vllm.v1.core.sched.output import NewRequestData
        from vllm.v1.worker.gpu.input_batch import InputBatch

        ib = {f.name for f in dataclasses.fields(InputBatch)}
        for name in (f.name for f in dataclasses.fields(FakeBatch)):
            self.assertIn(name, ib)
        nr = {f.name for f in dataclasses.fields(NewRequestData)}
        for name in (f.name for f in dataclasses.fields(FakeNewReq)):
            self.assertIn(name, nr)

    def test_model_runner_calls_model_state_remove_before_free(self):
        _need_vllm()
        import inspect

        from vllm.v1.worker.gpu import model_runner as mr
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        self.assertTrue(callable(getattr(DefaultModelState, "remove_request", None)))
        src = inspect.getsource(mr.GPUModelRunner._remove_request)
        self.assertLess(src.index("self.model_state.remove_request(req_id)"), src.index("self.req_states.remove_request"))
        fin = inspect.getsource(mr.GPUModelRunner.finish_requests)
        self.assertIn("preempted_req_ids", fin)  # preempted requests go through _remove_request too
        rs = inspect.getsource(mr.GPUModelRunner.update_requests)
        self.assertIn("num_computed_prefill_tokens", rs)

    def test_patched_model_state(self):
        _need_vllm()
        import importlib.util
        import inspect

        spec = importlib.util.find_spec("vllm.models.deepseek_v41.nvidia.model_state")
        with open(spec.origin) as f:
            src = f.read()
        for needle in ("self._engram_la = _engram_lookahead_hooks(model)", "self._engram_la.on_add(req_index, new_req_data)",
                       "self._engram_la.on_remove(req_id)", "self._engram_la.on_step(input_batch)"):
            self.assertEqual(src.count(needle), 1, needle)
        compile(src, spec.origin, "exec")
        try:
            from vllm.models.deepseek_v41.nvidia import model_state as ms
        except Exception as e:  # noqa: BLE001 - the module needs CUDA-only imports on some builds
            self.skipTest(f"model_state not importable without a GPU: {ela.exc_summary(e)}")
        self.assertIn("super().remove_request(req_id)", inspect.getsource(ms.DeepseekV41ModelState.remove_request))
        old = os.environ.pop(ela.ENV, None)
        try:
            self.assertIsNone(ms._engram_lookahead_hooks(None))  # default: off, no prefetcher, no thread
            os.environ[ela.ENV] = "${LA:-0}"
            self.assertIsNone(ms._engram_lookahead_hooks(None))
            os.environ[ela.ENV] = "1"
            h = ms._engram_lookahead_hooks(None)
            self.assertIsInstance(h, ela.EngineHooks)
            self.assertIsNone(h.la)
        finally:
            os.environ.pop(ela.ENV, None)
            if old is not None:
                os.environ[ela.ENV] = old
        self.assertFalse([t for t in threading.enumerate() if t.name.startswith("engram-lookahead")])


class C2BuildLookahead(unittest.TestCase):
    """engram_hostfunc.build_lookahead + RowStore.la_prefetch + the 60 s stats line, on a fake model/table."""

    @classmethod
    def setUpClass(cls):
        _need_vllm()
        from vllm.models.deepseek_v41.common import engram_hostfunc as ehf

        cls.ehf = ehf
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("LA_TEST_TMP"))
        cls.table = FakeTable(cls.tmp.name)
        cls.log = ListLog()
        cls._orig_logger = ehf.logger
        ehf.logger = cls.log

    @classmethod
    def tearDownClass(cls):
        cls.ehf.logger = cls._orig_logger
        cls.tmp.cleanup()

    def fake_model(self, rng):
        import torch
        from vllm.models.deepseek_v41.common.engram import NgramHashState

        tmap, pad, mult, primes, offsets = _rand_hash_params(rng, 2, 4, 8)
        primes[:] = 2003
        offsets[:] = np.arange(24, dtype=np.int64)[None, :] * 2003
        eh = NgramHashState.__new__(NgramHashState)
        torch.nn.Module.__init__(eh)
        eh.layout = types.SimpleNamespace(layer_ids=(1, 14))
        eh.pad_id = pad
        eh.register_buffer("token_map", torch.tensor(tmap), persistent=False)
        eh.register_buffer("primes", torch.tensor(primes.reshape(2, 3, 8)), persistent=False)
        eh.register_buffer("offsets", torch.tensor(offsets), persistent=False)
        eh.register_buffer("multipliers", torch.tensor(mult), persistent=False)
        model = torch.nn.Module()
        model.inner = torch.nn.Module()
        model.inner.engram_hash = eh
        return model, (tmap, pad, mult, primes, offsets)

    def test_build_prefetch_stats_close(self):
        ehf = self.ehf
        rng = np.random.default_rng(2)
        model, (tmap, pad, mult, primes, offsets) = self.fake_model(rng)
        s = ela.read_settings({ela.ENV: "2"})
        self.log.records.clear()
        self.assertIsNone(ehf.build_lookahead(model, s))  # no row stores yet
        self.assertEqual(len(self.log.lines(": off (")), 1)
        self.assertIn("no Engram host-function row stores", self.log.records[0][1])
        stores = [ehf.RowStore(self.table.rb, self.table.sb, 6, 8, self.table.v0, self.table.v1,
                               self.table.segments, 2, 2 | 8) for _ in range(2)]
        insts = [types.SimpleNamespace(store=stores[0], layer=1, hs=6, vh=6),
                 types.SimpleNamespace(store=stores[1], layer=14, hs=6, vh=6)]
        ehf._INSTANCES.extend(insts)
        try:
            self.log.records.clear()
            h = ela.EngineHooks(s, lambda st: ehf.build_lookahead(model, st), 0, self.log)
            eng = FakeEngine(h)
            tokens = rng.integers(0, tmap.shape[0], 30000).astype(np.int32).tolist()
            eng.add("a", tokens)
            on = self.log.lines(": on,")
            self.assertEqual(len(on), 1, self.log.records)
            self.assertIn("2 chunk(s) ahead, mode advise, layers [1, 14]", on[0][1])
            la = h.la
            self.assertIsNotNone(la)
            self.assertIs(ehf._LOOKAHEADS[0], la)
            import gc as _gc
            self.assertFalse(_gc.is_tracked(tokens))  # vLLM's gc_untrack was applied to the held token list
            # a second build in the same process is refused
            self.assertIsNone(ehf.build_lookahead(model, s))
            done = 0
            while done < 30000:
                n = min(4096, 30000 - done)
                eng.run({"a": n})
                done += n
            self.assertTrue(la.wait_idle())
            c = la.counters()
            self.assertEqual((c["err"], c["live"]), (0, 0))
            self.assertEqual(c["tok"], 30000 - 4096)
            for k, st in enumerate(stores):
                ls = st.la_stats()
                ref_ids = ela.reference_hash(tokens, 4096, 30000, token_map=tmap, pad_id=pad, multipliers=mult,
                                             primes=primes, offsets=offsets, layer=k, col0=6, ncols=6,
                                             dead_token=129264)
                self.assertGreaterEqual(ls["pages"], len(self.table.pages(ref_ids)))
                self.assertGreater(ls["calls"], 0)
            # 60 s stats line suffix (period shortened): one loop iteration on a fake HostFuncLookup
            fake = types.SimpleNamespace(store=stores[0], layer=1)
            self.log.records.clear()
            th = threading.Thread(target=ehf.HostFuncLookup._stats_loop, args=(fake, 1), daemon=True)
            eng.add("b", rng.integers(0, tmap.shape[0], 9000).astype(np.int32).tolist())
            th.start()
            eng.run({"b": 2048})
            self.assertTrue(la.wait_idle())
            deadline = time.monotonic() + 5
            while not self.log.lines("engram hostfunc stats") and time.monotonic() < deadline:
                time.sleep(0.05)
            fake.store = None
            line = self.log.lines("engram hostfunc stats")[0][1]
            self.assertRegex(line, r" la_req=2 la_pages=[1-9]\d* la_dropped=0 la_err=0$")
            # shutdown: thread ends, hashers freed, stores close cleanly afterwards
            ehf._close_lookaheads()
            self.assertFalse(la.thread_alive())
            self.assertEqual((ehf._LOOKAHEADS, ehf._LA_HASHERS), ([], []))
        finally:
            ehf._close_lookaheads()
            for i in insts:
                ehf._INSTANCES.remove(i)
            for st in stores:
                st.close()
                self.assertEqual(st.la_prefetch(0, np.zeros(4, np.int32), 0, 4, 0, 6, 6, 0), 0)  # closed: no-op

    def test_store_close_vs_prefetch_race(self):
        """RowStore.close from one thread while another keeps calling la_prefetch: never a use-after-free."""
        ehf = self.ehf
        lib = ehf._la_lib()
        rng = np.random.default_rng(4)
        tmap, pad, mult, primes, offsets = _rand_hash_params(rng, 2, 4, 8)
        h = new_hasher(lib, tmap, pad, mult, primes, offsets, 129264)
        tok = np.ascontiguousarray(rng.integers(0, tmap.shape[0], 4096).astype(np.int32))
        try:
            for _ in range(30):
                st = ehf.RowStore(self.table.rb, self.table.sb, 6, 8, self.table.v0, self.table.v1,
                                  self.table.segments, 1, 2 | 8)
                stop = threading.Event()
                rcs = []

                def hammer():
                    while not stop.is_set():
                        rcs.append(st.la_prefetch(h, tok, 0, 4096, 0, 0, 6, 2))

                th = threading.Thread(target=hammer)
                th.start()
                time.sleep(0.003)
                st.close()
                stop.set()
                th.join(10)
                self.assertFalse(th.is_alive())
                self.assertTrue(all(r >= 0 for r in rcs))
                self.assertEqual(rcs[-1], 0)
        finally:
            lib.ers_la_hasher_free(h)


if __name__ == "__main__":
    unittest.main()
