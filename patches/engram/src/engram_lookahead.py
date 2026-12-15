# SPDX-License-Identifier: Apache-2.0
"""Engram lookahead prefetch for chunked prefill (VLLM_DSV41_ENGRAM_LOOKAHEAD=<chunks>, default 0 = off).

Engram row ids are a pure function of the prompt's token ids (n-gram hashes, see NgramHashState /
_hash_ids_kernel in engram.py), and a worker receives the whole prompt (NewRequestData.prefill_token_ids)
before the first chunk runs. With host-offloaded tables on NVMe the rows of a never-seen prompt are
page-cache misses, and every rank blocks in its lookup while the GPUs idle. This module asks the kernel to
read the rows of the NEXT chunks while the current chunk computes.

It is advisory only: nothing here feeds the model. A wrong, late or missing prefetch costs time, never
correctness; a failure in here is logged once, counted (la_err) and never reaches the engine.

Division of labour (v2):
  engine thread    EngineHooks.on_add / on_remove / on_step (called from DeepseekV41ModelState): O(1) per
                   request and per batch row; no token conversion, no hashing, no I/O, never raises. They
                   move integers under a short lock and append to a bounded queue.
  lookahead thread one daemon thread per worker process (= TP rank). Takes ranges from the queue, slices
                   <= piece_tokens token ids under the lock, converts them (~25 us of GIL per piece) and calls
                   the targets. The production target is one ctypes call into the row store
                   (ers_la_prefetch_tokens: hash + posix_fadvise) that runs without the GIL.
  queue            bounded (max_queue ranges); when full, the OLDEST range is dropped and counted (la_dropped).
                   Ranges of requests that finished, were aborted or preempted, or whose slot was reused are
                   cancelled; parts the engine has already reached are skipped as stale.

Per-request state is one small object plus a reference to the engine's own prefill token list; it is dropped
on the engine thread when the last chunk is scheduled, when the request is removed (finished, aborted,
preempted) or when its slot is reused, so it is bounded by the number of running requests.

No torch import: the unit tests and offline tools drive this very module with fake or real targets.
"""
from __future__ import annotations

import collections
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

ENV = "VLLM_DSV41_ENGRAM_LOOKAHEAD"
ENV_MODE = ENV + "_MODE"
MODES = {"advise": 0, "readahead": 1, "read": 2}
MAX_CHUNKS = 16

# A target requests the rows of `n` positions: (tokens int32 C-contiguous [c + n], c, n) -> pages requested
# (>= 0) or a negative error code. tokens[c:] are the wanted positions, tokens[:c] the lookback tokens before
# them (c < max_ngram - 1 only at the very start of the request).
Target = Callable[[np.ndarray, int, int], int]


class Settings(NamedTuple):
    chunks: int  # chunks to prefetch ahead of the running one; 0 = off
    mode: int  # MODES value
    mode_name: str
    off_reason: str  # why chunks == 0 ("" when on)
    problems: tuple[str, ...]  # env values that could not be used as written (each names variable and value)


def read_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Parse the environment. Never raises and never logs (EngineHooks.create logs).

    Same semantics as v1 for valid values (unset, "" and 0 = off; 1..16 = chunks ahead; larger values are
    clamped to 16); values v1 silently turned into "off" are reported in `problems`."""
    env = os.environ if env is None else env
    problems: list[str] = []
    chunks, off = 0, ""
    raw = env.get(ENV)
    if raw is None or raw.strip() == "":
        off = f"{ENV} is not set"
    else:
        try:
            val: int | None = int(raw.strip())
        except ValueError:
            val = None
        if val is None:
            off = (f"{ENV}={raw!r} is not an integer (expected 0..{MAX_CHUNKS}; a literal ${{...}} means the "
                   "launcher passed the text unexpanded)")
            problems.append(off)
        elif val < 0:
            off = f"{ENV}={raw!r} is negative (expected 0..{MAX_CHUNKS})"
            problems.append(off)
        elif val == 0:
            off = f"{ENV}=0"
        elif val > MAX_CHUNKS:
            chunks = MAX_CHUNKS
            problems.append(f"{ENV}={raw!r} is above the maximum, using {MAX_CHUNKS}")
        else:
            chunks = val
    mode_name = "advise"
    raw = env.get(ENV_MODE)
    if raw is not None and raw.strip() != "":
        if raw.strip() in MODES:
            mode_name = raw.strip()
        else:
            problems.append(f"{ENV_MODE}={raw!r} is not one of {'|'.join(MODES)}, using advise")
    return Settings(chunks, MODES[mode_name], mode_name, off, tuple(problems))


def exc_summary(exc: BaseException | None = None, frames: int = 4) -> str:
    """One line: 'Type: message [file:line func < file:line func ...]' (innermost frame first)."""
    try:
        if exc is None:
            exc = sys.exc_info()[1]
        if exc is None:
            return "unknown error"
        head = "".join(traceback.format_exception_only(type(exc), exc)).strip().replace("\n", " | ")
        tb = traceback.extract_tb(exc.__traceback__)[-frames:]
        where = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(tb))
        return f"{head} [{where}]" if where else head
    except Exception:  # noqa: BLE001 - a broken summary must not hide the original problem
        return "error (no summary available)"


def reference_hash(tokens: Any, start: int, end: int, *, token_map: np.ndarray, pad_id: int,
                   multipliers: np.ndarray, primes: np.ndarray, offsets: np.ndarray, layer: int, col0: int,
                   ncols: int, dead_token: int | None) -> np.ndarray:
    """NumPy reference of engram._hash_ids_kernel (the v1 CpuNgramHasher, validated against Prod page-cache
    residency): row ids of positions [start, end) of one request, columns [col0, col0+ncols) of `layer`,
    int32 [n, ncols]. primes/offsets: [layers, (max_ngram-1)*heads]. Used by the start-up self-check of the
    C++ twin and by the tests; not on any hot path."""
    num_layers, max_ngram = multipliers.shape
    heads = primes.shape[1] // (max_ngram - 1)
    n = end - start
    out = np.empty((max(n, 0), ncols), dtype=np.int32)
    if n <= 0:
        return out
    lo = max(0, start - (max_ngram - 1))
    tok = np.asarray(tokens[lo:end], dtype=np.int64)
    comp = token_map.astype(np.int64)[np.clip(tok, 0, token_map.shape[0] - 1)]
    dead = (tok == dead_token) if dead_token is not None else np.zeros(tok.shape, dtype=bool)
    base = np.arange(start - lo, end - lo, dtype=np.int64)
    rolling = np.zeros(n, dtype=np.int64)
    blocked = np.zeros(n, dtype=bool)
    for shift in range(max_ngram):
        idx = base - shift
        blocked |= idx < 0
        idx = np.maximum(idx, 0)
        blocked |= dead[idx]
        value = np.where(blocked, pad_id, comp[idx])
        rolling ^= value * multipliers[layer, shift]
        if shift > 0:
            a, b = max((shift - 1) * heads, col0), min(shift * heads, col0 + ncols)
            if a < b:
                out[:, a - col0:b - col0] = rolling[:, None] % primes[layer, a:b][None, :] + offsets[layer, a:b][None, :]
    return out


class _Req:
    __slots__ = ("tokens", "total", "req_id", "gen", "lo", "hwm", "end", "chunk")

    def __init__(self, tokens: Any, total: int, req_id: Any, gen: int, start: int) -> None:
        self.tokens = tokens  # the request's prefill token ids (the engine's own list; never modified here)
        self.total = total  # prefill length at add time (positions >= total are decode, never prefetched)
        self.req_id = req_id
        self.gen = gen  # unique per registration: queued ranges of an older registration are cancelled
        self.lo = start  # positions below this were computed / cached when the request was added
        self.hwm = start  # positions in [lo, hwm) are queued already
        self.end = start  # end of the chunk the engine runs now: positions below it are stale for us
        self.chunk = 0  # largest chunk the scheduler gave this request so far


class EngramLookahead:
    """Prefetcher of one worker process (= TP rank). targets: one per Engram layer of this rank."""

    def __init__(self, targets: Sequence[Target], chunks: int, *, ctx_tokens: int, piece_tokens: int = 2048,
                 min_tokens: int = 256, max_queue: int = 64, max_errors: int = 16, rank: int = -1,
                 log: Any = None, cancel: Callable[[int], Any] | None = None,
                 untrack: Callable[[Any], Any] | None = None, name: str = "engram-lookahead",
                 start: bool = True) -> None:
        if chunks < 1 or piece_tokens < 1 or max_queue < 1 or ctx_tokens < 0 or not targets:
            raise ValueError(f"bad lookahead configuration: chunks={chunks} piece_tokens={piece_tokens} "
                             f"max_queue={max_queue} ctx_tokens={ctx_tokens} targets={len(targets)}")
        self.targets = list(targets)
        self.chunks = int(chunks)
        self.ctx = int(ctx_tokens)  # lookback tokens a position's hash needs (max_ngram - 1)
        self.piece = int(piece_tokens)
        self.min_tokens = int(min_tokens)
        self.max_queue = int(max_queue)
        self.max_errors = int(max_errors)
        self.rank = int(rank)
        self._log = log
        self._cancel = cancel
        # vllm.utils.gc_utils.gc_untrack: we keep a prompt's token list alive for its whole prefill (vLLM frees it
        # after the step), so hide it from the cyclic GC like vLLM does for its own long lists of ints
        self._untrack = untrack
        self._cond = threading.Condition(threading.Lock())  # guards _reqs, _by_id, _q, _stop, _active
        self._reqs: dict[int, _Req] = {}
        self._by_id: dict[Any, int] = {}
        self._q: collections.deque[tuple[int, int, int, int]] = collections.deque()
        self._gen = 0
        self._stop = False
        self._active = False
        self.off = False  # True after close() or when the error breaker tripped
        self.off_reason = ""
        self._err_lock = threading.Lock()
        self._err_seen: set[str] = set()
        # Counters. Engine-thread ones (req..dropped_tok) are written under _cond, thread ones only by the
        # lookahead thread, err under _err_lock; readers (stats thread) tolerate a torn snapshot.
        self._n_req = self._n_skip = self._n_removed = self._n_done = self._n_rng = 0
        self._n_dropped = self._n_dropped_tok = 0
        self._n_tok = self._n_pieces = self._n_pages = self._n_stale = self._n_cancel = 0
        self._n_err = 0
        self._busy_ns = 0
        self._thread: threading.Thread | None = None
        if start:
            self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ engine thread: O(1), no I/O

    def add_request(self, slot: int, req_id: Any, token_ids: Any, start: int = 0) -> None:
        """New (or resumed) request in `slot`. token_ids: all its prefill token ids (kept by reference, never
        modified, never converted here); start: tokens that need no forward pass (prefix-cache / KV-tier hit),
        so their rows are never looked up and never prefetched."""
        if self.off:
            return
        total = len(token_ids) if token_ids is not None else 0
        start = max(0, int(start))
        dropped = []  # released after the lock: freeing a token list can take milliseconds
        with self._cond:
            self._gen += 1
            old = self._reqs.pop(slot, None)  # slot reused: whatever is queued for it is cancelled by gen
            if old is not None:
                dropped.append(old)
                if self._by_id.get(old.req_id) == slot:
                    del self._by_id[old.req_id]
            prev = self._by_id.pop(req_id, None)  # same request still registered in another slot
            if prev is not None:
                other = self._reqs.get(prev)
                if other is not None and other.req_id == req_id:
                    dropped.append(self._reqs.pop(prev))
            if total - start < self.min_tokens:
                self._n_skip += 1  # nothing worth a wake-up: the lookup's own miss path handles it
                return
            self._reqs[slot] = _Req(token_ids, total, req_id, self._gen, start)
            self._by_id[req_id] = slot
            self._n_req += 1
        if self._untrack is not None and type(token_ids) is list:  # a list of ints: can never be in a cycle
            self._untrack(token_ids)

    def remove_request(self, req_id: Any) -> None:
        """Request finished, aborted or preempted: forget it; its queued ranges are cancelled."""
        if not self._by_id:
            return
        with self._cond:
            slot = self._by_id.pop(req_id, None)
            if slot is None:
                return
            req = self._reqs.get(slot)
            if req is not None and req.req_id == req_id:
                del self._reqs[slot]
                self._n_removed += 1
            else:
                req = None
        del req  # the token list (if this was the last reference) is freed here, outside the lock

    def step(self, slots: np.ndarray, computed: np.ndarray, scheduled: np.ndarray, prefilling: np.ndarray) -> None:
        """Before a model step that runs prefill tokens. Per batch row: request slot, prefill tokens computed
        so far (InputBatch.num_computed_prefill_tokens_np), tokens scheduled now and whether the row is
        prefilling. Queues, per prefilling request, the part of [chunk end, chunk end + chunks * chunk size)
        that is not queued yet; drops a request whose last chunk is scheduled now."""
        if self.off or not self._reqs:
            return
        idx = np.flatnonzero(prefilling)
        if idx.shape[0] == 0:
            return
        sl = slots[idx].tolist()
        cp = computed[idx].tolist()
        sc = scheduled[idx].tolist()
        chunks, maxq = self.chunks, self.max_queue
        notify = False
        done = []  # released after the lock
        with self._cond:
            reqs, by_id, q = self._reqs, self._by_id, self._q
            for k in range(len(sl)):
                slot = sl[k]
                req = reqs.get(slot)
                if req is None:
                    continue
                total = req.total
                cur = cp[k] if cp[k] > 0 else 0
                sched = sc[k] if sc[k] > 0 else 0
                end = cur + sched
                if end > total:
                    end = total
                if cur < req.lo:  # KV-tier / prefix blocks turned out invalid: [cur, lo) is recomputed after all
                    req.lo = cur
                    req.hwm = end  # re-queue from here (already prefetched pages are cheap no-ops)
                req.end = end
                if sched > req.chunk:
                    req.chunk = sched
                lo = req.hwm if req.hwm > end else end
                hi = end + chunks * req.chunk
                if hi > total:
                    hi = total
                if hi > lo:
                    req.hwm = hi
                    if len(q) >= maxq:  # the prefetcher is behind: drop the oldest range, keep the newest
                        old = q.popleft()
                        self._n_dropped += 1
                        self._n_dropped_tok += old[3] - old[2]
                    q.append((slot, req.gen, lo, hi))
                    self._n_rng += 1
                    notify = True
                if end >= total:  # last chunk scheduled: nothing left to prefetch, drop the token reference
                    done.append(reqs.pop(slot))
                    if by_id.get(req.req_id) == slot:
                        del by_id[req.req_id]
                    self._n_done += 1
            if notify:
                self._cond.notify()
        del done

    def hook_failed(self, where: str) -> None:
        """Call from the `except` block of an engine hook. Logs the first failure per hook, counts every
        failure, switches the lookahead off when the breaker trips. Never raises."""
        try:
            self._record_error(where, sys.exc_info()[1])
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ any thread

    def counters(self) -> dict[str, int]:
        """Cumulative counters (monotonic except queue/live)."""
        return {
            "req": self._n_req, "skip": self._n_skip, "removed": self._n_removed, "done": self._n_done,
            "rng": self._n_rng, "dropped": self._n_dropped, "dropped_tok": self._n_dropped_tok,
            "tok": self._n_tok, "pieces": self._n_pieces, "pages": self._n_pages, "stale": self._n_stale,
            "cancel": self._n_cancel, "err": self._n_err, "busy_ns": self._busy_ns,
            "queue": len(self._q), "live": len(self._reqs),
        }

    def idle(self) -> bool:
        with self._cond:
            return not self._q and not self._active

    def wait_idle(self, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        while not self.idle():
            if time.monotonic() >= end:
                return False
            time.sleep(0.001)
        return True

    def thread_alive(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def close(self, timeout: float = 5.0) -> bool:
        """Stop the thread. Returns True when it has ended, i.e. when the row stores may be closed."""
        self._shutdown("closed")
        cancel = self._cancel
        if cancel is not None:
            try:
                cancel(1)  # a running prefetch call returns at its next check
            except Exception:  # noqa: BLE001
                pass
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)
        ended = not self.thread_alive()
        if ended and cancel is not None:
            try:
                cancel(0)  # process-wide flag: leave it set only while a stuck call may still return
            except Exception:  # noqa: BLE001
                pass
        return ended

    # ------------------------------------------------------------------ internals

    def _shutdown(self, reason: str) -> None:
        self.off = True
        if not self.off_reason:
            self.off_reason = reason
        with self._cond:
            self._stop = True
            self._q.clear()
            reqs, self._reqs = self._reqs, {}
            self._by_id.clear()
            self._cond.notify_all()
        del reqs

    def _record_error(self, where: str, exc: BaseException | None) -> None:
        with self._err_lock:
            self._n_err += 1
            n = self._n_err
            first = where not in self._err_seen
            self._err_seen.add(where)
            trip = n >= self.max_errors and not self.off
            if trip:
                self.off = True
                self.off_reason = f"{n} errors"
        log = self._log
        if first and log is not None:
            log.warning("engram lookahead rank %d: %s failed: %s -- the engine is not affected; further %s "
                        "failures are only counted (la_err), the lookahead switches itself off at %d errors",
                        self.rank, where, exc_summary(exc), where, self.max_errors)
        if trip:
            if log is not None:
                log.warning("engram lookahead rank %d: switched off after %d errors (last: %s in %s)", self.rank,
                            n, exc_summary(exc), where)
            self._shutdown(f"{n} errors")

    def _loop(self) -> None:
        cond, q = self._cond, self._q
        while True:
            with cond:
                self._active = False
                while not q and not self._stop:
                    cond.wait()
                if self._stop:
                    return
                item = q.popleft()
                self._active = True
            t0 = time.monotonic_ns()
            try:
                self._run(*item)
            except Exception as e:  # noqa: BLE001 - advisory: never take the engine down
                try:
                    with cond:  # this request's remaining ranges would fail the same way: forget it
                        req = self._reqs.get(item[0])
                        if req is not None and req.gen == item[1]:
                            del self._reqs[item[0]]
                            if self._by_id.get(req.req_id) == item[0]:
                                del self._by_id[req.req_id]
                    self._record_error("lookahead thread", e)
                except Exception:  # noqa: BLE001
                    pass
                del e
            self._busy_ns += time.monotonic_ns() - t0

    def _run(self, slot: int, gen: int, a: int, b: int) -> None:
        cond, reqs, targets, piece, ctx_max = self._cond, self._reqs, self.targets, self.piece, self.ctx
        while a < b:
            with cond:
                req = reqs.get(slot)
                if req is None or req.gen != gen or self._stop:
                    self._n_cancel += b - a  # finished, aborted, preempted, slot reused, or shutting down
                    return
                if a < req.end:  # the engine has reached this part: reading it now would only compete
                    e = req.end if req.end < b else b
                    self._n_stale += e - a
                    a = e
                    continue
                e = a + piece if a + piece < b else b
                c = a if a < ctx_max else ctx_max
                # Slice under the lock and let go of the request: this thread never holds a reference to the
                # whole token list, so the engine thread always frees it (as it would without the lookahead).
                part = req.tokens[a - c:e]
                req = None
            n = e - a
            arr = np.array(part, dtype=np.int32)
            del part
            if arr.ndim != 1 or arr.shape[0] != n + c:
                raise ValueError(f"token ids [{a - c}:{e}) of slot {slot} have shape {arr.shape}")
            for target in targets:
                if self._stop:
                    return
                rc = target(arr, c, n)
                if rc < 0:
                    raise RuntimeError(f"prefetch target rejected [{a}:{e}) with rc={rc}")
                self._n_pages += rc
            self._n_tok += n
            self._n_pieces += 1
            a = e


class EngineHooks:
    """Glue between DeepseekV41ModelState and the prefetcher. Every method is safe to call from the engine
    thread: it never raises, and exactly one on/off line per rank is logged (WARNING when the env value was
    unusable or the set-up failed, INFO otherwise)."""

    def __init__(self, settings: Settings, build: Callable[[Settings], EngramLookahead | None], rank: int,
                 log: Any) -> None:
        self.settings = settings
        self._build = build
        self.rank = rank
        self._log = log
        self.la: EngramLookahead | None = None
        self._pending = True  # built lazily on the first request (every Engram layer is set up by then)

    @classmethod
    def create(cls, build: Callable[[Settings], EngramLookahead | None], rank: int, log: Any,
               env: Mapping[str, str] | None = None) -> EngineHooks | None:
        """None when the feature is off (the off line is logged here); never raises."""
        try:
            s = read_settings(env)
            for p in s.problems:
                if p != s.off_reason:
                    log.warning("engram lookahead rank %d: config: %s", rank, p)
            if s.chunks <= 0:
                (log.warning if s.off_reason in s.problems else log.info)(
                    "engram lookahead rank %d: off (%s)", rank, s.off_reason)
                return None
            return cls(s, build, rank, log)
        except Exception:  # noqa: BLE001
            try:
                log.warning("engram lookahead rank %d: off (set-up failed: %s)", rank, exc_summary())
            except Exception:  # noqa: BLE001
                pass
            return None

    def _try_build(self) -> None:
        self._pending = False
        try:
            la = self._build(self.settings)  # logs the "on" line or the WARNING "off (...)" line itself
            if la is None:
                return
            self.la = la
        except Exception:  # noqa: BLE001
            self.la = None
            try:
                self._log.warning("engram lookahead rank %d: off (build failed: %s)", self.rank, exc_summary())
            except Exception:  # noqa: BLE001
                pass

    def on_add(self, req_index: int, new_req_data: Any) -> None:
        if self._pending:
            self._try_build()
        la = self.la
        if la is None or la.off:
            return
        try:
            la.add_request(req_index, new_req_data.req_id, new_req_data.prefill_token_ids,
                           new_req_data.num_computed_tokens)
        except Exception:  # noqa: BLE001
            la.hook_failed("add_request")

    def on_remove(self, req_id: Any) -> None:
        la = self.la
        if la is None or la.off:
            return
        try:
            la.remove_request(req_id)
        except Exception:  # noqa: BLE001
            la.hook_failed("remove_request")

    def on_step(self, input_batch: Any) -> None:
        la = self.la
        if la is None or la.off or not la._reqs:
            return
        try:
            if not input_batch.has_prefill:
                return
            n = input_batch.num_reqs
            la.step(input_batch.idx_mapping_np[:n], input_batch.num_computed_prefill_tokens_np[:n],
                    input_batch.num_scheduled_tokens[:n], input_batch.is_prefilling_np[:n])
        except Exception:  # noqa: BLE001
            la.hook_failed("step")
