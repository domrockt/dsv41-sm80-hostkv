# SPDX-License-Identifier: Apache-2.0
"""Scheduler side of nvmekv: lookups that verify instead of just "exists".

Enable (in addition to the SafeFSBackend keys):
    spec_name: SafeFSOffloadingSpec
    spec_module_path: nvmekv.safe_fs_spec

Stock FSOffloadingManager answers a lookup with faccessat() plus an LRU index
that is also filled by "store succeeded".  So a corrupt / foreign / unclean-epoch
file, or a file that was never written because the backend was disabled, stays
a HIT and every request with that prefix pays a failed load plus recompute.

SafeFSOffloadingManager:
  * the on-disk probe reads and checks the file header (namespace, block hash,
    group, size, trusted epoch) via LookupVerifier -> MISS otherwise;
  * keys remembered in the index are re-verified (header only) at most every
    `nvmekv_recheck_s` (2 s); a failing key leaves the index, its cached lookup
    verdict is overwritten (mark_miss) and it stays a MISS for the request.
    (Health is cached 0.25 s; liveness snapshots and the layout signature are
    rebuilt at most every `nvmekv_scan_interval_s`, default 0.25 s.  These are
    performance windows: a health/prefix change is seen within them, and every
    load is still verified by the worker -> no false KV.)
  * unhealthy backend (mount guard failed, or a live worker published a
    `.disabled` marker = its circuit breaker opened): every lookup is a MISS and
    prepare_store stores nothing (empty key list, not None);
  * the payload checksum is NOT verified here (cost); a bad payload fails the
    load, the worker unlinks the file (or, if it cannot, tombstones it in
    .nvmekv/bad), and the next lookup misses (complete_load forces the recheck);
  * all block-file probing runs on daemon threads with a deadline
    (nvmekv_lookup_timeout_s): a FIFO / wedged read can not hang the scheduler
    or the lookup thread.  Health refresh, layout refresh and all probes of one
    lookup share ONE absolute deadline; health/layout use a separate single
    daemon thread so they never wait behind queued block probes.  The only
    prefix diagnostic on the caller thread is a pure-string normpath
    comparison (no realpath/stat/lstat); therefore a hung mount can not block
    the caller outside the verifier deadline;
  * the scheduler and a worker can derive different FileMapper prefixes (the
    folder hash depends on the parallelism fields).  Live workers publish
    their prefix in .nvmekv/layout/<epoch>.json; every lookup checks the
    candidate under EVERY published prefix (all must pass the header probe)
    and misses when no prefix is published.  A prefix set is only published
    when EVERY LOCKED epoch (incl. live .bad/.disabled epochs) has a valid
    layout record; the literal prefix string is used (tombstones are keyed by
    the literal path).  See LayoutResolver.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterable

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (LookupResult, OffloadKey, PrepareStoreOutput, ReqContext,
                                     get_offload_block_hash, get_offload_group_idx)
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager
from vllm.v1.kv_offload.fs.manager import FSOffloadingManager
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec

from .safe_blockfile import (LookupVerifier, PresenceFilter, _cfg_bool,
                             current_load_failure_policy, load_policy_problem)

logger = init_logger(__name__)


class VerifyingLookupManager(FsAsyncLookupManager):
    def __init__(self, file_mapper, verifier: LookupVerifier):
        super().__init__(file_mapper, tier_type="fs")
        self._verifier = verifier
        self._logged_mismatch = False
        self._logged_multi = False
        self._last_prefixes: tuple[str, ...] | None = None

    def _own_prefix(self) -> str | None:
        try:
            return f"{self._file_mapper.base_path}_r{self._file_mapper.rank}"
        except Exception:
            return None

    def _key_paths(self, key: OffloadKey, prefixes: tuple[str, ...]) -> tuple[str, ...]:
        """All candidate paths of `key`: the scheduler's own suffix (derived
        from its mapper) appended to every LITERAL worker prefix.  The literal
        string matters: tombstones are keyed by the path string the worker
        used.  A path that does not start with our own prefix, or a suffix that
        could escape the prefix (..), yields no candidate at all -> MISS (fail
        closed)."""
        own = self._own_prefix()
        if own is None:
            return ()
        try:
            p = self._file_mapper.get_file_name(key)
        except Exception:
            return ()
        if not p.startswith(own + "/"):
            return ()
        suffix = p[len(own):]
        if "\x00" in suffix or ".." in suffix.split("/"):
            return ()
        return tuple(pref + suffix for pref in prefixes)

    def _note_prefixes(self, prefixes: tuple[str, ...]) -> None:
        """Log prefix deviations, purely string based.

        This runs on the scheduler/lookup thread for every batch.  It must
        never touch the file system (no realpath/lstat/stat): a hung mount
        would otherwise block the caller outside the verifier deadline.  The
        comparison is lexical (normpath), so a symlink alias can log a false
        INFO mismatch; correctness never depends on it.  Only a changed prefix
        set is examined."""
        if prefixes == self._last_prefixes:
            return
        self._last_prefixes = prefixes
        if not prefixes:
            return
        if len(prefixes) > 1 and not self._logged_multi:
            self._logged_multi = True
            logger.warning(
                "nvmekv: %d different worker path prefixes are published; a hit "
                "requires a valid file under EVERY worker prefix: %s",
                len(prefixes), list(prefixes))
        own = self._own_prefix()
        if own is not None and not self._logged_mismatch:
            own_norm = os.path.normpath(own)
            # lexical only: never realpath()/stat() on the caller thread
            if any(os.path.normpath(p) != own_norm for p in prefixes):
                self._logged_mismatch = True
                logger.info(
                    "nvmekv: Scheduler/Worker-Pfadabweichung umgangen "
                    "(scheduler prefix %s, worker prefixes %s)",
                    own_norm, list(prefixes))

    def batch_lookup(self, keys: list[OffloadKey], req_context: ReqContext) -> Iterable[bool]:
        # one bounded, parallel pass: a wedged file / stalled device makes these MISS
        # after nvmekv_lookup_timeout_s instead of wedging this (single) lookup thread
        deadline = time.monotonic() + self._verifier.lookup_timeout
        prefixes = self._verifier.layout_prefixes(deadline)
        self._note_prefixes(prefixes)
        paths: list[str] = []
        spans: list[tuple[int, int]] = []
        for key in keys:
            ps = self._key_paths(key, prefixes)
            spans.append((len(paths), len(paths) + len(ps)))
            paths.extend(ps)
        results = self._verifier.check_paths(paths, deadline)
        # a key only hits if ALL of its candidates pass the header probe
        return [bool(e > s) and all(results[s:e]) for s, e in spans]

    def check_key(self, key: OffloadKey, deadline: float | None = None) -> bool:
        dl = (time.monotonic() + self._verifier.lookup_timeout
              if deadline is None else deadline)
        prefixes = self._verifier.layout_prefixes(dl)
        self._note_prefixes(prefixes)
        paths = self._key_paths(key, prefixes)
        return bool(paths) and all(self._verifier.check_paths(paths, dl))


class NegativeIndex:
    """Background scan of every published worker prefix into a
    PresenceFilter (never on the scheduler thread).  Until the first complete
    scan the filter is not consulted.  `rescan_s` > 0 rescans periodically
    (only needed when ANOTHER engine writes into the same root)."""

    def __init__(self, verifier: LookupVerifier, bits: int, rescan_s: float = 0.0):
        self.filter = PresenceFilter(bits)
        self._verifier = verifier
        self._rescan_s = float(rescan_s)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="nvmekv-negindex", daemon=True)
        self._t.start()

    def _run(self):
        f = self.filter
        while not self._stop.is_set():
            try:
                prefixes = self._verifier.layout_prefixes()
            except Exception:
                prefixes = ()
            if not prefixes:
                self._stop.wait(1.0)
                continue
            t0 = time.monotonic()
            n = 0
            try:
                for p in prefixes:
                    n += f.scan_prefix(p, self._stop)
            except Exception as e:  # incomplete scan: never mark ready
                logger.warning("nvmekv: negative-lookup index scan failed (%s: %s); "
                               "misses keep using the async probe", type(e).__name__, e)
                self._stop.wait(30.0)
                continue
            f.scans += 1
            f.last_scan_s = time.monotonic() - t0
            f.last_scan_files = n
            if not f.ready:
                f.ready = True
                logger.info("nvmekv: negative-lookup index ready: %d files under %d "
                            "prefix(es) in %.1fs", n, len(prefixes), f.last_scan_s)
            if self._rescan_s <= 0:
                return
            self._stop.wait(self._rescan_s)

    def absent(self, key) -> bool:
        f = self.filter
        if not f.usable():
            return False
        return not f.maybe(get_offload_block_hash(key), get_offload_group_idx(key))

    def add(self, keys) -> None:
        for k in keys:
            self.filter.add(get_offload_block_hash(k), get_offload_group_idx(k))

    def shutdown(self):
        self._stop.set()


class SafeFSOffloadingManager(FSOffloadingManager):
    def __init__(self, file_mapper, index_size: int, verifier: LookupVerifier,
                 recheck_s: float = 2.0, negative_index: "NegativeIndex | None" = None):
        super().__init__(file_mapper=file_mapper, index_size=index_size)
        self._fs_lookup.shutdown()  # replace the stock existence-only probe
        self._fs_lookup = VerifyingLookupManager(file_mapper, verifier)
        self._verifier = verifier
        self._fm = file_mapper
        self._recheck_s = recheck_s
        self._verified: dict[OffloadKey, float] = {}
        self._neg = negative_index
        self.neg_misses = 0

    def _drop(self, key: OffloadKey) -> None:
        """A key whose file the verifier rejected (or whose load just finished and
        can no longer be trusted): leave the index AND overwrite the cached verdict
        of the async lookup state.  Without the latter the stock AsyncLookupManager
        keeps answering True for as long as the request lives, and the next lookup
        of the same key is a HIT again with no probe (flip-flop, failed load per HIT)."""
        self._index.pop(key, None)
        self._verified.pop(key, None)
        self._fs_lookup.mark_miss([key])

    def _remember(self, key: OffloadKey) -> None:
        super()._remember(key)
        self._verified[key] = time.monotonic()
        if len(self._verified) > 2 * self._index_size:
            self._verified = {k: t for k, t in self._verified.items() if k in self._index}

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        # ONE deadline for the whole lookup: health, layout refresh and all
        # probes share nvmekv_lookup_timeout_s instead of each stacking their
        # own timeout.
        deadline = time.monotonic() + self._verifier.lookup_timeout
        if not self._verifier.healthy(deadline):
            self._drop(key)
            return LookupResult.MISS
        if key in self._index:
            if time.monotonic() - self._verified.get(key, 0.0) > self._recheck_s:
                # same prefix rule as batch_lookup: every worker candidate must
                # pass, no published prefix is a MISS
                if self._fs_lookup.check_key(key, deadline=deadline):
                    self._verified[key] = time.monotonic()
                else:
                    self._drop(key)
                    return LookupResult.MISS
        elif (self._neg is not None and key not in self._storing
              and self._neg.absent(key)):
            # certainly no file: immediate MISS instead of an async probe
            # (which would defer the request by at least one scheduler step)
            self.neg_misses += 1
            return LookupResult.MISS
        return super().lookup(key, req_context)

    @override
    def complete_store(self, keys, req_context, *, trigger, success: bool = True) -> None:
        if success and self._neg is not None:
            self._neg.add(keys)
        super().complete_store(keys, req_context, trigger=trigger, success=success)

    @override
    def shutdown(self) -> None:
        if self._neg is not None:
            self._neg.shutdown()
        super().shutdown()

    @override
    def prepare_store(self, keys, req_context, *, trigger):
        if not self._verifier.healthy():
            return PrepareStoreOutput(keys_to_store=[], store_spec=FSLoadStoreSpec([]),
                                      evicted_keys=[])
        return super().prepare_store(keys, req_context, trigger=trigger)

    @override
    def complete_load(self, keys, req_context) -> None:
        # A finished load may have failed (the worker then removed / tombstoned the
        # file): re-verify these keys at the very next lookup instead of waiting
        # for the recheck interval.
        # A key that is not in the index any more (LRU eviction) cannot be re-verified
        # by that path and its cached lookup verdict may still say "present": force MISS.
        for k in keys:
            if k in self._verified and k in self._index:
                self._verified[k] = float("-inf")  # due at the next lookup
            else:
                self._drop(k)
        super().complete_load(keys, req_context)

    @override
    def reset_cache(self) -> None:
        super().reset_cache()
        self._verified.clear()


class SafeFSOffloadingSpec(FSOffloadingSpec):
    def __init__(self, config):
        super().__init__(config)
        # vLLM's default kv_load_failure_policy is 'fail': a failed load (bad
        # payload, timeout, disabled backend) would then FAIL the request instead
        # of recomputing it.  Refuse to start rather than turn a miss into an error.
        problem = load_policy_problem(current_load_failure_policy(), self.extra_config)
        if problem is not None and not self.extra_config.get("nvmekv_allow_unsafe_policy"):
            raise ValueError(f"nvmekv: refusing to start: {problem}")

    @override
    def get_manager(self):
        if self._manager is None:
            verifier = LookupVerifier.from_config(self.root_dir, self.extra_config, logger=logger)
            neg = None
            if _cfg_bool(self.extra_config.get("nvmekv_negative_index", False)):
                neg = NegativeIndex(
                    verifier,
                    bits=int(self.extra_config.get("nvmekv_negative_index_bits", 1 << 27)),
                    rescan_s=float(self.extra_config.get("nvmekv_negative_index_rescan_s", 0)))
            self._manager = SafeFSOffloadingManager(
                file_mapper=self.file_mapper, index_size=self.index_size,
                verifier=verifier,
                recheck_s=float(self.extra_config.get("nvmekv_recheck_s", 2.0)),
                negative_index=neg)
        return self._manager
