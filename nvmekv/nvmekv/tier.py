# SPDX-License-Identifier: Apache-2.0
"""nvmekv as a SECONDARY tier behind vLLM's CPU tier (TieringOffloadingSpec).

PROTOTYPE (nvmekv 0.1.6-fast).  CPU-tested only; needs a GPU window before
any production use (see GPU-TEST.md of the review).

    GPU --(DMA, CPU worker)--> pinned shared CPU region (primary tier, LRU)
        --(cascade, this tier, scheduler process)--> verified block files
    load: block file --verify--> CPU region slot --(DMA)--> GPU

Enable with kv_connector_extra_config:
    "spec_name": "TieringOffloadingSpec",
    "cpu_bytes_to_use": <bytes>,
    "secondary_tiers": [{"type": "NvmekvTier", "module_path": "nvmekv.tier",
                         "root_dir": "/nvmekv",
                         "nvmekv_expect_volume_id": "<id>", ...}]
plus kv_load_failure_policy="recompute".

Differences to the direct SafeFSBackend path:
  * one writer (the scheduler process) instead of every TP worker: no 4x
    write amplification, no rank race on the same file;
  * the bytes are those of the CPU region (with replicated_layout all TP
    ranks DMA the same slot; the cascade reads it after every rank finished);
  * files live under `<root>/<subdir>/...` with their own namespace
    (`extra_ns|tier:<subdir>|bs=<block bytes>`) so a direct-path file can
    never be loaded as a tier block (different byte layout);
  * the epoch is the scheduler process' epoch: an unclean engine exit
    distrusts every file of that run, exactly as before.

Every load is fully verified (header, namespace, block hash, size, payload
checksum, trusted epoch) BEFORE a single byte reaches the primary slot.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, ClassVar

from vllm.v1.kv_offload.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.base import (LookupResult, Medium, OffloadKey, ReqContext,
                                     get_offload_block_hash, get_offload_group_idx)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager, TransferJob

from .safe_blockfile import (HDR_SIZE, KVFileError, LookupVerifier, PresenceFilter,
                             SafeBlockStore, _cfg_bool, current_load_failure_policy,
                             load_policy_problem)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec
    from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector

logger = logging.getLogger("nvmekv")


class _TierLookup(AsyncLookupManager):
    """Async verified header probes (bounded by nvmekv_lookup_timeout_s) with an
    optional negative fast path (PresenceFilter)."""

    def __init__(self, tier: "NvmekvTier", tier_type: str):
        super().__init__(tier_type=tier_type)
        self._tier = tier

    def batch_lookup(self, keys: list[OffloadKey], req_context: ReqContext) -> Iterable[bool]:
        paths = [self._tier.path_of(k) for k in keys]
        return self._tier.verifier.check_paths(paths)


class _Job:
    __slots__ = ("job_id", "keys", "futs", "is_load", "t0", "nbytes")

    def __init__(self, job_id, keys, futs, is_load, nbytes):
        self.job_id, self.keys, self.futs, self.is_load = job_id, keys, futs, is_load
        self.t0 = time.monotonic()
        self.nbytes = nbytes


class NvmekvTier(SecondaryTierManager):
    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(self, offloading_spec: "OffloadingSpec", primary_kv_view: memoryview,
                 tier_type: str, root_dir: str, subdir: str = "cpu-tier",
                 io_threads: int = 8, negative_index: bool = True,
                 backpressure_detector: "BackpressureDetector | None" = None,
                 access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
                 file_mapper: FileMapper | None = None, **cfg: Any):
        super().__init__(offloading_spec, primary_kv_view, tier_type,
                         backpressure_detector, access_mode=access_mode)
        self._view = primary_kv_view.cast("B") if primary_kv_view.ndim != 1 or \
            primary_kv_view.format != "B" else primary_kv_view
        bs = self._block_size_bytes
        cfg = dict(cfg)
        cfg["nvmekv_extra_ns"] = f"{cfg.get('nvmekv_extra_ns', '')}|tier:{subdir}|bs={bs}"
        if not cfg.get("nvmekv_allow_unsafe_policy"):
            problem = load_policy_problem(current_load_failure_policy(), cfg)
            if problem is not None:
                raise ValueError(f"nvmekv tier: refusing to start: {problem}")
        self.root = root_dir
        self.files_root = os.path.join(root_dir, subdir)
        self.file_mapper = file_mapper or FileMapper.from_offloading_spec(
            root_dir=self.files_root, offloading_spec=offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk, parallel_agnostic=True)
        self.prefix = f"{self.file_mapper.base_path}_r{self.file_mapper.rank}"
        n = max(1, int(io_threads))
        self.store = SafeBlockStore.from_config(
            root_dir, cfg, logger=logger, staging_bytes=HDR_SIZE + bs, staging_slots=n)
        self.verifier = LookupVerifier.from_config(root_dir, cfg, logger=logger)
        self._timeout = float(cfg.get("nvmekv_op_timeout_s", 20.0))
        self._pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="nvmekv-tier")
        self._jobs: dict[int, _Job] = {}
        self._lock = threading.Lock()
        self._lookup = _TierLookup(self, tier_type)
        self.filter: PresenceFilter | None = None
        if _cfg_bool(negative_index) and self.store.enabled:
            self.filter = PresenceFilter(int(cfg.get("nvmekv_negative_index_bits", 1 << 27)))
            threading.Thread(target=self._scan, daemon=True, name="nvmekv-tier-scan").start()
        self.stats = {"neg_miss": 0, "store_blocks": 0, "load_blocks": 0,
                      "load_fail": 0, "store_fail": 0}
        logger.info("nvmekv tier: enabled=%s (%s) prefix=%s block=%d B threads=%d",
                    self.store.enabled, self.store.disabled_reason, self.prefix, bs, n)

    # -- helpers
    def path_of(self, key: OffloadKey) -> str:
        return self.file_mapper.get_file_name(key)

    def _scan(self):
        f = self.filter
        t0 = time.monotonic()
        try:
            n = f.scan_prefix(self.prefix)
        except Exception as e:
            logger.warning("nvmekv tier: presence scan failed: %s", e)
            return
        f.last_scan_s, f.last_scan_files, f.scans = time.monotonic() - t0, n, 1
        f.ready = True

    def _slot(self, chunk_id) -> tuple[int, int]:
        off = int(chunk_id) * self._block_size_bytes
        return off, off + self._block_size_bytes

    # -- SecondaryTierManager
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if not self.store.enabled or not self.verifier.healthy():
            return LookupResult.MISS
        f = self.filter
        if f is not None and f.usable() and not f.maybe(
                get_offload_block_hash(key), get_offload_group_idx(key)):
            self.stats["neg_miss"] += 1
            return LookupResult.MISS
        r = self._lookup.lookup(key, req_context)
        if r is None:
            return LookupResult.RETRY
        return LookupResult.HIT if r else LookupResult.MISS

    def submit_store(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        view, futs = self._view, []
        for key, cid in zip(keys, job_metadata.chunk_ids):
            a, b = self._slot(cid)

            def copy_in(i, v, a=a, b=b):
                v[:] = view[a:b]
            futs.append(self._pool.submit(self.store.write_file, self.path_of(key),
                                          [(0, b - a)], copy_in, True))
        with self._lock:
            self._jobs[job_metadata.job_id] = _Job(job_metadata.job_id, keys, futs, False,
                                                   len(keys) * self._block_size_bytes)

    def submit_load(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        view, futs = self._view, []
        for key, cid in zip(keys, job_metadata.chunk_ids):
            a, b = self._slot(cid)

            def copy_out(i, v, a=a, b=b):
                view[a:b] = v  # only after full verification (read_file)
            futs.append(self._pool.submit(self.store.read_file, self.path_of(key),
                                          [(0, b - a)], copy_out))
        with self._lock:
            self._jobs[job_metadata.job_id] = _Job(job_metadata.job_id, keys, futs, True,
                                                   len(keys) * self._block_size_bytes)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        out = []
        with self._lock:
            done = [j for j in self._jobs.values() if all(f.done() for f in j.futs)]
            for j in done:
                del self._jobs[j.job_id]
        for j in done:
            ok = [f.exception() is None for f in j.futs]
            dt = time.monotonic() - j.t0
            if j.is_load:
                self.stats["load_blocks"] += sum(ok)
                good = [k for k, o in zip(j.keys, ok) if o]
                bad = [k for k, o in zip(j.keys, ok) if not o]
                if bad:
                    self.stats["load_fail"] += len(bad)
                    self._lookup.mark_miss(bad)
                    out.append(JobResult(job_id=j.job_id, success=False,
                                         successful_keys=tuple(good) or None,
                                         transfer_time=dt,
                                         transfer_bytes=len(good) * self._block_size_bytes))
                    continue
                out.append(JobResult(job_id=j.job_id, success=True, transfer_time=dt,
                                     transfer_bytes=j.nbytes))
            else:
                success = all(ok)
                self.stats["store_blocks"] += sum(ok)
                if not success:
                    self.stats["store_fail"] += len(ok) - sum(ok)
                stored = [k for k, o in zip(j.keys, ok) if o]
                if stored:
                    self._lookup.mark_present(stored)
                    if self.filter is not None:
                        for k in stored:
                            self.filter.add(get_offload_block_hash(k), get_offload_group_idx(k))
                out.append(JobResult(job_id=j.job_id, success=success, transfer_time=dt,
                                     transfer_bytes=len(stored) * self._block_size_bytes))
        return out

    def has_pending_work(self) -> bool:
        with self._lock:
            return bool(self._jobs)

    def drain_jobs(self) -> None:
        with self._lock:
            futs: list[Future] = [f for j in self._jobs.values() for f in j.futs]
        for f in futs:
            try:
                f.result()
            except Exception:
                pass

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup.cleanup(req_context.req_id)

    def on_schedule_end(self, context) -> None:
        self._lookup.flush()

    def shutdown(self) -> None:
        try:
            self._lookup.shutdown()
        finally:
            self.drain_jobs()
            self._pool.shutdown(wait=True)
            self.store.clean_shutdown()
