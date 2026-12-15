# SPDX-License-Identifier: Apache-2.0
"""Hardened out-of-tree FS offloading backend for vLLM (class SafeFSBackend).

Enable with kv_connector_extra_config:
    spec_name: SafeFSOffloadingSpec           (verifying lookups, see safe_fs_spec.py)
    spec_module_path: nvmekv.safe_fs_spec
    fs_backend: SafeFSBackend
    fs_backend_module_path: nvmekv.safe_fs_backend   (package installed in the image)
    root_dir: <mount>/kv
    nvmekv_expect_volume_id: <id from tools/nvmekv-init.py>
plus kv_load_failure_policy="recompute" and NO sync_load_budget_bytes.

GPU<->file path (no GDS): GPU -> pinned host (torch copy) -> file, and
file -> pinned host -> checksum verify -> GPU.  All integrity logic lives in
safe_blockfile.py.  This module has no side effects at import time.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.worker import FileOp, ThreadPoolFSWorker

from .safe_blockfile import (HDR_SIZE, SafeBlockStore, current_load_failure_policy,
                             load_policy_problem, submit_timed, write_layout)

logger = init_logger(__name__)


class _DevBuf:
    """Raw device range as a __cuda_array_interface__ object, so that torch
    aliases it (zero copy) inside ITS OWN CUDA context.  No second libcudart."""

    def __init__(self, ptr: int, n: int):
        self.__cuda_array_interface__ = {
            "shape": (n,), "typestr": "|u1", "data": (int(ptr), False),
            "version": 2, "strides": None}


class TorchCopy:
    """Synchronous (from the caller's point of view) device<->host copies with
    torch.  Every I/O thread owns one torch.cuda.Stream (<= #threads streams)
    and synchronizes it before returning, so a completion reported to the
    connector means the bytes are in place: ordering against compute relies on
    host-side completion only, never on stream order.  Correct for pageable or
    pinned host memory (pinned just makes it faster)."""

    def __init__(self, device: torch.device):
        self.device = device
        self._tls = threading.local()

    def _stream(self):
        s = getattr(self._tls, "s", None)
        if s is None:
            s = torch.cuda.Stream(device=self.device)
            self._tls.s = s
        return s

    def _dev(self, ptr: int, n: int) -> torch.Tensor:
        return torch.as_tensor(_DevBuf(ptr, n), device=self.device)

    def d2h(self, dev_ptr: int, n: int, host: memoryview):
        h = torch.frombuffer(host, dtype=torch.uint8, count=n)
        s = self._stream()
        with torch.cuda.device(self.device), torch.cuda.stream(s):
            h.copy_(self._dev(dev_ptr, n), non_blocking=True)
        s.synchronize()

    def h2d(self, host: memoryview, dev_ptr: int, n: int):
        h = torch.frombuffer(host, dtype=torch.uint8, count=n)
        s = self._stream()
        with torch.cuda.device(self.device), torch.cuda.stream(s):
            self._dev(dev_ptr, n).copy_(h, non_blocking=True)
        s.synchronize()


def _pinned_factory(n: int):
    t = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    return t.numpy()  # keeps the tensor alive via .base


def max_file_bytes(kv_caches, blocks_per_file: int) -> int | None:
    """Upper bound of one file's payload (+ header) from the canonical layout."""
    try:
        best = 0
        for refs in kv_caches.group_data_refs:
            tot = 0
            for r in refs:
                pg = int(r.page_size_bytes)
                m = getattr(r, "mapping", None)
                if m is not None:
                    pg = max(pg, int(m.canonical_page_size_bytes))
                tot += pg * blocks_per_file
            best = max(best, tot)
        return best + HDR_SIZE if best else None
    except Exception:
        return None


class SafeFSBackend(ThreadPoolFSWorker):
    def __init__(self, file_mapper: FileMapper, blocks_per_file: int,
                 device: torch.device, kv_caches: CanonicalKVCaches,
                 root_dir: str, extra_config: dict[str, Any]):
        cfg = dict(extra_config)
        threads = int(cfg.get("nvmekv_io_threads", 16))
        super().__init__(file_mapper=file_mapper, blocks_per_file=blocks_per_file,
                         device=device, max_io_threads=threads)
        self._timeout = float(cfg.get("nvmekv_op_timeout_s", 20.0))
        self._wait_cap = float(cfg.get("nvmekv_wait_cap_s", 60.0))
        self._device = device
        self._copy: TorchCopy | None = None
        on_cuda = device is not None and device.type == "cuda"
        # Bounded pinned staging, allocated ONCE here (never at serve time):
        # slots * slot_bytes <= nvmekv_pinned_budget_bytes.
        sbytes = int(cfg.get("nvmekv_staging_bytes", 0)) or (
            max_file_bytes(kv_caches, blocks_per_file) if kv_caches is not None else None)
        slots = int(cfg.get("nvmekv_staging_slots", min(threads, 8)))
        budget = int(cfg.get("nvmekv_pinned_budget_bytes", 4 << 30))
        over_budget = None
        if sbytes and on_cuda:
            if sbytes * 2 > budget:
                over_budget = (f"2 staging slots of {sbytes} B exceed nvmekv_pinned_budget_bytes "
                               f"{budget}; raise the budget or set nvmekv_staging_bytes")
                sbytes = None
            else:
                slots = max(2, min(slots, budget // sbytes))
        factory = _pinned_factory if on_cuda else None
        # SafeBlockStore never raises; on any init problem (incl. a failed pinned
        # allocation) it is disabled.
        self._store = SafeBlockStore.from_config(
            root_dir, cfg, logger=logger, staging_factory=factory,
            staging_bytes=sbytes, staging_slots=slots)
        # Publish the path this worker actually writes to: the scheduler's own
        # FileMapper can hash different parallelism fields into another folder.
        # A failure only costs hits: the scheduler returns NO prefix unless
        # every live epoch has a valid record, so all its lookups miss (fail
        # closed); stores stay usable.
        self._publish_layout(file_mapper, root_dir)
        if over_budget:
            self._store._disable(over_budget)
        if self._store.pool is not None:
            logger.info("nvmekv: staging pool %d x %d B = %.2f GiB%s", self._store.pool.slots,
                        self._store.pool.slot_bytes, self._store.pool.total_bytes / 2**30,
                        " (pinned)" if on_cuda else "")
        if on_cuda and self._store.enabled:
            try:
                self._copy = TorchCopy(device)
                self._selftest()
            except Exception as e:  # CUDA / copy path unusable: fail closed at start
                self._store._disable(f"device copy self-test failed: {type(e).__name__}: {e}")
        # A failed load must become a recompute, never a failed request or an
        # engine crash: refuse to serve (disabled + published to the scheduler)
        # under a configuration where it would not.
        policy = current_load_failure_policy()
        problem = load_policy_problem(policy, cfg)
        if problem is not None and not cfg.get("nvmekv_allow_unsafe_policy"):
            self._store._disable(f"unsafe load-failure configuration: {problem}")
        elif policy is None:
            logger.warning("nvmekv: kv_load_failure_policy could not be determined here; "
                           "it MUST be 'recompute' (default is 'fail': failed loads would "
                           "fail requests)")
        logger.info("nvmekv backend: enabled=%s reason=%s epoch=%s",
                    self._store.enabled, self._store.disabled_reason,
                    f"{self._store.epoch.id:016x}" if self._store.epoch else None)

    def _publish_layout(self, file_mapper, root_dir: str) -> None:
        """Publish `<root>/.nvmekv/layout/<epoch>.json` (atomic) once the
        epoch is registered.  Never disables the backend: without the record
        the scheduler uses no prefix at all (every live epoch needs a valid
        record), so all lookups miss (fail closed)."""
        ep = self._store.epoch
        if ep is None:
            logger.warning("nvmekv: no layout record published: no epoch registered "
                           "(backend disabled: %s)", self._store.disabled_reason)
            return
        if not self._store.enabled:
            logger.warning("nvmekv: no layout record published: backend disabled (%s)",
                           self._store.disabled_reason)
            return
        try:
            if not self._store._mount_ok():
                logger.warning("nvmekv: no layout record published: mount guard failed "
                               "(%s); never writing to a wrong filesystem",
                               self._store.disabled_reason
                               or getattr(self._store.guard, "reason", ""))
                return  # never publish onto a wrong filesystem
            fields = file_mapper.fields
            prefix = f"{file_mapper.base_path}_r{file_mapper.rank}"
            fields_sha = hashlib.sha256(
                json.dumps(fields, sort_keys=True).encode()).hexdigest()
            write_layout(root_dir, ep.id, os.getpid(), prefix, fields_sha)
            logger.info("nvmekv: published worker prefix %s (epoch %016x)",
                        prefix, ep.id)
        except Exception as e:
            logger.error("nvmekv: cannot publish the worker layout prefix "
                         "(%s: %s); the scheduler will use NO worker prefix "
                         "(all lookups miss; stores still work)", type(e).__name__, e)

    # -- host<->device primitives (overridable in tests)
    def _selftest(self):
        """Round trip a random pattern GPU->host->GPU through the real copy
        path at engine start (runs only inside a real CUDA worker)."""
        n = 1 << 20
        with torch.cuda.device(self._device):
            torch.cuda.synchronize()
            pat = torch.randint(0, 256, (n,), dtype=torch.uint8, device=self._device)
            back = torch.zeros(n, dtype=torch.uint8, device=self._device)
            host = bytearray(n)
            self._copy.d2h(pat.data_ptr(), n, memoryview(host))
            if bytes(host) != bytes(pat.cpu().numpy()):
                raise RuntimeError("d2h mismatch")
            self._copy.h2d(memoryview(host), back.data_ptr(), n)
            torch.cuda.synchronize()
            if not torch.equal(pat, back):
                raise RuntimeError("h2d mismatch")

    def _d2h(self, op: FileOp, view: memoryview):
        if self._copy is None:
            raise RuntimeError("no device copy path (device is not cuda)")
        self._copy.d2h(op.device_ptr, op.size_bytes, view)

    def _h2d(self, op: FileOp, view: memoryview):
        if self._copy is None:
            raise RuntimeError("no device copy path (device is not cuda)")
        self._copy.h2d(view, op.device_ptr, op.size_bytes)

    # -- ThreadPoolFSWorker API
    def write_block(self, file_path: str, ops: list[FileOp]) -> None:
        spans = [(o.file_offset, o.size_bytes) for o in ops]
        self._store.write_file(file_path, spans, lambda i, v: self._d2h(ops[i], v), strict=True)

    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        spans = [(o.file_offset, o.size_bytes) for o in ops]
        self._store.read_file(file_path, spans, lambda i, v: self._h2d(ops[i], v))

    def submit_io(self, file_ops, is_store, ready_event):
        fn = self.write_block if is_store else self.read_block
        return [
            submit_timed(self._pool, fn, path, ops, pre=ready_event.synchronize,
                         timeout=self._timeout, breaker=self._store.breaker,
                         stall_timeout=self._store.copy_stall_s,
                         on_stall=self._store.on_copy_stall,
                         label=("store " if is_store else "load ") + os.path.basename(path))
            for path, ops in file_ops
        ]

    # -- never let an I/O error escape through wait()/shutdown()
    def wait(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            t = self._transfers.get(job_id)
            if t is not None:
                for c in t.completions:
                    try:
                        # bounded: a load stalled inside its device copy can not be
                        # abandoned (its destination stays reserved), but the engine
                        # must not hang here forever
                        c.result(timeout=self._wait_cap)
                    except Exception as e:  # recorded again by get_finished
                        logger.warning("nvmekv: job %d I/O failed in wait(): %s", job_id, e)

    def shutdown(self) -> None:
        try:
            for t in list(self._transfers.values()):
                for c in t.completions:
                    try:
                        c.result(timeout=self._wait_cap)
                    except Exception as e:
                        logger.warning("nvmekv: I/O failed at shutdown: %s", e)
        finally:
            self._transfers.clear()
            try:
                self.shutdown_dispatch()
            finally:
                self.shutdown_backend()

    def shutdown_dispatch(self) -> None:
        # a hung I/O thread cannot be killed: do not block shutdown on it
        hung = self._store.breaker.timeouts > 0
        self._pool.shutdown(wait=not hung, cancel_futures=True)

    def shutdown_backend(self) -> None:
        self._store.clean_shutdown()  # clean-epoch marker
