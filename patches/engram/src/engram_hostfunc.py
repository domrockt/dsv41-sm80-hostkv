# SPDX-License-Identifier: Apache-2.0
"""Engram row lookup as a CUDA host node (rig patch, ``VLLM_DSV41_ENGRAM_HOSTFUNC=1``).

For CPU-only SHM Engram tables (``VLLM_DSV41_ENGRAM_SHM_DIR`` + ``VLLM_DSV41_ENGRAM_SHM_REGISTER=0``,
shard files on NVMe) the upstream path gathers rows on a Python worker thread, which cannot live inside
a CUDA graph. This module enqueues the whole lookup as stream work instead:

    current: ids -> dev_ids (+ padding -> -1), record start
    prefetch stream: wait start -> D2H dev_ids -> host_ids (pinned)
                     -> cudaLaunchHostFunc(ers_lookup_host)  [pure C: pread/preadv2 into pinned staging]
                     -> H2D host_w/host_s -> dev_w/dev_s -> _engram_dequant_staged_kernel -> rows
                     -> record done

Every step is legal inside stream capture (no allocation, no sync, no Python on the host node), so the
same code runs eagerly, inside PIECEWISE eager breaks and inside FULL decode graphs.

Dequant semantics: _engram_dequant_staged_kernel decodes E4M3 0x7F/0xFF as +-480*scale (like the upstream
GPU/UVA and COMPACT_H2D paths, engram.py:1281-1286/1316-1325), not as NaN like the default bf16 CPU gather
(engram_cpu_gather.cpp:41-42). All other codes are bit-identical. VERIFY therefore checks against an
independent CPU reference with the kernel's semantics and reports NaN codes separately.

Host-function pattern adapted from zebgop dsv41reap-pp overlay/engram_ssd/engram_ssd.py (Apache-2.0);
see NOTICE next to the patch sources.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import threading
import time
from pathlib import Path

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_DSV41_ENGRAM_HOSTFUNC"
ABI = 2

FLAG_NOWAIT = 1
FLAG_FADV_RANDOM = 2
FLAG_SCALES_MMAP = 4
FLAG_SCALES_RAM = 8
FLAG_ZERO = 16
FLAG_SCALES_PREFETCH = 32
FLAG_ABORT_ON_IO_ERROR = 64
FLAG_LOCK_SCALES = 128

STAT_NAMES = (
    "lookups", "rows_total", "rows_zero", "w_hits", "w_misses", "s_misses",
    "ns_total", "ns_max", "pool_calls", "inline_calls", "nowait_disabled", "max_rows",
    "io_errors", "io_retries", "scale_locked_bytes",
)

# Upstream background dequant budget (engram.py:2539-2545): VLLM_DSV41_ENGRAM_PREFETCH_SMS or 8 SMs.
_BG_DEFAULT_SMS = 8


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _env(name: str, default: str) -> str:
    return os.environ.get(f"{ENV}_{name}", default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def stream_per_layer() -> bool:
    return _env("STREAM_PER_LAYER", "0") == "1"


class _Work(ctypes.Structure):
    # Mirror of ers_work in engram_rowstore.cpp (sizeof == 40).
    _fields_ = [
        ("store", ctypes.c_void_p),
        ("ids", ctypes.c_void_p),
        ("w_out", ctypes.c_void_p),
        ("s_out", ctypes.c_void_p),
        ("num_tokens", ctypes.c_int64),
    ]


_LIB: ctypes.CDLL | None = None
_LIB_LOCK = threading.Lock()


def _lib_path() -> str:
    override = os.environ.get(f"{ENV}_LIB")
    if override:
        return override
    return str(Path(__file__).with_name("_dsv41_engram_rowstore.so"))


def _lib() -> ctypes.CDLL:
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        lib = ctypes.CDLL(_lib_path())
        P, I32, I64, U32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32
        lib.ers_abi_version.argtypes, lib.ers_abi_version.restype = [], I32
        lib.ers_work_size.argtypes, lib.ers_work_size.restype = [], I32
        lib.ers_open.argtypes = [I32, I32, I32, I32, I64, I64, I32, U32, ctypes.c_char_p, I32]
        lib.ers_open.restype = P
        lib.ers_add_segment.argtypes = [P, ctypes.c_char_p, ctypes.c_char_p, I64, I64, I64, ctypes.c_char_p, I32]
        lib.ers_add_segment.restype = I32
        lib.ers_finalize.argtypes, lib.ers_finalize.restype = [P, ctypes.c_char_p, I32], I32
        lib.ers_lookup_host.argtypes, lib.ers_lookup_host.restype = [P], None
        lib.ers_lookup_sync.argtypes, lib.ers_lookup_sync.restype = [P, P, I64, P, P], I32
        lib.ers_stats.argtypes, lib.ers_stats.restype = [P, P, I32], None
        lib.ers_trace.argtypes, lib.ers_trace.restype = [P, P, I32], I32
        lib.ers_close.argtypes, lib.ers_close.restype = [P], None
        if lib.ers_abi_version() != ABI:  # before touching symbols an older .so does not have
            raise RuntimeError(f"{_lib_path()}: ABI {lib.ers_abi_version()} != {ABI} (rebuild the .so)")
        lib.ers_error.argtypes, lib.ers_error.restype = [P, ctypes.c_char_p, I32], I32
        lib.ers_num_stats.argtypes, lib.ers_num_stats.restype = [], I32
        if lib.ers_num_stats() != len(STAT_NAMES):
            raise RuntimeError(f"{_lib_path()}: {lib.ers_num_stats()} stats != {len(STAT_NAMES)}")
        if lib.ers_work_size() != ctypes.sizeof(_Work):
            raise RuntimeError(f"{_lib_path()}: sizeof(ers_work)={lib.ers_work_size()} != {ctypes.sizeof(_Work)}")
        _LIB = lib
        return lib


def flags_from_env() -> int:
    flags = FLAG_FADV_RANDOM
    if _env("NOWAIT", "1") == "1":
        flags |= FLAG_NOWAIT
    if _env("MLOCK", "1") == "1":
        flags |= FLAG_LOCK_SCALES
    if _env("ABORT_ON_IO_ERROR", "0") == "1":
        flags |= FLAG_ABORT_ON_IO_ERROR
    # Default "ram" (review 2026-12-01): an anonymous, mlocked copy of this rank's scale rows (~0.72 GiB
    # per rank and layer, ~5.7 GiB in total) is read once at start-up; no page faults, no SIGBUS risk.
    scales = _env("SCALES", "ram")
    if scales == "mmap":
        flags |= FLAG_SCALES_MMAP
    elif scales == "ram":
        flags |= FLAG_SCALES_RAM
    elif scales == "pread":
        flags |= FLAG_SCALES_PREFETCH
    else:
        raise ValueError(f"{ENV}_SCALES={scales!r} (expected mmap|ram|pread)")
    if _env("ZERO", "0") == "1":
        flags |= FLAG_ZERO
    return flags


def scales_name(flags: int) -> str:
    return "mmap" if flags & FLAG_SCALES_MMAP else "ram" if flags & FLAG_SCALES_RAM else "pread"


class RowStore:
    """Thin ctypes owner of one ers_store (also used by the offline tests)."""

    def __init__(self, row_bytes: int, scale_bytes: int, valid_heads: int, part_heads: int,
                 vocab_start: int, vocab_end: int, segments, nthreads: int, flags: int) -> None:
        lib = _lib()
        err = ctypes.create_string_buffer(512)
        self._lib = lib
        self.handle = lib.ers_open(row_bytes, scale_bytes, valid_heads, part_heads, vocab_start,
                                   vocab_end, nthreads, flags, err, len(err))
        if not self.handle:
            raise RuntimeError(err.value.decode(errors="replace"))
        try:
            for w_path, s_path, g0, g1, off in segments:
                if lib.ers_add_segment(self.handle, str(w_path).encode(), str(s_path).encode(),
                                       int(g0), int(g1), int(off), err, len(err)):
                    raise RuntimeError(err.value.decode(errors="replace"))
            if lib.ers_finalize(self.handle, err, len(err)):
                raise RuntimeError(err.value.decode(errors="replace"))
        except Exception:
            lib.ers_close(self.handle)
            self.handle = None
            raise

    def lookup_sync(self, ids: np.ndarray, w_out: np.ndarray, s_out: np.ndarray) -> None:
        assert ids.dtype == np.int32 and ids.flags.c_contiguous
        assert w_out.flags.c_contiguous and s_out.flags.c_contiguous
        rc = self._lib.ers_lookup_sync(self.handle, ids.ctypes.data, ids.shape[0],
                                       w_out.ctypes.data, s_out.ctypes.data)
        if rc:
            raise RuntimeError(f"ers_lookup_sync rc={rc}")

    def la_prefetch(self, hasher: int, tokens: np.ndarray, n_ctx: int, n: int, layer: int, col0: int, ncols: int,
                    mode: int) -> int:
        """Lookahead (any thread; ctypes releases the GIL): hash tokens[n_ctx:] and request their weight pages.
        Holds _LA_STORE_LOCK so close() never frees the store under the call. Pages requested, or < 0."""
        assert tokens.dtype == np.int32 and tokens.flags.c_contiguous and tokens.shape[0] == n_ctx + n
        with _LA_STORE_LOCK:
            if not self.handle:
                return 0
            return int(self._lib.ers_la_prefetch_tokens(self.handle, hasher, tokens.ctypes.data, n_ctx, n, layer,
                                                        col0, ncols, mode))

    def la_stats(self) -> dict[str, int]:
        out = (ctypes.c_uint64 * len(LA_STAT_NAMES))()
        with _LA_STORE_LOCK:
            if self.handle and getattr(self._lib, "_la_declared", False):
                self._lib.ers_la_stats(self.handle, out, len(LA_STAT_NAMES))
        return dict(zip(LA_STAT_NAMES, (int(x) for x in out)))

    def stats(self) -> dict[str, int]:
        n = len(STAT_NAMES)
        out = (ctypes.c_uint64 * n)()
        self._lib.ers_stats(self.handle, out, n)
        return dict(zip(STAT_NAMES, list(out)))

    def error(self) -> tuple[int, str]:
        """(persistent I/O errors since open, text of the first one)."""
        if not self.handle:
            return 0, ""
        msg = ctypes.create_string_buffer(512)
        n = int(self._lib.ers_error(self.handle, msg, len(msg)))
        return n, msg.value.decode(errors="replace")

    def trace(self, max_events: int = 4096) -> np.ndarray:
        out = np.zeros((max_events, 4), dtype=np.uint64)
        n = self._lib.ers_trace(self.handle, out.ctypes.data, max_events)
        return out[:n]

    def close(self) -> None:
        with _LA_STORE_LOCK:  # waits for a running lookahead prefetch call (la_prefetch); no-op without one
            handle, self.handle = self.handle, None
        if handle:
            self._lib.ers_close(handle)


# --------------------------------------------------------------------------- launcher


def _loaded_lib(prefix: str) -> str | None:
    """Path of an already loaded shared object whose basename starts with ``prefix``."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.split(None, 5)
                if len(parts) == 6:
                    path = parts[5].strip()
                    if os.path.basename(path).startswith(prefix):
                        return path
    except OSError:
        pass
    return None


_LAUNCH = None
_LAUNCH_MODE = ""


def _launcher():
    """Return (launch(stream_handle, fn_ptr, user_ptr) -> int, mode).

    VLLM_DSV41_ENGRAM_HOSTFUNC_LAUNCH=auto|cudart|driver (default auto):
      cudart: the libcudart instance torch itself loaded (found in /proc/self/maps), cudaLaunchHostFunc
      driver: libcuda.so.1 cuLaunchHostFunc (CUstream == cudaStream_t; torch's primary context is current)
    Deliberately no glob over /usr/local/cuda*: a second runtime would own different stream objects.
    """
    global _LAUNCH, _LAUNCH_MODE
    if _LAUNCH is not None:
        return _LAUNCH, _LAUNCH_MODE
    torch.cuda.init()
    mode = _env("LAUNCH", "auto")
    fn = None
    if mode in ("auto", "cudart"):
        path = _loaded_lib("libcudart.so")
        if path:
            fn = ctypes.CDLL(path).cudaLaunchHostFunc
            _LAUNCH_MODE = f"cudart:{os.path.basename(path)}"
        elif mode == "cudart":
            raise RuntimeError("libcudart.so is not loaded in this process (statically linked torch?)")
    if fn is None:
        if mode not in ("auto", "driver"):
            raise ValueError(f"{ENV}_LAUNCH={mode!r} (expected auto|cudart|driver)")
        fn = ctypes.CDLL("libcuda.so.1").cuLaunchHostFunc
        _LAUNCH_MODE = "driver"
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    _LAUNCH = fn
    return _LAUNCH, _LAUNCH_MODE


# --------------------------------------------------------------------------- helpers

_KEEPALIVE: list[object] = []
_INSTANCES: list["HostFuncLookup"] = []  # per process (= rank): one per Engram layer

# --------------------------------------------------------------------------- lookahead prefetch (v2)
# VLLM_DSV41_ENGRAM_LOOKAHEAD=<chunks> (default 0 = off; engram_lookahead.py). Nothing below runs unless the
# feature is on: build_lookahead() is only called by DeepseekV41ModelState when the variable asks for it.

LA_VERSION = 2
LA_STAT_NAMES = ("calls", "rows", "pages", "ns", "cut")
_LOOKAHEADS: list = []  # EngramLookahead of this process (at most one)
_LA_HASHERS: list[int] = []  # C LaHasher handles (freed once every lookahead thread has ended)
_LA_STORE_LOCK = threading.Lock()  # a prefetch call and RowStore.close never overlap (no use-after-free)
_LA_ATEXIT = False


def _la_lib() -> ctypes.CDLL | None:
    """The row-store library with its lookahead entry points declared, or None (older .so)."""
    lib = _lib()
    if getattr(lib, "_la_declared", False):
        return lib
    if not hasattr(lib, "ers_la_version"):
        return None
    P, I32, I64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
    lib.ers_la_version.argtypes, lib.ers_la_version.restype = [], I32
    if lib.ers_la_version() != LA_VERSION:
        return None
    lib.ers_la_num_stats.argtypes, lib.ers_la_num_stats.restype = [], I32
    if lib.ers_la_num_stats() != len(LA_STAT_NAMES):
        return None
    lib.ers_la_hasher_new.argtypes = [P, I64, I64, I64, I32, I32, I32, P, P, P]
    lib.ers_la_hasher_new.restype = P
    lib.ers_la_hasher_free.argtypes, lib.ers_la_hasher_free.restype = [P], None
    lib.ers_la_hash.argtypes, lib.ers_la_hash.restype = [P, P, I64, I64, I32, I32, I32, P], I32
    lib.ers_la_prefetch_tokens.argtypes = [P, P, P, I64, I64, I32, I32, I32, I32]
    lib.ers_la_prefetch_tokens.restype = I64
    lib.ers_la_stats.argtypes, lib.ers_la_stats.restype = [P, P, I32], None
    lib.ers_la_cancel.argtypes, lib.ers_la_cancel.restype = [I32], None
    lib._la_declared = True
    return lib


def _la_target(store: "RowStore", hasher: int, layer: int, col0: int, ncols: int, mode: int,
               tokens: np.ndarray, n_ctx: int, n: int) -> int:
    return store.la_prefetch(hasher, tokens, n_ctx, n, layer, col0, ncols, mode)


def build_lookahead(model, settings):
    """The prefetcher of this rank's row stores, or None. Called lazily by DeepseekV41ModelState (via
    engram_lookahead.EngineHooks) on the first request, i.e. after every Engram layer is set up. Logs exactly
    one line: INFO "on, ..." or WARNING "off (reason)". Exceptions propagate to EngineHooks (logged there)."""
    import atexit
    import functools

    from . import engram_lookahead as ela

    global _LA_ATEXIT
    rank = _rank()

    def off(why: str):
        logger.warning("engram lookahead rank %d: off (%s=%d requested, but %s)", rank, ela.ENV, settings.chunks, why)
        return None

    if _LOOKAHEADS:
        return off("a lookahead already runs in this process")
    insts = [i for i in _INSTANCES if i.store is not None and i.store.handle]
    if not insts:
        return off("this rank has no Engram host-function row stores (VLLM_DSV41_ENGRAM_HOSTFUNC path not in use)")
    lib = _la_lib()
    if lib is None:
        return off(f"{_lib_path()} has no lookahead v{LA_VERSION} entry points (rebuild the .so)")
    from .engram import NgramHashState
    from .mm_preprocess import IMAGE_SENTINEL_BASE_ID

    eh = next((m for m in model.modules() if isinstance(m, NgramHashState)), None)
    if eh is None:
        return off("the model has no NgramHashState")
    token_map = np.ascontiguousarray(eh.token_map.detach().cpu().numpy(), dtype=np.int32)
    mult = np.ascontiguousarray(eh.multipliers.detach().cpu().numpy(), dtype=np.int64)
    num_layers, max_ngram = mult.shape
    primes = np.ascontiguousarray(eh.primes.detach().cpu().numpy(), dtype=np.int64).reshape(num_layers, -1)
    offsets = np.ascontiguousarray(eh.offsets.detach().cpu().numpy(), dtype=np.int64).reshape(num_layers, -1)
    cols = primes.shape[1]
    heads = cols // (max_ngram - 1)
    if offsets.shape != primes.shape or heads * (max_ngram - 1) != cols:
        return off(f"unexpected hash parameter shapes (multipliers {mult.shape}, primes {primes.shape}, "
                   f"offsets {offsets.shape})")
    layer_ids = [int(x) for x in eh.layout.layer_ids]
    plan = []
    for i in insts:
        if int(i.layer) not in layer_ids or i.hs < 0 or i.vh <= 0 or i.hs + i.vh > cols:
            return off(f"layer {i.layer} (head columns [{i.hs}, {i.hs + i.vh})) does not match the hash layout "
                       f"(layers {layer_ids}, {cols} columns)")
        plan.append((i, layer_ids.index(int(i.layer))))
    pad_id = int(eh.pad_id)
    h = lib.ers_la_hasher_new(token_map.ctypes.data, token_map.shape[0], pad_id, IMAGE_SENTINEL_BASE_ID, num_layers,
                              max_ngram, heads, mult.ctypes.data, primes.ctypes.data, offsets.ctypes.data)
    if not h:
        return off("ers_la_hasher_new rejected the hash parameters")
    keep = False
    try:
        # Self-check of the C++ hash against the NumPy reference (64 positions incl. the request start and an
        # image sentinel; ~1 ms, once per rank).
        rng = np.random.default_rng(rank + 1)
        tok = rng.integers(0, token_map.shape[0], 64).astype(np.int32)
        tok[37] = IMAGE_SENTINEL_BASE_ID
        for i, li in plan:
            got = np.empty((64, i.vh), dtype=np.int32)
            rc = lib.ers_la_hash(h, tok.ctypes.data, 0, 64, li, i.hs, i.vh, got.ctypes.data)
            ref = ela.reference_hash(tok, 0, 64, token_map=token_map, pad_id=pad_id, multipliers=mult,
                                     primes=primes, offsets=offsets, layer=li, col0=i.hs, ncols=i.vh,
                                     dead_token=IMAGE_SENTINEL_BASE_ID)
            if rc != 0 or not np.array_equal(got, ref):
                return off(f"the C++ hash self-check failed for layer {i.layer} (rc={rc}, "
                           f"{int((got != ref).sum())} of {ref.size} ids differ)")
        targets = [functools.partial(_la_target, i.store, h, li, i.hs, i.vh, settings.mode) for i, li in plan]
        try:
            from vllm.utils.gc_utils import gc_untrack
        except Exception:  # noqa: BLE001
            gc_untrack = None
        la = ela.EngramLookahead(targets, settings.chunks, ctx_tokens=max_ngram - 1, rank=rank, log=logger,
                                 cancel=lib.ers_la_cancel, untrack=gc_untrack, name=f"engram-lookahead-r{rank}")
        keep = True
    finally:
        if not keep:
            lib.ers_la_hasher_free(h)
    _LA_HASHERS.append(h)
    _LOOKAHEADS.append(la)
    if not _LA_ATEXIT:
        _LA_ATEXIT = True
        atexit.register(_close_lookaheads, 1.0)
    logger.info("engram lookahead rank %d: on, %d chunk(s) ahead, mode %s, layers %s, head columns %s, piece %d "
                "tokens, queue %d ranges, min %d tokens", rank, settings.chunks, settings.mode_name,
                [int(i.layer) for i, _ in plan], [(i.hs, i.hs + i.vh) for i, _ in plan], la.piece, la.max_queue,
                la.min_tokens)
    return la


def _close_lookaheads(timeout: float = 5.0) -> None:
    """Stop this process's lookahead thread(s); frees the C hashers once no prefetch call can use them."""
    ended = True
    while _LOOKAHEADS:
        la = _LOOKAHEADS.pop()
        try:
            ended = la.close(timeout) and ended
        except Exception:  # noqa: BLE001
            ended = False
    if ended and _LA_HASHERS:
        lib = _la_lib()
        while _LA_HASHERS:
            h = _LA_HASHERS.pop()
            if lib is not None:
                lib.ers_la_hasher_free(h)


def _la_counters(store: "RowStore") -> dict[str, int] | None:
    """Cumulative lookahead counters for the 60 s stats line (None when no lookahead was built)."""
    if not _LOOKAHEADS:
        return None
    la = _LOOKAHEADS[0]
    c = la.counters()
    return {"req": c["req"], "pages": store.la_stats().get("pages", 0), "dropped": c["dropped"], "err": c["err"],
            "off": int(la.off)}


def trace_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of b's host-callback time that overlaps a's (rows of (t0_ns, t1_ns, rows, misses))."""
    if not len(a) or not len(b):
        return 0.0
    a = a[np.argsort(a[:, 0])]
    b = b[np.argsort(b[:, 0])]
    i = j = 0
    inter = 0
    while i < len(a) and j < len(b):
        lo = max(int(a[i, 0]), int(b[j, 0]))
        hi = min(int(a[i, 1]), int(b[j, 1]))
        if hi > lo:
            inter += hi - lo
        if int(a[i, 1]) < int(b[j, 1]):
            i += 1
        else:
            j += 1
    total = int((b[:, 1] - b[:, 0]).sum())
    return inter / max(1, total)


def _registered_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
    """Anonymous mmap + cudaHostRegister (not from torch's caching host allocator)."""
    import mmap

    nbytes = dtype.itemsize
    for d in shape:
        nbytes *= d
    size = max(4096, (nbytes + 4095) // 4096 * 4096)
    try:
        mm = mmap.mmap(-1, size)
        buf = (ctypes.c_char * size).from_buffer(mm)
        ptr = ctypes.addressof(buf)
        err = torch.cuda.cudart().cudaHostRegister(ptr, size, 0)
        if int(err) != 0:
            del buf
            mm.close()
            return None
        t = torch.frombuffer(buf, dtype=torch.uint8)[:nbytes].view(dtype).view(shape)
        if not t.is_pinned():
            return None
    except Exception:  # noqa: BLE001
        return None
    _KEEPALIVE.append((mm, buf, t))
    return t


def _pinned(shape: tuple[int, ...], dtype: torch.dtype, device_index: int | None) -> torch.Tensor:
    """Pinned host buffer allocated once, before any capture. Prefers memory that is not owned by
    torch's caching host allocator, so non_blocking copies record no allocator events in a graph."""
    t = None
    if _env("PIN", "exact") == "exact":
        try:
            from vllm.models.deepseek_v41.common.engram import _exact_pinned_tensor

            t = _exact_pinned_tensor(tuple(shape), dtype, device_index)
        except Exception as e:  # noqa: BLE001
            logger.warning("engram hostfunc: _exact_pinned_tensor failed (%s)", e)
    if t is None:
        t = _registered_tensor(tuple(shape), dtype)
    if t is None:
        logger.warning("engram hostfunc: falling back to torch pin_memory=True for %s", shape)
        t = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
    if not t.is_pinned():
        _release_pinned(t)
        raise RuntimeError("engram hostfunc staging is not pinned")
    return t


def _release_pinned(t: torch.Tensor | None) -> None:
    """Free a buffer from _pinned() again (only used when HostFuncLookup set-up fails or is undone;
    the caller has synchronized the device, so no copy still uses it)."""
    if t is None:
        return
    try:
        from vllm.models.deepseek_v41.common import engram as _eg

        keep = getattr(_eg, "_PINNED_KEEPALIVE", None)
        if keep is not None:
            for i, entry in enumerate(keep):  # (buf, tensor, ptr), engram.py:1027
                if entry[1] is t:
                    del keep[i]
                    from cuda.bindings import runtime as cudart

                    cudart.cudaFreeHost(entry[2])
                    return
    except Exception as e:  # noqa: BLE001
        logger.warning("engram hostfunc: releasing cudaHostAlloc staging failed: %s", e)
    for i, (mm, buf, tt) in enumerate(_KEEPALIVE):
        if tt is t:
            del _KEEPALIVE[i]
            try:
                torch.cuda.cudart().cudaHostUnregister(ctypes.addressof(buf))
            except Exception as e:  # noqa: BLE001
                logger.warning("engram hostfunc: cudaHostUnregister failed: %s", e)
            return
    # torch pin_memory=True tensors are returned to the caching host allocator when dropped.


def _capturing() -> bool:
    if torch.cuda.is_current_stream_capturing():
        return True
    try:
        from vllm.models.deepseek_v41.common.engram import _is_graph_capture_active

        return _is_graph_capture_active()
    except Exception:  # noqa: BLE001
        return False


def dequant_reference(w: torch.Tensor, s: torch.Tensor, quant_block: int) -> torch.Tensor:
    """CPU replica of _engram_dequant_staged_kernel (engram.py): uint8 [n, dim] + uint8 [n, dim/qb] -> bf16.
    Bit-exact with the kernel, including its treatment of 0x7F/0xFF (no NaN) and scale byte 0 -> 0."""
    code = w.to(torch.int32)
    mag = code & 0x7F
    normal = ((mag << 20) + (120 << 23)).view(torch.float32)
    sub = (mag & 7).to(torch.float32) * 0.001953125
    dec = torch.where(mag < 8, sub, normal)
    dec = torch.where((code & 0x80) != 0, -dec, dec)
    scale = (s.to(torch.int32) << 23).view(torch.float32).repeat_interleave(quant_block, dim=-1)
    return (dec * scale).to(torch.bfloat16)


def _bf16_mismatches(a: torch.Tensor, b: torch.Tensor) -> int:
    """Bitwise mismatches, ignoring values that are both below the fp32 normal range (GPU FTZ)."""
    ai, bi = a.view(torch.int16), b.view(torch.int16)
    diff = ai != bi
    if not bool(diff.any()):
        return 0
    tiny = (a.float().abs() < 1.2e-38) & (b.float().abs() < 1.2e-38)
    return int((diff & ~tiny).sum())


def _rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:  # noqa: BLE001
        pass
    return -1


def _tp_cpu_group():
    """Gloo group of this rank's TP group, or None (single rank / not initialised)."""
    try:
        from vllm.distributed.parallel_state import get_tp_group, model_parallel_is_initialized

        if not model_parallel_is_initialized():
            return None
        group = get_tp_group()
        return group.cpu_group if group.world_size > 1 else None
    except Exception:  # noqa: BLE001
        return None


def _agree(ok: bool, failed: bool) -> tuple[bool, bool]:
    """(every TP rank ok, some TP rank failed). Every rank reaches HostFuncLookup.create for the same
    Engram layers in the same order (Engram._init_staging during model construction), so this
    collective lines up across ranks."""
    group = _tp_cpu_group()
    if group is None:
        return ok, failed
    import torch.distributed as dist

    t = torch.tensor([int(ok), -int(failed)], dtype=torch.int64, device="cpu")  # vLLM sets cuda as default device during model init
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t[0].item() == 1), bool(t[1].item() < 0)


def _full_decode_graphs() -> bool:
    """True when the configured cudagraph_mode captures FULL graphs (FULL_AND_PIECEWISE, FULL_DECODE_ONLY, FULL)."""
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        mode = cfg.compilation_config.cudagraph_mode if cfg is not None else None
        return bool(mode is not None and mode.has_full_cudagraphs())
    except Exception:  # noqa: BLE001
        return False


@contextlib.contextmanager
def profile_real_reads():
    """Used by model_runner.profile_adaptive_verification (patch E6).

    Upstream profiles adaptive verification with dummy tokens that are all marked padding
    (model_runner.py:1284 -> _dummy_run(is_profile=False) -> make_dummy(is_padding=True), model_runner.py:2195,
    input_batch.py:185), so the host node would skip every row and the verify cost curve would contain no
    Engram I/O. While this context is active, Engram ignores the padding mask (device flag, also honoured by
    the captured FULL graphs) and the caller randomizes the dummy input ids so the hashes spread over the
    table. Yields True when active. VLLM_DSV41_ENGRAM_HOSTFUNC_PROFILE_READS=0 restores upstream behaviour."""
    insts = [i for i in _INSTANCES if i.store is not None]
    if not insts or _env("PROFILE_READS", "1") != "1":
        yield False
        return
    for inst in insts:
        inst._set_honor_padding(False)
    logger.info("engram hostfunc: adaptive-verification profiling with real Engram row reads (%d layer(s))",
                len(insts))
    try:
        yield True
    finally:
        for inst in insts:
            inst._set_honor_padding(True)


_WATCHDOG_LOCK = threading.Lock()
_WATCHDOG_STARTED = False


def _start_io_watchdog() -> None:
    global _WATCHDOG_STARTED
    with _WATCHDOG_LOCK:
        if _WATCHDOG_STARTED:
            return
        _WATCHDOG_STARTED = True
    threading.Thread(target=_io_watchdog_loop, daemon=True, name="engram-hostfunc-io-watchdog").start()


def _io_watchdog_loop() -> None:
    """Surfaces persistent row-read errors that happen inside FULL graph replays (no Python runs there).

    The next eager/PIECEWISE launch raises (HostFuncLookup._check_io) and fails the engine with a readable
    message. If the process is still alive IO_ERROR_KILL_S seconds after the first error (e.g. a pure decode
    phase that only replays FULL graphs), this worker sends itself SIGTERM so the engine shuts down cleanly
    and the crash guard restarts it. Until then the affected rows are served as zeros."""
    try:
        kill_after = float(_env("IO_ERROR_KILL_S", "30"))
    except ValueError:
        kill_after = 30.0
    reported: set[int] = set()
    first_seen: float | None = None
    while True:
        time.sleep(1.0)
        for inst in list(_INSTANCES):
            store = inst.store
            if store is None:
                continue
            n, msg = store.error()
            if n and id(inst) not in reported:
                reported.add(id(inst))
                logger.error("engram hostfunc layer %s rank %d: %d persistent Engram row-read error(s); "
                             "affected rows are served as zeros until the engine stops. First: %s",
                             inst.layer, _rank(), n, msg)
                if first_seen is None:
                    first_seen = time.monotonic()
        if first_seen is not None and kill_after > 0 and time.monotonic() - first_seen >= kill_after:
            logger.critical("engram hostfunc: Engram row-read errors for %.0fs; sending SIGTERM to this worker "
                            "(pid %d) so the engine shuts down (VLLM_DSV41_ENGRAM_HOSTFUNC_IO_ERROR_KILL_S=0 "
                            "disables this)", kill_after, os.getpid())
            os.kill(os.getpid(), signal.SIGTERM)
            return


# --------------------------------------------------------------------------- lookup


def _grid_buckets(budget: int) -> list[int]:
    """Grid sizes _grid() can return for this budget (powers of two below it, plus the budget)."""
    out, g = [], 1
    while g < budget:
        out.append(g)
        g *= 2
    out.append(budget)
    return out


class HostFuncLookup:
    """Per Engram layer and rank: C row store + fixed pinned/device staging + launch logic."""

    @classmethod
    def create(cls, emb, max_tokens: int, device: torch.device) -> HostFuncLookup | None:
        """Collective over the TP group: either every rank uses the host-function path for this layer
        or none does (review 2026-12-01: a per-rank fallback mixed paths and could hang FULL capture)."""
        layer = getattr(emb, "layer_id", None)
        reasons = []
        if not getattr(emb, "_shm_cpu_only", False):
            reasons.append("table is not CPU-only SHM")
        if getattr(emb, "packed_fp4", False):
            reasons.append("packed_fp4")
        if getattr(emb, "dp_size", 1) != 1:
            reasons.append("dp_size != 1")
        if getattr(emb, "peer_rows", 0):
            reasons.append("peer_rows")
        if getattr(emb, "_shared_memory", None) is not None:
            reasons.append("dp shared memory")
        if not getattr(emb, "_shm_segments", None):
            reasons.append("no recorded shard files (_shm_segments)")
        if getattr(emb, "local_valid_heads", 0) <= 0:
            reasons.append("no local hash heads")
        if device.type != "cuda":
            reasons.append(f"staging device {device}")
        inst: HostFuncLookup | None = None
        err: BaseException | None = None
        if reasons:
            logger.info("engram hostfunc layer %s rank %d: not usable here (%s)", layer, _rank(), ", ".join(reasons))
        else:
            try:
                inst = cls(emb, max_tokens, device)
            except Exception as e:  # noqa: BLE001
                err = e
                logger.error("engram hostfunc layer %s rank %d: set-up failed: %s", layer, _rank(), e)
        all_ok, any_failed = _agree(inst is not None, err is not None)
        if all_ok:
            assert inst is not None
            inst._start_threads()
            return inst
        if inst is not None:
            inst.close()  # usable here but not on every rank: all ranks take the same path
        if any_failed and _env("FALLBACK", "0") != "1":
            if err is not None:
                raise err
            raise RuntimeError(f"engram hostfunc layer {layer}: set-up failed on another TP rank (see its log); "
                               f"{ENV}_FALLBACK=1 falls back to the old CPU worker path")
        if _full_decode_graphs():
            raise RuntimeError(
                f"engram hostfunc layer {layer}: not usable on every TP rank "
                f"({'set-up error' if any_failed else ', '.join(reasons) or 'not usable on another rank'}), and the "
                "old CPU worker path cannot run inside FULL CUDA graphs: use cudagraph_mode=PIECEWISE and "
                "adaptive verification off, or fix the cause")
        logger.warning("engram hostfunc layer %s rank %d: not usable on every TP rank; all ranks use the old CPU "
                       "worker path for this layer (PIECEWISE only, adaptive verification off)", layer, _rank())
        return None

    def __init__(self, emb, max_tokens: int, device: torch.device) -> None:
        self.emb = emb
        self.layer = getattr(emb, "layer_id", None)
        self.T_max = int(max_tokens)
        self.part = int(emb.part_n_hash_cols)
        self.vh = int(emb.local_valid_heads)
        self.hs = int(emb.head_start)
        self.rb = int(emb.row_bytes)
        self.dim = int(emb.dim)
        self.qb = int(emb.block_size)
        self.sb = self.dim // self.qb
        self.device = device
        self.store: RowStore | None = None
        self.host_ids = self.host_w = self.host_s = None
        self.dev_ids = self.dev_w = self.dev_s = None
        self._mask = self._honor = None
        self._honor_py = True
        self._works: dict[int, _Work] = {}  # never cleared while in use: graphs hold the raw addresses
        try:
            self._setup()
        except BaseException:
            self.close()  # review 2026-12-01: no leaked pool threads, fds, scale copies or pinned staging
            raise

    def _setup(self) -> None:
        emb, device = self.emb, self.device
        assert self.rb == self.dim, "engram hostfunc supports FP8 rows only"
        self.flags = flags_from_env()
        self.nthreads = _env_int("THREADS", 8)
        self.segments = [tuple(s) for s in emb._shm_segments]
        self.store = RowStore(self.rb, self.sb, self.vh, self.part, int(emb.vocab_start_idx),
                              int(emb.vocab_end_idx), self.segments, self.nthreads, self.flags)
        idx = device.index if device.index is not None else torch.cuda.current_device()
        n_max = self.T_max * self.part
        self.host_ids = _pinned((self.T_max, self.vh), torch.int32, idx)
        self.host_w = _pinned((n_max, self.rb), torch.uint8, idx)
        self.host_s = _pinned((n_max, self.sb), torch.uint8, idx)
        self.dev_ids = torch.empty((self.T_max, self.vh), dtype=torch.int32, device=device)
        self.dev_w = torch.zeros((n_max, self.rb), dtype=torch.uint8, device=device)
        self.dev_s = torch.zeros((n_max, self.sb), dtype=torch.uint8, device=device)
        self._mask = torch.zeros((self.T_max,), dtype=torch.bool, device=device)
        # Device flag read by every launch (and by captured graphs): False while adaptive verification
        # profiles, so the dummy steps read real rows (profile_real_reads).
        self._honor = torch.ones((1,), dtype=torch.bool, device=device)
        self._fn = ctypes.cast(_lib().ers_lookup_host, ctypes.c_void_p).value
        from vllm.models.deepseek_v41.common.engram import _engram_dequant_staged_kernel

        self._kernel = _engram_dequant_staged_kernel
        self._launch, self.launch_mode = _launcher()
        self._num_sms = torch.cuda.get_device_properties(idx).multi_processor_count
        try:
            pref = int(os.environ.get("VLLM_DSV41_ENGRAM_PREFETCH_SMS", "0"))
        except ValueError:
            pref = 0
        # Side-stream dequant budget = upstream background budget (engram.py:2539-2545).
        self._bg_budget = min(self._num_sms, pref) if pref > 0 else min(self._num_sms, _BG_DEFAULT_SMS)
        self._last_done: torch.cuda.Event | None = None
        # 2026-12-01 (G2/G2c: run-dependent NLL drift, gone with VERIFY=1): eager/PIECEWISE steps (all prefills) block
        # until this layer's rows are staged - the old CPU path's ordering. Never inside a FULL capture. EAGER_SYNC=0 = off.
        self._eager_sync = _env("EAGER_SYNC", "1") == "1"
        self._verify_every = _env_int("VERIFY", 0)
        self._calls = 0
        self._verify_checks = 0
        self._verify_bad = 0
        emb._hostfunc_lookup = self
        _INSTANCES.append(self)
        if _env("SELFTEST", "1") != "0":
            self._selftest()
        self._warm_kernels()
        st = self.store.stats()
        logger.info(
            "engram hostfunc layer %s rank %d: rows [%d,%d) files %s, T_max=%d part=%d valid=%d threads=%d "
            "scales=%s (locked %.2f GiB) nowait=%d launch=%s dequant_sms=%d/%d%s",
            self.layer, _rank(), emb.vocab_start_idx, emb.vocab_end_idx,
            ",".join(os.path.basename(s[0]) for s in self.segments), self.T_max, self.part, self.vh,
            self.nthreads, scales_name(self.flags), st["scale_locked_bytes"] / 2**30,
            int(bool(self.flags & FLAG_NOWAIT)), self.launch_mode, self._bg_budget, self._num_sms,
            " ZERO-DIAGNOSTIC" if self.flags & FLAG_ZERO else "")

    def _start_threads(self) -> None:
        _start_io_watchdog()
        stats_s = _env_int("STATS", 0)
        if stats_s > 0:
            threading.Thread(target=self._stats_loop, args=(stats_s,), daemon=True,
                             name=f"engram-hostfunc-stats-{self.layer}").start()

    def close(self) -> None:
        """Undo the set-up (before any graph capture only: graphs keep the raw staging addresses)."""
        if getattr(self.emb, "_hostfunc_lookup", None) is self:
            self.emb._hostfunc_lookup = None
        if self in _INSTANCES:
            _INSTANCES.remove(self)
        try:
            if self.device.type == "cuda" and torch.cuda.is_initialized():
                torch.cuda.synchronize(self.device)
        except Exception:  # noqa: BLE001
            pass
        for name in ("host_ids", "host_w", "host_s"):
            _release_pinned(getattr(self, name, None))
            setattr(self, name, None)
        self.dev_ids = self.dev_w = self.dev_s = self._mask = self._honor = None
        self._works.clear()
        if _LOOKAHEADS:  # its thread calls ers_la_prefetch_tokens on the stores
            _close_lookaheads()
        if self.store is not None:
            self.store.close()
            self.store = None

    # ---- graph-safe pieces

    def _work(self, T: int) -> int:
        w = self._works.get(T)
        if w is None:
            w = self._works[T] = _Work(self.store.handle, self.host_ids.data_ptr(), self.host_w.data_ptr(),
                                       self.host_s.data_ptr(), T)
        return ctypes.addressof(w)

    @staticmethod
    def _grid(n: int, budget: int) -> int:
        """Persistent dequant grid, bucketed (GRID is a tl.constexpr, engram.py:1306): a power of two below
        the budget, or the budget itself. Every bucket is compiled once in _warm_kernels()."""
        g = max(1, min((n + 15) // 16, budget))
        return g if g == budget else 1 << (g.bit_length() - 1)

    def _warm_kernels(self) -> None:
        """JIT-compile every dequant grid variant now, so no Triton compile happens while serving."""
        grids = sorted(set(_grid_buckets(self._bg_budget)) | set(_grid_buckets(self._num_sms)))
        n_max = self.dev_w.shape[0]
        scratch = torch.empty((min(n_max, grids[-1] * 16), self.dim), dtype=torch.bfloat16, device=self.device)
        for g in grids:
            n = min(n_max, g * 16)
            self._kernel[(g,)](
                self.dev_w, self.dev_s, scratch[:n], n,
                DIM=self.dim, QUANT_BLOCK=self.qb, BLOCK_R=16, GRID=g,
            )
        torch.cuda.synchronize(self.device)

    @staticmethod
    def padding_mask(T: int) -> torch.Tensor | None:
        """The forward context's padding mask, only when it is per token of these hash ids.

        is_padding has exactly T entries for the padded token count (model_runner.py:1530-1533,
        cudagraph_utils.py:917-918). With PCP it is the gathered [pcp_world * T_local] mask
        (pcp_manager.py:624-629) and with sequence parallelism it is re-sharded (model.py:2104-2109);
        a prefix of those would mark real tokens as padding. Masking only skips I/O, so None is always safe."""
        import vllm.envs as envs
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if not envs.VLLM_MOE_SKIP_PADDING or not is_forward_context_available():
            return None
        p = get_forward_context().is_padding
        if p is None or p.dim() != 1 or p.shape[0] != T:
            return None
        return p if p.dtype == torch.bool else p.bool()

    def _set_honor_padding(self, value: bool) -> None:
        self._honor.fill_(bool(value))
        self._honor_py = bool(value)

    def _prepare_ids(self, hash_ids: torch.Tensor, padding: torch.Tensor | None) -> int:
        """On the current stream: own head columns -> dev_ids, padding tokens -> -1 (unless profiling)."""
        T = hash_ids.shape[0]
        assert T <= self.T_max, f"engram hostfunc staging too small: {T} > {self.T_max}"
        if T:
            ids = self.dev_ids[:T]
            ids.copy_(hash_ids[:, self.hs:self.hs + self.vh])
            if padding is not None:
                mask = self._mask[:T]
                torch.logical_and(padding, self._honor, out=mask)
                ids.masked_fill_(mask[:, None], -1)
        return T

    def _enqueue_chain(self, T: int, rows: torch.Tensor, stream: torch.cuda.Stream, background: bool) -> None:
        """On ``stream`` (must be current): D2H ids -> host node -> H2D -> dequant into rows."""
        if not T:
            return
        n = T * self.part
        self.host_ids[:T].copy_(self.dev_ids[:T], non_blocking=True)
        rc = self._launch(stream.cuda_stream, self._fn, self._work(T))
        if rc:
            raise RuntimeError(f"engram hostfunc: {self.launch_mode} launch failed with error {rc}")
        self.dev_w[:n].copy_(self.host_w[:n], non_blocking=True)
        self.dev_s[:n].copy_(self.host_s[:n], non_blocking=True)
        grid = self._grid(n, self._bg_budget if background else self._num_sms)
        self._kernel[(grid,)](
            self.dev_w, self.dev_s, rows.view(n, self.dim), n,
            DIM=self.dim, QUANT_BLOCK=self.qb, BLOCK_R=16, GRID=grid,
        )

    def _check_io(self) -> None:
        """Raise (outside any capture) if the host node recorded a persistent read error."""
        n, msg = self.store.error() if self.store is not None else (0, "")
        if n:
            raise RuntimeError(
                f"engram hostfunc layer {self.layer} rank {_rank()}: {n} persistent I/O error(s) reading Engram "
                f"rows (served as zeros); stopping. First: {msg}")

    def launch(self, hash_ids: torch.Tensor, rows: torch.Tensor, current: torch.cuda.Stream,
               pstream: torch.cuda.Stream, start_ev: torch.cuda.Event, done_ev: torch.cuda.Event,
               padding: torch.Tensor | None) -> None:
        """Called from Engram._start_prefetch. Fixed shape per T (no data-dependent branches)."""
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            self._check_io()
        T = self._prepare_ids(hash_ids, padding)
        start_ev.record(current)
        with torch.cuda.stream(pstream):
            pstream.wait_event(start_ev)
            self._enqueue_chain(T, rows, pstream, background=True)
            done_ev.record(pstream)
        if not capturing:
            self._last_done = done_ev
        if T and self._eager_sync and not _capturing():
            done_ev.synchronize()
        if self._verify_every > 0 and T and not _capturing():
            self._calls += 1
            if self._calls % self._verify_every == 0:
                self._verify(hash_ids, rows, padding, pstream)

    def lookup_inline(self, indices: torch.Tensor, out: torch.Tensor) -> None:
        """Synchronous-order variant on the current stream (ParallelEngramEmbedding.lookup guard, self-test)."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("engram hostfunc: lookup() inside a CUDA graph capture is not supported; "
                               "the decode path goes through Engram.prepare_embeddings")
        self._check_io()
        cur = torch.cuda.current_stream()
        if self._last_done is not None:
            cur.wait_event(self._last_done)  # the prefetch chain may still use the staging buffers
        T = self._prepare_ids(indices, None)
        self._enqueue_chain(T, out, cur, background=False)

    # ---- checks

    def _reference_bytes(self, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Independent CPU reference: rows taken from vLLM's own CPU-only SHM mapping, NOT through the C
        reader or _shm_segments. Single shard: emb.weight / emb.weight_scale_inv rows [id - vocab_start]
        (engram.py:2204-2214); several shards: emb._shm_multi_shards split at _shm_row_ends
        (engram.py:2216-2241). Output layout as engram_cpu_gather.cpp: [T*part, rb] + [T*part, sb], zero rows
        for padding heads, -1 and out-of-range ids. own: int64 [T, valid_heads]."""
        emb = self.emb
        lo, hi = int(emb.vocab_start_idx), int(emb.vocab_end_idx)
        own = np.asarray(own, dtype=np.int64).reshape(-1, self.vh)
        T = own.shape[0]
        full = np.full((T, self.part), -1, dtype=np.int64)
        full[:, :self.vh] = own
        flat = full.reshape(-1)
        ok = np.tile(np.arange(self.part) < self.vh, T) & (flat >= lo) & (flat < hi)
        W = np.zeros((flat.size, self.rb), dtype=np.uint8)
        S = np.zeros((flat.size, self.sb), dtype=np.uint8)
        rows_ok = np.nonzero(ok)[0]
        local = flat[rows_ok] - lo
        multi = getattr(emb, "_shm_multi_shards", None)
        if multi is None:
            w_all = emb.weight.data.view(torch.uint8).numpy().reshape(-1, self.rb)
            s_all = emb.weight_scale_inv.data.view(torch.uint8).numpy().reshape(-1, self.sb)
            W[rows_ok] = w_all[local]
            S[rows_ok] = s_all[local]
        else:
            ends = np.array([int(emb._shm_row_ends[i]) for i in range(len(multi))], dtype=np.int64)
            starts = np.concatenate([[0], ends[:-1]])
            which = np.searchsorted(ends, local, side="right")
            for j, (w_arr, s_arr, nrows) in enumerate(multi):
                m = which == j
                if m.any():
                    r = local[m] - starts[j]
                    W[rows_ok[m]] = np.asarray(w_arr).reshape(int(nrows), self.rb)[r]
                    S[rows_ok[m]] = np.asarray(s_arr).reshape(int(nrows), self.sb)[r]
        return W, S

    def _selftest(self) -> None:
        emb = self.emb
        lo, hi = int(emb.vocab_start_idx), int(emb.vocab_end_idx)
        g = torch.Generator(device="cpu").manual_seed(1234 + (self.layer or 0))
        rand = torch.randint(lo, hi, (48,), generator=g, dtype=torch.int64, device="cpu")
        special = [lo, hi - 1, -1, hi, lo - 1]
        if getattr(emb, "_shm_multi_shards", None) is not None:  # both sides of every shard boundary
            for i in range(len(emb._shm_multi_shards) - 1):
                e = lo + int(emb._shm_row_ends[i])
                special += [e - 1, e]
        flat = torch.cat([rand, torch.tensor(special, dtype=torch.int64, device="cpu")])
        T = (flat.numel() + self.vh - 1) // self.vh
        flat = torch.cat([flat, torch.full((T * self.vh - flat.numel(),), -1, dtype=torch.int64, device="cpu")])
        own = flat.view(T, self.vh)
        n_cols = max(int(getattr(emb, "n_hash_cols", 0)), self.hs + self.vh)
        full = torch.full((T, n_cols), -1, dtype=torch.int32, device="cpu")
        full[:, self.hs:self.hs + self.vh] = own.to(torch.int32)
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            idx_dev = full.to(self.device)
            out = torch.empty((T, self.part, self.dim), dtype=torch.bfloat16, device=self.device)
            self.lookup_inline(idx_dev, out)
        stream.synchronize()
        got = out.cpu().view(T * self.part, self.dim)

        # (1) bytes from the C reader (segments, offsets) == vLLM's own mapping of the same rows
        ids_np = np.ascontiguousarray(own.to(torch.int32).numpy())
        w = np.empty((T * self.part, self.rb), dtype=np.uint8)
        s = np.empty((T * self.part, self.sb), dtype=np.uint8)
        self.store.lookup_sync(ids_np, w, s)
        self._check_io()
        w_ref, s_ref = self._reference_bytes(own.numpy())
        bad_rows = np.nonzero((w != w_ref).any(1) | (s != s_ref).any(1))[0]
        if bad_rows.size:
            raise RuntimeError(
                f"engram hostfunc selftest failed for layer {self.layer}: the C reader's bytes differ from vLLM's "
                f"SHM mapping in {bad_rows.size} rows (first {bad_rows[:8].tolist()}): wrong segment/offset "
                f"(segments={[(os.path.basename(x[0]), x[2], x[3], x[4]) for x in self.segments]})")
        # (2) GPU chain (D2H ids, host node, H2D, dequant) == CPU dequant of the reference bytes
        ref = dequant_reference(torch.from_numpy(w_ref), torch.from_numpy(s_ref), self.qb)
        bad = _bf16_mismatches(got, ref)
        lanes = np.full((T, self.part), -1, dtype=np.int64)
        lanes[:, :self.vh] = own.numpy()  # lanes >= valid_heads stay -1 (zero rows)
        valid = (lanes.reshape(-1) >= lo) & (lanes.reshape(-1) < hi)
        zeros_ok = bool((got[torch.from_numpy(~valid)].view(torch.int16) == 0).all())
        if bad or not zeros_ok:
            raise RuntimeError(
                f"engram hostfunc selftest failed for layer {self.layer}: {bad} mismatching values, "
                f"zero rows ok={zeros_ok} (launch={self.launch_mode}, scales={scales_name(self.flags)})")
        logger.info("engram hostfunc layer %s rank %d: selftest ok (%d rows vs vLLM SHM mapping, launch=%s, "
                    "scales=%s)", self.layer, _rank(), int(valid.sum()), self.launch_mode, scales_name(self.flags))

    def _verify(self, hash_ids: torch.Tensor, rows: torch.Tensor, padding: torch.Tensor | None,
                pstream: torch.cuda.Stream) -> None:
        """Debug (VERIFY=N), eager only: compare against _reference_bytes + dequant_reference, i.e. the
        kernel's semantics (+-480*scale for E4M3 0x7F/0xFF). The upstream bf16 CPU gather turns those
        codes into NaN instead; their number is logged as nan_codes (expected 0 for real tables)."""
        try:
            pstream.synchronize()
            T = rows.shape[0]
            own = hash_ids[:, self.hs:self.hs + self.vh].to(torch.int64).cpu()
            if padding is not None and self._honor_py:
                own[padding.cpu()] = -1
            w_ref, s_ref = self._reference_bytes(own.numpy())
            ref = dequant_reference(torch.from_numpy(w_ref), torch.from_numpy(s_ref), self.qb)
            got = rows.reshape(T * self.part, self.dim).cpu()
            bad = _bf16_mismatches(got, ref)
            nan_codes = int(((w_ref & 0x7F) == 0x7F).sum())
            self._verify_checks += 1
            self._verify_bad += int(bad > 0)
            log = logger.warning if bad or nan_codes else logger.info
            log("engram hostfunc verify layer %s rank %d T=%d: mismatches=%d nan_codes=%d (checks=%d, bad checks=%d)",
                self.layer, _rank(), T, bad, nan_codes, self._verify_checks, self._verify_bad)
        except Exception as e:  # noqa: BLE001
            logger.warning("engram hostfunc verify layer %s failed: %s", self.layer, e)

    def stats(self) -> dict[str, int]:
        return self.store.stats()

    def _stats_loop(self, period: int) -> None:
        store = self.store
        if store is None:
            return
        prev = store.stats()
        la_prev = {"req": 0, "pages": 0, "dropped": 0, "err": 0}
        while self.store is not None:
            time.sleep(period)
            overlap = ""
            if len(_INSTANCES) >= 2 and _INSTANCES[-1] is self:
                # host callbacks of the other Engram layer(s) running concurrently with this one (G6)
                since = time.monotonic_ns() - period * 1_000_000_000
                mine = store.trace()
                mine = mine[mine[:, 0] >= since]
                for other in _INSTANCES[:-1]:
                    if other.store is None:
                        continue
                    t = other.store.trace()
                    overlap += f" overlap_with_layer_{other.layer}={100.0 * trace_overlap(t[t[:, 0] >= since], mine):.1f}%"
            try:
                la_cur = _la_counters(store)
                if la_cur is not None:
                    overlap += (f" la_req={la_cur['req'] - la_prev['req']} la_pages={la_cur['pages'] - la_prev['pages']}"
                                f" la_dropped={la_cur['dropped'] - la_prev['dropped']} la_err={la_cur['err'] - la_prev['err']}"
                                + (" la_off=1" if la_cur["off"] else ""))
                    la_prev = la_cur
            except Exception as e:  # noqa: BLE001 - the stats line must not die over the lookahead suffix
                overlap += f" la_stats_error={type(e).__name__}"
            cur = store.stats()
            d = {k: cur[k] - prev[k] for k in cur}
            prev = cur
            lk = max(1, d["lookups"])
            reads = d["w_hits"] + d["w_misses"]
            logger.info(
                "engram hostfunc stats layer %s rank %d (%ds): lookups=%d rows=%d zero=%d w_hit=%.1f%% "
                "w_miss=%d s_miss=%d avg=%.1fus max=%.1fus pool=%d inline=%d max_rows=%d nowait_off=%d "
                "io_err=%d io_retry=%d%s",
                self.layer, _rank(), period, d["lookups"], d["rows_total"], d["rows_zero"],
                100.0 * d["w_hits"] / max(1, reads), d["w_misses"], d["s_misses"],
                d["ns_total"] / lk / 1e3, cur["ns_max"] / 1e3, d["pool_calls"], d["inline_calls"],
                cur["max_rows"], cur["nowait_disabled"], cur["io_errors"], d["io_retries"], overlap)
