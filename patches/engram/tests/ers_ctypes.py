"""Standalone ctypes binding of _dsv41_engram_rowstore.so for the offline tests (no torch / vllm import).
Library: $ERS_LIB, else ../_dsv41_engram_rowstore.so (build dir), else the installed copy next to engram.py."""
import ctypes
import glob
import os
from pathlib import Path

import numpy as np

FLAG_NOWAIT, FLAG_FADV_RANDOM, FLAG_SCALES_MMAP, FLAG_SCALES_RAM, FLAG_ZERO, FLAG_SCALES_PREFETCH = 1, 2, 4, 8, 16, 32
FLAG_ABORT_ON_IO_ERROR, FLAG_LOCK_SCALES = 64, 128
ABI = 2
SCALE_FLAGS = {"mmap": FLAG_SCALES_MMAP, "ram": FLAG_SCALES_RAM, "pread": FLAG_SCALES_PREFETCH}
STAT_NAMES = ("lookups", "rows_total", "rows_zero", "w_hits", "w_misses", "s_misses", "ns_total", "ns_max",
              "pool_calls", "inline_calls", "nowait_disabled", "max_rows", "io_errors", "io_retries",
              "scale_locked_bytes")


def lib_path() -> str:
    if os.environ.get("ERS_LIB"):
        return os.environ["ERS_LIB"]
    here = Path(__file__).resolve().parent
    cands = [here.parent / "_dsv41_engram_rowstore.so"]
    cands += [Path(p) for p in glob.glob(
        "/usr/local/lib/python3*/dist-packages/vllm/models/deepseek_v41/common/_dsv41_engram_rowstore.so")]
    for c in cands:
        if c.is_file():
            return str(c)
    raise FileNotFoundError("no _dsv41_engram_rowstore.so (set ERS_LIB)")


_LIB = None


def lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(lib_path())
        P, I32, I64, U32, S = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32, ctypes.c_char_p
        L.ers_abi_version.restype = I32
        L.ers_work_size.restype = I32
        L.ers_open.argtypes, L.ers_open.restype = [I32, I32, I32, I32, I64, I64, I32, U32, S, I32], P
        L.ers_add_segment.argtypes, L.ers_add_segment.restype = [P, S, S, I64, I64, I64, S, I32], I32
        L.ers_finalize.argtypes, L.ers_finalize.restype = [P, S, I32], I32
        L.ers_lookup_host.argtypes, L.ers_lookup_host.restype = [P], None
        L.ers_lookup_sync.argtypes, L.ers_lookup_sync.restype = [P, P, I64, P, P], I32
        L.ers_stats.argtypes, L.ers_stats.restype = [P, P, I32], None
        L.ers_trace.argtypes, L.ers_trace.restype = [P, P, I32], I32
        L.ers_close.argtypes, L.ers_close.restype = [P], None
        assert L.ers_abi_version() == ABI, L.ers_abi_version()
        L.ers_error.argtypes, L.ers_error.restype = [P, S, I32], I32
        L.ers_num_stats.restype = I32
        assert L.ers_num_stats() == len(STAT_NAMES), L.ers_num_stats()
        assert L.ers_work_size() == 40, L.ers_work_size()
        _LIB = L
    return _LIB


class Work(ctypes.Structure):
    _fields_ = [("store", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("w_out", ctypes.c_void_p),
                ("s_out", ctypes.c_void_p), ("num_tokens", ctypes.c_int64)]


class OpenError(RuntimeError):
    pass


class Store:
    def __init__(self, row_bytes, scale_bytes, valid, part, vocab_start, vocab_end, segments, nthreads=8,
                 flags=FLAG_NOWAIT | FLAG_FADV_RANDOM | FLAG_SCALES_RAM | FLAG_LOCK_SCALES):
        L = lib()
        err = ctypes.create_string_buffer(512)
        self.rb, self.sb, self.valid, self.part = row_bytes, scale_bytes, valid, part
        self.h = L.ers_open(row_bytes, scale_bytes, valid, part, vocab_start, vocab_end, nthreads, flags, err, 512)
        if not self.h:
            raise OpenError(err.value.decode())
        for w, s, g0, g1, off in segments:
            if L.ers_add_segment(self.h, str(w).encode(), str(s).encode(), g0, g1, off, err, 512):
                L.ers_close(self.h)
                self.h = None
                raise OpenError(err.value.decode())
        if L.ers_finalize(self.h, err, 512):
            L.ers_close(self.h)
            self.h = None
            raise OpenError(err.value.decode())

    def lookup(self, ids: np.ndarray):
        ids = np.ascontiguousarray(ids, dtype=np.int32).reshape(-1, self.valid)
        n = ids.shape[0] * self.part
        w = np.full((n, self.rb), 0xAB, dtype=np.uint8)  # poison: every byte must be written
        s = np.full((n, self.sb), 0xAB, dtype=np.uint8)
        rc = lib().ers_lookup_sync(self.h, ids.ctypes.data, ids.shape[0], w.ctypes.data, s.ctypes.data)
        assert rc == 0
        return w, s

    def lookup_host(self, ids: np.ndarray):
        """Through the cudaHostFn_t entry point with an ers_work struct (what the graph node calls)."""
        ids = np.ascontiguousarray(ids, dtype=np.int32).reshape(-1, self.valid)
        n = ids.shape[0] * self.part
        w = np.full((n, self.rb), 0xAB, dtype=np.uint8)
        s = np.full((n, self.sb), 0xAB, dtype=np.uint8)
        wk = Work(self.h, ids.ctypes.data, w.ctypes.data, s.ctypes.data, ids.shape[0])
        lib().ers_lookup_host(ctypes.addressof(wk))
        return w, s

    def stats(self) -> dict:
        n = len(STAT_NAMES)
        out = (ctypes.c_uint64 * n)()
        lib().ers_stats(self.h, out, n)
        return dict(zip(STAT_NAMES, list(out)))

    def error(self):
        msg = ctypes.create_string_buffer(512)
        n = lib().ers_error(self.h, msg, 512)
        return n, msg.value.decode(errors="replace")

    def trace(self, k=4096) -> np.ndarray:
        out = np.zeros((k, 4), dtype=np.uint64)
        n = lib().ers_trace(self.h, out.ctypes.data, k)
        return out[:n]

    def close(self):
        if self.h:
            lib().ers_close(self.h)
            self.h = None


def file_rows(path, row_bytes) -> np.ndarray:
    size = os.path.getsize(path)
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(size // row_bytes, row_bytes))


def expected(ids: np.ndarray, part: int, valid: int, vocab_start: int, vocab_end: int, segments, rb: int, sb: int):
    """numpy reference of the output layout (engram_cpu_gather.cpp:315-333 semantics)."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1, valid)
    T = ids.shape[0]
    full = np.full((T, part), -1, dtype=np.int64)
    full[:, :valid] = ids
    flat = full.reshape(-1)
    lane_ok = np.tile(np.arange(part) < valid, T)
    ok = lane_ok & (flat >= vocab_start) & (flat < vocab_end)
    W = np.zeros((flat.size, rb), dtype=np.uint8)
    S = np.zeros((flat.size, sb), dtype=np.uint8)
    for w_path, s_path, g0, g1, off in segments:
        m = ok & (flat >= g0) & (flat < g1)
        if m.any():
            local = flat[m] - g0 + off
            W[m] = file_rows(w_path, rb)[local]
            S[m] = file_rows(s_path, sb)[local]
    return W, S
