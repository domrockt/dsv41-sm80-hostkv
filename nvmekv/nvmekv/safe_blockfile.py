# SPDX-License-Identifier: Apache-2.0
"""nvmekv: integrity layer for KV block files (pure Python, no torch/CUDA).

Everything that decides "is this file trustworthy" lives here, so that it can
be tested on a CPU-only host with plain host buffers.  The vLLM adapter
(nvmekv/safe_fs_backend.py) only adds GPU<->pinned-host copies.

File format (all little endian), HDR_SIZE = 128 bytes, then the payload:
    0   8s  magic  b"NVKVBLK1"
    8   H   format version
    10  H   checksum algo (1 = blake2b-64, 2 = xxh3-64)
    12  Q   namespace fingerprint (64 bit)
    20  32s block hash (hex bytes of the file name, or blake2b-32 of the name)
    52  I   group id
    56  I   reserved (0)
    60  Q   payload length
    68  Q   epoch id
    76  Q   payload checksum
    84  ..  zero padding up to 120
    120 Q   header checksum over bytes 0..120
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import logging
import os
import re
import secrets
import socket
import stat as _stat
import struct
import queue
import threading
import time
import uuid
import contextlib
from collections import deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as _FutTimeout
from concurrent.futures import wait as _fut_wait
from typing import Callable, Mapping, NamedTuple, Sequence

MAGIC = b"NVKVBLK1"
VERSION = 1
HDR_SIZE = 128
ALGO_BLAKE2B64 = 1
ALGO_XXH3 = 2
MAX_PAYLOAD = 1 << 34  # 16 GiB sanity limit
_HDR_FMT = "<8sHHQ32sIIQQQ"
_HDR_BODY = struct.calcsize(_HDR_FMT)  # 84
SENTINEL_NAME = ".nvmekv-sentinel.json"
STATE_DIR = ".nvmekv"
EPOCH_SUBDIR = "epochs"
BAD_SUBDIR = "bad"  # tombstones of payload-bad files that could not be unlinked
LAYOUT_SUBDIR = "layout"  # worker-published path prefixes (one JSON file per epoch)
LAYOUT_MAX_BYTES = 4096
LAYOUT_RE = re.compile(r"^([0-9a-f]{16})\.json$")

try:  # optional
    import xxhash as _xxhash  # type: ignore
except Exception:  # pragma: no cover
    _xxhash = None
try:  # optional (present in the vllm-sm80-shm images): 5x faster than blake2b
    import blake3 as _blake3  # type: ignore
except Exception:  # pragma: no cover
    _blake3 = None
ALGO_BLAKE3 = 3


# ----------------------------------------------------------------- errors
class KVFileError(Exception):
    """Any failure of a block file operation (treated as miss/failed load)."""


class CorruptFileError(KVFileError):
    """File is present but not trustworthy (already unlinked)."""


class MissingFileError(KVFileError):
    pass


class DisabledError(KVFileError):
    """Backend disabled (init problem or circuit breaker open)."""


class KVTimeoutError(KVFileError):
    pass


class UnsupportedAlgoError(KVFileError):
    """The file uses a checksum algorithm this process cannot compute (written
    by a newer/other image).  A miss, but the file is NOT deleted: it is not
    known to be bad."""


# --------------------------------------------------------------- checksum
def checksum64(buf, algo: int = ALGO_BLAKE2B64) -> int:
    if algo == ALGO_BLAKE2B64:
        return int.from_bytes(hashlib.blake2b(buf, digest_size=8).digest(), "little")
    if algo == ALGO_BLAKE3 and _blake3 is not None:
        return int.from_bytes(_blake3.blake3(buf).digest(8), "little")
    if algo == ALGO_XXH3 and _xxhash is not None:
        return _xxhash.xxh3_64_intdigest(buf)
    raise UnsupportedAlgoError(f"unsupported checksum algo {algo}")


def algo_supported(algo: int) -> bool:
    return (algo == ALGO_BLAKE2B64 or (algo == ALGO_BLAKE3 and _blake3 is not None)
            or (algo == ALGO_XXH3 and _xxhash is not None))


def default_algo() -> int:
    return ALGO_XXH3 if _xxhash is not None else ALGO_BLAKE2B64


_ALGO_NAMES = {"blake2b": ALGO_BLAKE2B64, "blake2b64": ALGO_BLAKE2B64,
               "xxh3": ALGO_XXH3, "blake3": ALGO_BLAKE3}


def resolve_algo(name, log=None) -> int:
    """Payload checksum algorithm from `nvmekv_checksum`: "default" (historic
    behaviour: xxh3 if installed, else blake2b), "blake2b", "blake3", "xxh3"
    or "fast" (xxh3 > blake3 > blake2b).  An unavailable choice falls back to
    the default (logged).  Readers verify with the algorithm recorded in
    each file header, so files of every algorithm stay readable as long as
    the reading image has the library (an older image without it reports a
    miss for such files; nvmekv <= 0.1.6 deletes them on load)."""
    n = str(name or "default").strip().lower()
    if n in ("", "default", "none"):
        return default_algo()
    if n == "fast":
        if _xxhash is not None:
            return ALGO_XXH3
        if _blake3 is not None:
            return ALGO_BLAKE3
        return ALGO_BLAKE2B64
    a = _ALGO_NAMES.get(n)
    if a is not None and algo_supported(a):
        return a
    (log or logging.getLogger("nvmekv")).warning(
        "nvmekv: checksum %r unavailable here; using the default", name)
    return default_algo()


def block_hash_field(name: str) -> bytes:
    if 0 < len(name) <= 64 and len(name) % 2 == 0:
        try:
            return bytes.fromhex(name).ljust(32, b"\0")
        except ValueError:
            pass
    return hashlib.blake2b(name.encode(), digest_size=32).digest()


_G_RE = re.compile(r"_g(\d+)$")


def parse_path(file_path: str) -> tuple[bytes, int]:
    """Recover (block hash field, group id) from a FileMapper file name."""
    base = os.path.basename(file_path)
    if not base.endswith(".bin"):
        raise KVFileError(f"unexpected file name {file_path!r}")
    m = _G_RE.search(os.path.basename(os.path.dirname(file_path)))
    if m is None:
        raise KVFileError(f"cannot parse group id from {file_path!r}")
    return block_hash_field(base[:-4]), int(m.group(1))


def pack_header(ns_fp, bhash, group, plen, epoch, pck, algo) -> bytes:
    body = struct.pack(_HDR_FMT, MAGIC, VERSION, algo, ns_fp, bhash, group, 0,
                       plen, epoch, pck)
    body = body.ljust(HDR_SIZE - 8, b"\0")
    return body + checksum64(body, ALGO_BLAKE2B64).to_bytes(8, "little")


def parse_header(raw: bytes) -> dict:
    if len(raw) < HDR_SIZE:
        raise CorruptFileError("short header")
    raw = bytes(raw[:HDR_SIZE])
    body = raw[:HDR_SIZE - 8]
    if checksum64(body, ALGO_BLAKE2B64) != int.from_bytes(raw[-8:], "little"):
        raise CorruptFileError("header checksum")
    magic, ver, algo, ns, bh, grp, rsv, plen, epoch, pck = struct.unpack(
        _HDR_FMT, raw[:_HDR_BODY])
    if magic != MAGIC:
        raise CorruptFileError("magic")
    if ver != VERSION:
        raise CorruptFileError(f"version {ver}")
    if rsv != 0 or any(raw[_HDR_BODY:HDR_SIZE - 8]):
        raise CorruptFileError("reserved bytes")
    if plen == 0 or plen > MAX_PAYLOAD:
        raise CorruptFileError("payload length")
    return dict(algo=algo, ns=ns, bhash=bh, group=grp, plen=plen, epoch=epoch,
                pck=pck)


def namespace_fingerprint(volume_id: str, weights_fp: str, image_id: str,
                          extra: str = "") -> int:
    s = "\x00".join(["nvmekv-ns-1", volume_id, weights_fp, image_id, extra])
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(),
                          "little")


# ---------------------------------------------------------------- sentinel
def get_fs_uuid(path: str) -> str | None:
    """Filesystem UUID of the fs holding `path` via /dev/disk/by-uuid, or None."""
    try:
        dev = os.stat(path).st_dev
        for ent in os.scandir("/dev/disk/by-uuid"):
            try:
                if os.stat(ent.path).st_rdev == dev:
                    return ent.name
            except OSError:
                continue
    except OSError:
        pass
    return None


def read_sentinel(root: str) -> dict:
    p = os.path.join(root, SENTINEL_NAME)
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        data = os.read(fd, 1 << 16)
    finally:
        os.close(fd)
    d = json.loads(data)
    if d.get("magic") != "nvmekv-sentinel" or d.get("version") != 1:
        raise ValueError("bad sentinel")
    return d


def write_sentinel(root: str, d: dict) -> None:
    """Atomic sentinel write.  `root` must exist already."""
    d = dict(d, magic="nvmekv-sentinel", version=1)
    p = os.path.join(root, SENTINEL_NAME)
    tmp = f"{p}.{uuid.uuid4().hex}.new"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o644)
    try:
        os.write(fd, json.dumps(d, indent=1, sort_keys=True).encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, p)
    fsync_dir(root)


def fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _cfg_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


_libc = None


def syncfs(path: str) -> None:
    """syncfs(2) of the file system holding `path` (raises OSError).  Since
    Linux 5.8 it reports writeback errors of that file system."""
    global _libc
    import ctypes
    import ctypes.util
    if _libc is None:
        _libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        if _libc.syncfs(fd) != 0:
            e = ctypes.get_errno()
            raise OSError(e, os.strerror(e))
    finally:
        os.close(fd)


def write_layout(root: str, epoch: int, pid: int, prefix: str,
                 fields_sha: str) -> str:
    """Publish a worker's path prefix atomically (tmp + fsync + rename + dir
    fsync).  The scheduler's LayoutResolver only accepts this record while the
    epoch is alive, so a stale file can never extend the lookup paths.

    Raises OSError/ValueError; the caller keeps the backend usable and logs
    ERROR (the scheduler then uses NO prefix at all, because it requires a
    valid record from every live epoch, and only misses)."""
    if not os.path.isabs(root) or not os.path.isabs(prefix):
        raise ValueError("layout root_dir and worker prefix must be absolute paths")
    d = os.path.join(root, STATE_DIR, LAYOUT_SUBDIR)
    os.makedirs(d, exist_ok=True)
    name = f"{int(epoch):016x}.json"
    rec = {"v": 1, "epoch": name[:-5], "pid": int(pid),
           "prefix": str(prefix), "fields_sha": str(fields_sha)}
    data = json.dumps(rec, sort_keys=True).encode()
    if len(data) > LAYOUT_MAX_BYTES:
        raise ValueError(f"layout record too large ({len(data)} B)")
    p = os.path.join(d, name)
    tmp = f"{p}.{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o644)
    try:
        pos = 0
        while pos < len(data):
            n = os.write(fd, data[pos:])
            if n <= 0:
                raise OSError(errno.EIO, "zero write")
            pos += n
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        os.replace(tmp, p)
        fsync_dir(d)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p


# ------------------------------------------------- safe open / tombstones
_OPEN_RD = (os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOCTTY
            | getattr(os, "O_NOFOLLOW", 0))


def open_block_ro(path: str):
    """Open a block file for reading.  Never blocks on a FIFO / device node
    (O_NONBLOCK), never follows a symlink, and only returns regular files:
    anything else is a CorruptFileError.  Returns (fd, fstat result)."""
    try:
        fd = os.open(path, _OPEN_RD)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise CorruptFileError("symlink instead of a block file") from None
        raise
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise CorruptFileError("not a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd, st


def _tomb_file(root: str, path: str, st) -> str:
    key = f"{path}\0{st.st_dev}\0{st.st_ino}\0{st.st_size}\0{st.st_mtime_ns}".encode()
    return os.path.join(root, STATE_DIR, BAD_SUBDIR,
                        hashlib.blake2b(key, digest_size=16).hexdigest())


def tomb_state(root: str, path: str, st) -> int:
    """1 = this exact file instance is known to be payload-bad (tombstone),
    0 = no tombstone, -1 = cannot tell (treated as untrusted by callers)."""
    try:
        os.stat(_tomb_file(root, path, st))
        return 1
    except FileNotFoundError:
        return 0
    except OSError:
        return -1


def write_tomb(root: str, path: str, st) -> bool:
    """Publish 'this file instance is bad' for every process (workers and the
    scheduler) when the file itself cannot be removed."""
    try:
        d = os.path.join(root, STATE_DIR, BAD_SUBDIR)
        os.makedirs(d, exist_ok=True)
        fd = os.open(_tomb_file(root, path, st),
                     os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC, 0o644)
        try:
            os.write(fd, json.dumps({"path": path, "dev": st.st_dev, "ino": st.st_ino,
                                     "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                     "t": time.time()}).encode())
            os.fsync(fd)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def probe_block(file_path: str, ns_fp: int, epoch_state, root: str,
                local_bad: set | None = None) -> bool:
    """Header-level trust decision, shared by SafeBlockStore.check_header and
    LookupVerifier: namespace, block hash, group, size, no tombstone, trusted
    epoch.  Never raises."""
    try:
        bh, grp = parse_path(file_path)
        fd, st = open_block_ro(file_path)
        try:
            raw = os.pread(fd, HDR_SIZE, 0)
        finally:
            os.close(fd)
        h = parse_header(raw)
        if not (h["ns"] == ns_fp and h["bhash"] == bh and h["group"] == grp
                and st.st_size == HDR_SIZE + h["plen"]):
            return False
        if not algo_supported(h["algo"]):  # a load could not verify it: miss
            return False
        if tomb_state(root, file_path, st) != 0:
            return False
        if local_bad and (file_path, st.st_dev, st.st_ino, st.st_size,
                          st.st_mtime_ns) in local_bad:
            return False
        return epoch_state(h["epoch"]) == 1
    except Exception:
        return False


class _DaemonPool:
    """Tiny thread pool with DAEMON threads (a wedged I/O call must neither
    block interpreter exit nor be waited for)."""

    def __init__(self, n: int, name: str = "nvmekv-lookup"):
        self._n, self._name = n, name
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._started = False
        self._lock = threading.Lock()

    def _loop(self):
        while True:
            fut, fn, args = self._q.get()
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)

    def submit(self, fn, *args) -> Future:
        with self._lock:
            if not self._started:
                self._started = True
                for i in range(self._n):
                    threading.Thread(target=self._loop, daemon=True,
                                     name=f"{self._name}-{i}").start()
        fut: Future = Future()
        self._q.put((fut, fn, args))
        return fut


# ------------------------------------------- negative lookups (presence filter)
class PresenceFilter:
    """Bloom filter of the (block hash, group) pairs that MAY have a file.

    Used only to answer "certainly absent" without touching the file system:
    a negative answer turns a lookup into an immediate MISS instead of an
    async probe (one scheduler step of delay for every miss).  A positive
    answer means nothing; the normal verifying probe still decides.  Errors
    can only cost hits, never deliver KV: a key wrongly reported absent is
    recomputed.  The filter is only consulted once a complete scan of every
    prefix finished (`ready`); entries are never removed (a deleted file stays
    "maybe" and the probe misses).  Files written by OTHER engines into the
    same root after the scan are invisible until the next rescan.

    Memory is fixed: `bits` bits (default 2^27 = 16 MiB), k = 4.  With 2.6 M
    files (a full 300 GB tier of 117 KB blocks) the false-positive rate is
    ~3e-5; above `max_entries` the filter declares itself not ready."""

    K = 4

    def __init__(self, bits: int = 1 << 27, max_entries: int | None = None):
        bits = max(1 << 16, int(bits))
        self.bits = 1 << (bits.bit_length() - 1)  # power of two
        self._mask = self.bits - 1
        self._arr = bytearray(self.bits >> 3)
        self._lock = threading.Lock()
        self.count = 0
        # FP rate reaches ~1% at n = 0.38 * bits / K
        self.max_entries = int(max_entries or 0.38 * self.bits / self.K)
        self.ready = False
        self.scans = 0
        self.last_scan_s: float | None = None
        self.last_scan_files = 0

    def _pos(self, bhash: bytes, group: int):
        d = hashlib.blake2b(bytes(bhash), digest_size=16,
                            person=b"nvkvpf" + int(group).to_bytes(4, "little")).digest()
        m = self._mask
        return [int.from_bytes(d[4 * i:4 * i + 4], "little") & m for i in range(self.K)]

    def add(self, bhash: bytes, group: int) -> None:
        a = self._arr
        with self._lock:
            for p in self._pos(bhash, group):
                a[p >> 3] |= 1 << (p & 7)
            self.count += 1

    def maybe(self, bhash: bytes, group: int) -> bool:
        a = self._arr
        for p in self._pos(bhash, group):
            if not a[p >> 3] & (1 << (p & 7)):
                return False
        return True

    def usable(self) -> bool:
        return self.ready and self.count <= self.max_entries

    def scan_prefix(self, prefix: str, stop: "threading.Event | None" = None) -> int:
        """Add every `<prefix>/<hhh>/<hh>_g<N>/<hex>.bin` (no file is opened).
        Raises OSError if the prefix itself cannot be listed (except ENOENT)."""
        n = 0
        try:
            top = os.scandir(prefix)
        except FileNotFoundError:
            return 0
        with top:
            for d1 in top:
                if stop is not None and stop.is_set():
                    raise InterruptedError("scan stopped")
                if not d1.is_dir(follow_symlinks=False):
                    continue
                try:
                    it1 = os.scandir(d1.path)
                except OSError:
                    continue
                with it1:
                    for d2 in it1:
                        m = _G_RE.search(d2.name)
                        if m is None or not d2.is_dir(follow_symlinks=False):
                            continue
                        g = int(m.group(1))
                        try:
                            it2 = os.scandir(d2.path)
                        except OSError:
                            continue
                        with it2:
                            for f in it2:
                                nm = f.name
                                if not nm.endswith(".bin"):
                                    continue
                                try:
                                    bh = bytes.fromhex(nm[:-4])
                                except ValueError:
                                    continue
                                self.add(bh, g)
                                n += 1
        return n


# ----------------------------------------------- load-failure policy check
def current_load_failure_policy() -> str | None:
    """kv_load_failure_policy of the current vLLM config, None if unknown."""
    try:
        from vllm.config import get_current_vllm_config_or_none  # type: ignore
        cfg = get_current_vllm_config_or_none()
        if cfg is None:
            return None
        return getattr(cfg.kv_transfer_config, "kv_load_failure_policy", None)
    except Exception:
        return None


def load_policy_problem(policy: str | None, extra_cfg: Mapping) -> str | None:
    """Why this configuration would turn a failed load into a user-visible
    request error or an engine crash (None = fine or unknown).  vLLM's default
    kv_load_failure_policy is 'fail'; only 'recompute' turns a failed load into
    a recompute.  sync_load_budget_bytes > 0 makes a failed load raise inside
    the engine step."""
    try:
        sync = int(extra_cfg.get("sync_load_budget_bytes") or 0)
    except (TypeError, ValueError):
        sync = 1
    if sync > 0:
        return ("sync_load_budget_bytes > 0: a failed (corrupt / timed-out) load "
                "would raise inside the engine step; set it to 0")
    if policy is not None and policy != "recompute":
        return (f"kv_load_failure_policy={policy!r}: every failed load would fail the "
                f"request instead of recomputing it; set kv_load_failure_policy to "
                f"'recompute'")
    return None


# ---------------------------------------------------------------- breaker
class CircuitBreaker:
    """Opens after `max_events` errors/timeouts within `window` seconds.

    Once open it stays open until process restart (reopen_after=None)."""

    def __init__(self, max_events=5, window=60.0, reopen_after=None,
                 clock=time.monotonic, logger=None, on_open=None):
        self.on_open = on_open
        self.max_events, self.window = max_events, window
        self.reopen_after, self.clock = reopen_after, clock
        self.log = logger or logging.getLogger("nvmekv")
        self._ev: deque[float] = deque()
        self._lock = threading.Lock()
        self._opened_at: float | None = None
        self.reason = ""
        self._logged = False
        self.timeouts = 0

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return False
            if (self.reopen_after is not None
                    and self.clock() - self._opened_at > self.reopen_after):
                self._opened_at, self._logged = None, False
                self._ev.clear()
                return False
            return True

    def trip(self, kind: str, detail: str = "") -> None:
        """Open the breaker at once (an event that must not be waited out)."""
        fire = False
        with self._lock:
            if self._opened_at is None:
                self._opened_at = self.clock()
                self.reason = f"tripped: {kind} {detail}"
                if not self._logged:
                    self._logged = True
                    fire = True
                    self.log.error("nvmekv: circuit breaker OPEN, backend disabled "
                                   "(all loads fail, no writes): %s", self.reason)
        if fire and self.on_open is not None:
            try:
                self.on_open(self.reason)
            except Exception as e:
                self.log.warning("nvmekv: breaker on_open hook failed: %s", e)

    def record(self, kind: str, detail: str = "") -> None:
        fire = False
        with self._lock:
            if kind == "timeout":
                self.timeouts += 1
            now = self.clock()
            self._ev.append(now)
            while self._ev and now - self._ev[0] > self.window:
                self._ev.popleft()
            if self._opened_at is None and len(self._ev) >= self.max_events:
                self._opened_at = now
                self.reason = f"{len(self._ev)} errors in {self.window:.0f}s, last: {kind} {detail}"
                if not self._logged:
                    self._logged = True
                    fire = True
                    self.log.error("nvmekv: circuit breaker OPEN, backend disabled "
                                   "(all loads fail, no writes): %s", self.reason)
        if fire and self.on_open is not None:
            try:
                self.on_open(self.reason)
            except Exception as e:  # never raise out of the breaker
                self.log.warning("nvmekv: breaker on_open hook failed: %s", e)


# ----------------------------------------------------- timeouts / completions
class OpState:
    """Shared between the I/O thread and its TimedCompletion.

    COMMIT POINT: a load may only expire (be reported as timed out, which lets
    the engine reclaim the destination blocks) while it has not started to
    deliver into the destination.  commit() and cancel() are mutually
    exclusive under one lock: after commit() the op can no longer be
    abandoned, so no copy can ever land in a buffer the engine already
    reclaimed; after cancel() commit() fails and the destination stays
    untouched."""

    __slots__ = ("submitted", "started", "cancelled", "committed", "committed_at", "lock")

    def __init__(self):
        self.submitted = time.monotonic()
        self.started: float | None = None
        self.cancelled = False
        self.committed = False
        self.committed_at: float | None = None
        self.lock = threading.Lock()

    def start(self) -> bool:
        with self.lock:
            if self.cancelled:
                return False
            self.started = time.monotonic()
            return True

    def commit(self) -> bool:
        with self.lock:
            if self.cancelled:
                return False
            self.committed = True
            self.committed_at = time.monotonic()
            return True

    def cancel(self) -> bool:
        with self.lock:
            if self.committed:
                return False
            self.cancelled = True
            return True


_tls = threading.local()


def _cancelled() -> bool:
    st = getattr(_tls, "state", None)
    return bool(st is not None and st.cancelled)


def _commit_delivery() -> None:
    """Called by read_file right before the first byte goes to the destination."""
    st = getattr(_tls, "state", None)
    if st is not None and not st.commit():
        raise KVTimeoutError("op cancelled after timeout; destination untouched")


class TimedCompletion:
    """IOCompletion that reports done() once the per-op deadline passed.

    The deadline counts from the moment the I/O thread starts the op (after
    the GPU ready event); a queue-wait limit protects against a pool that is
    stuck.  A late result of an expired op is discarded, and an expired load
    never touches the destination buffers (OpState commit point).

    Once a load has committed (started delivering into the destination) it can
    NOT expire any more: reporting it done would let the engine reuse blocks a
    still-running copy writes into (cross-request KV corruption).  Instead a
    delivery that outlives `stall_timeout` is a STALL: the breaker is tripped
    (backend off, peers/scheduler told), `on_stall` runs, and the completion
    stays not-done until the copy really returns."""

    def __init__(self, fut: Future, state: OpState, timeout: float,
                 queue_timeout: float, breaker: CircuitBreaker, label: str = "",
                 stall_timeout: float | None = None, on_stall: Callable | None = None):
        self.fut, self.state = fut, state
        self.timeout, self.queue_timeout = timeout, queue_timeout
        self.breaker, self.label = breaker, label
        self.stall_timeout = timeout if stall_timeout is None else stall_timeout
        self.on_stall = on_stall
        self._expired = False
        self._stalled = False
        self._lock = threading.Lock()

    def _check_stall(self) -> None:
        t = self.state.committed_at
        if self._stalled or t is None or time.monotonic() - t <= self.stall_timeout:
            return
        with self._lock:
            if self._stalled:
                return
            self._stalled = True
        self.breaker.log.critical(
            "nvmekv: device copy of %s stalled > %.1fs; the destination can NOT be "
            "released while it runs; backend disabled", self.label, self.stall_timeout)
        self.breaker.trip("stall", self.label)
        if self.on_stall is not None:
            try:
                self.on_stall(self.label)
            except Exception as e:
                self.breaker.log.warning("nvmekv: on_stall hook failed: %s", e)

    def _check_expiry(self) -> bool:
        if self._expired:
            return True
        now = time.monotonic()
        s = self.state.started
        over = (now - s > self.timeout) if s is not None else (
            now - self.state.submitted > self.queue_timeout)
        if self.state.committed:
            self._check_stall()
            return False
        if not over:
            return False
        if not self.state.cancel():  # committed in the meantime: cannot abandon it
            self._check_stall()
            return False
        with self._lock:
            if not self._expired:
                self._expired = True
                self.breaker.record("timeout", self.label)
        return True

    def done(self) -> bool:
        return self.fut.done() or self._check_expiry()

    def result(self, timeout: float | None = None):
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            if self.fut.done():
                return self.fut.result()
            if self._check_expiry():
                raise KVTimeoutError(f"op timed out ({self.label})")
            slice_ = 0.05
            if end is not None:
                rem = end - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("result() timeout")
                slice_ = min(slice_, rem)
            _fut_wait([self.fut], timeout=slice_)


def submit_timed(pool, fn: Callable, *args, pre: Callable | None = None,
                 timeout: float, queue_timeout: float | None = None,
                 breaker: CircuitBreaker, label: str = "",
                 stall_timeout: float | None = None,
                 on_stall: Callable | None = None) -> TimedCompletion:
    state = OpState()

    def run():
        if pre is not None:
            pre()
        if not state.start():  # expired while queued: never touch anything
            raise KVTimeoutError("expired in queue")
        _tls.state = state
        try:
            return fn(*args)
        finally:
            _tls.state = None

    fut = pool.submit(run)
    return TimedCompletion(fut, state, timeout,
                           queue_timeout if queue_timeout else timeout * 10,
                           breaker, label, stall_timeout=stall_timeout,
                           on_stall=on_stall)


# ------------------------------------------------------------------ epochs
_EP_RE = re.compile(r"^([0-9a-f]{16})\.(running|clean|bad|starting|disabled)$")


class ScanResult(NamedTuple):
    """Immutable snapshot of one EpochView scan.

    `locked` is the completeness view (every epoch whose owner held the flock
    at the time of the scan), `alive` the store/load trust view, `unknown` the
    ids whose liveness could not be determined and `ok` is False after a
    failed epoch-dir listdir.  LayoutResolver only ever uses this snapshot (an
    object returned by scan()), never the mutable sets of the view: a
    concurrent scan() from state() can reset those at any time."""

    locked: frozenset[int]
    alive: frozenset[int]
    unknown: frozenset[int]
    ok: bool


def _marker_state(edir: str, eid: int, kind: str) -> int:
    """1 = marker exists, 0 = absent, -1 = cannot tell (one stat)."""
    try:
        os.stat(os.path.join(edir, f"{eid:016x}.{kind}"))
        return 1
    except FileNotFoundError:
        return 0
    except OSError:
        return -1


def _touch_synced(path: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class EpochView:
    """Liveness-aware view of the epoch markers of a state directory.

    Liveness protocol: the owner of an epoch holds an EXCLUSIVE flock on its
    `<id>.running` file for its whole life.  Everybody else only ever tries a
    SHARED non-blocking lock.  That fails if and only if the owner is alive
    (scanners never block each other, so a concurrently scanning peer can not
    be mistaken for a live owner).  A successful shared lock means the owner
    is gone; then `.clean` decides (re-checked AFTER the lock was obtained, the
    owner writes it before it lets go of the lock), otherwise the epoch is bad.

    A peer that was alive is NOT trusted forever: state() re-tests the lock on
    every call for that epoch (open + flock + close, no fd is kept), so a peer
    that dies later is detected at the next read.

    `alive` keeps the trust-oriented view used by store/load decisions (an
    epoch that tainted itself with `.bad` is not in it unless it is also
    `.disabled`).  `locked` is the COMPLETENESS view: every epoch id whose
    owner held the lock at the last test, including tainted `.bad`/`.disabled`
    epochs.  The layout resolver must require a record from every id in
    `locked`, otherwise a live but tainted worker would serve loads without
    its prefix being checked.  `unknown` holds ids whose lock test failed
    (EMFILE/ENOLCK/EIO/open error, or a missing `.running` without the proof
    `.clean` / retired `.bad`) and `scan_ok` is False after a failed listdir:
    in both cases the complete liveness set is unknown and the resolver must
    return no prefixes (fail closed).

    A missing `.running` is only proof of death with `.clean` (clean_shutdown
    writes it before it unlinks `.running`) or with `.bad` and no `.running`
    (EpochRegistry writes `.bad` first, then unlinks `.running` after it
    proved the lock free).  Everything else is UNKNOWN: the epoch id may
    still own an unlinked inode (see the marker-gone regression) and may
    serve loads.

    scan() returns an immutable ScanResult.  The snapshot (and the layout
    resolver's directory signature) is rebuilt at most every
    `scan_interval` seconds (default 0.25, configurable); between rebuilds the
    last snapshot is returned.  A scan never re-tests epochs that were proven
    dead (`_retired`): epoch ids are never reused, so their lock state cannot
    change.

    mark=True also records dead unclean epochs as `.bad` (needs write access)."""

    def __init__(self, edir: str, own: int | None = None, mark: bool = False,
                 min_rescan: float = 0.05, scan_interval: float = 0.25,
                 logger=None):
        self.dir, self.own, self.mark = edir, own, mark
        self.log = logger or logging.getLogger("nvmekv")
        self._lock = threading.RLock()
        self._min_rescan = min_rescan
        self._scan_interval = max(0.0, float(scan_interval))
        self.clean: set[int] = set()
        self.bad: set[int] = set()
        self.alive: set[int] = set()  # epoch ids whose owner held the lock when last tested
        # Every lock-holding epoch (also .bad/.disabled tainted ones) and the
        # ids whose liveness could not be determined by the last scan.
        self.locked: set[int] = set()
        self.unknown: set[int] = set()
        self.unknown_reasons: dict[int, str] = {}
        self.scan_ok = False
        self.disabled: set[int] = set()
        self._retired: set[int] = set()  # proven dead; never lock-tested again
        self._logged_unknown: set[int] = set()
        self._logged_scan_error = False
        self._snapshot: ScanResult | None = None
        self._last_scan = 0.0
        self.scan()

    @property
    def state_unknown(self) -> bool:
        """True if the last scan was incomplete or any lock test failed."""
        return (not self.scan_ok) or bool(self.unknown)

    # -- helpers (call with the lock held)
    def _p(self, eid: int, kind: str) -> str:
        return os.path.join(self.dir, f"{eid:016x}.{kind}")

    def _mark_unknown(self, eid: int, reason: str) -> None:
        """Not trusted, and not proven dead either: at least one marker of
        this epoch cannot be read.  One ERROR per epoch/process (with path and
        errno in `reason`); the resolver returns () while the id is in
        `unknown`."""
        self.alive.discard(eid)
        self.locked.discard(eid)
        self.unknown.add(eid)
        self.unknown_reasons[eid] = reason
        if eid not in self._logged_unknown:
            self._logged_unknown.add(eid)
            self.log.error(
                "nvmekv: epoch %016x liveness UNKNOWN (%s); the scheduler returns no "
                "worker prefixes (all lookups MISS) until it is readable or proven dead",
                eid, reason)

    def _resolve_dead(self, eid: int) -> bool:
        """The owner is gone (proven: the shared lock was free, or a missing
        `.running` with `.clean` / retired `.bad`).  Decide clean vs bad.
        Returns False if the marker state cannot be read: then the epoch is
        UNKNOWN and never trusted."""
        self.alive.discard(eid)
        self.locked.discard(eid)
        self.unknown.discard(eid)
        b = self._marker(eid, "bad")
        if b < 0:
            self._mark_unknown(eid, f"cannot read {self._p(eid, 'bad')}")
            return False
        if b > 0:
            self.bad.add(eid)
            self.clean.discard(eid)
            self._retired.add(eid)
            if self.mark:
                try:
                    os.unlink(self._p(eid, "running"))  # retire .running
                except OSError:
                    pass
            return True
        c = self._marker(eid, "clean")
        if c < 0:
            self._mark_unknown(eid, f"cannot read {self._p(eid, 'clean')}")
            return False
        if c > 0:
            if eid not in self.bad:
                self.clean.add(eid)
            self._retired.add(eid)
            return True
        self.bad.add(eid)  # never declared clean: unclean death
        self._retired.add(eid)
        if self.mark:
            try:
                _touch_synced(self._p(eid, "bad"))  # marker first ...
                fsync_dir(self.dir)
            except OSError:
                pass
            else:
                try:
                    os.unlink(self._p(eid, "running"))  # ... then retire .running
                except OSError:
                    pass
        return True

    def _missing_running_proof(self, eid: int) -> bool:
        """True only if a missing `.running` proves the owner is dead:
        `.clean`, or `.bad` without `.running` (EpochRegistry retires the
        marker only after it took the lock).  A stat error is never proof."""
        b = self._marker(eid, "bad")
        if b < 0:
            return False
        if b > 0:
            return True
        c = self._marker(eid, "clean")
        return c > 0

    def _test_alive(self, eid: int, add_alive: bool = True) -> bool | None:
        """True iff the owner of `eid` still holds its lock (fresh test, no fd
        kept), False if it is PROVEN dead, None if it cannot be told (EMFILE,
        ENOLCK, EIO, or a missing `.running` without proof).  FAIL CLOSED:
        callers must treat None as 'not trusted', never as 'still alive'.

        `locked` is updated on every successful test; `alive` (the
        store/load trust view) only when `add_alive` is true, so a live but
        `.bad`-tainted epoch is mandatory for the layout resolver without
        changing store/load trust."""
        path = self._p(eid, "running")
        try:
            fd = os.open(path,
                         os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK
                         | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            if self._missing_running_proof(eid):
                self._resolve_dead(eid)
            else:
                self._mark_unknown(
                    eid, f"missing {path} without .clean/.bad proof")
            return None if eid in self.unknown else False
        except OSError as e:
            self._mark_unknown(
                eid, f"cannot open {path}: {type(e).__name__} "
                     f"errno {e.errno} ({e.strerror})")
            return None
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                self.locked.add(eid)
                self.unknown.discard(eid)
                self.unknown_reasons.pop(eid, None)
                if add_alive:
                    self.alive.add(eid)
                return True
            except OSError as e:
                self._mark_unknown(
                    eid, f"cannot flock {path}: {type(e).__name__} "
                         f"errno {e.errno} ({e.strerror})")
                return None
            self._resolve_dead(eid)  # lock held by us (shared): owner is dead
            return None if eid in self.unknown else False
        finally:
            os.close(fd)

    def _marker(self, eid: int, kind: str) -> int:
        """1 = marker exists, 0 = absent, -1 = cannot tell (one stat)."""
        return _marker_state(self.dir, eid, kind)

    def _taint_check(self, eid: int) -> int:
        """Re-read the taint markers of an epoch that is cached as alive or
        clean: a peer that tainted itself (.bad: fsync / dir-fsync failure,
        breaker; .disabled) after we trusted it must lose our trust too, like
        for a fresh process.  1 = tainted (cached as bad now), 0 = fine,
        -1 = cannot tell."""
        unknown = False
        for kind in ("bad", "disabled"):
            m = self._marker(eid, kind)
            if m > 0:
                self.bad.add(eid)
                self.clean.discard(eid)
                if kind == "disabled":
                    self.disabled.add(eid)
                return 1
            unknown = unknown or m < 0
        return -1 if unknown else 0

    def _publish_snapshot(self) -> ScanResult:
        """Build (and remember) the immutable snapshot of the current sets."""
        snap = ScanResult(frozenset(self.locked), frozenset(self.alive),
                          frozenset(self.unknown), self.scan_ok)
        self._snapshot = snap
        return snap

    def scan(self, force: bool = False) -> ScanResult:
        """Re-scan the epoch markers and return an immutable ScanResult.

        At most once per `scan_interval` seconds (default 0.25); in between
        the last snapshot is returned unchanged.  `force=True` always scans
        (tests / janitor).  A caller must use the returned object, never the
        mutable attributes: a concurrent scan() may reset them."""
        with self._lock:
            now = time.monotonic()
            if (not force and self._snapshot is not None
                    and now - self._last_scan < self._scan_interval):
                return self._snapshot
            self._last_scan = now
            try:
                names = os.listdir(self.dir)
            except FileNotFoundError:
                names = []  # no epoch dir = no epochs (not an unknown state)
            except OSError as e:
                # The complete liveness set is unknown.  Keep the cached sets
                # (store/load decisions stay fail closed via state()), but mark
                # the state as unknown so the layout resolver returns ().
                self.scan_ok = False
                self.unknown.update(self.alive)
                self.unknown.update(self.locked)
                why = (f"epoch listdir failed: {type(e).__name__} "
                       f"errno {e.errno} ({e.strerror})")
                for eid in self.alive | self.locked:
                    self.unknown_reasons.setdefault(eid, why)
                if not self._logged_scan_error:
                    self._logged_scan_error = True
                    self.log.error(
                        "nvmekv: cannot read epoch directory %s (%s errno %s); "
                        "liveness UNKNOWN, the scheduler returns no worker prefixes",
                        self.dir, type(e).__name__, e.errno)
                return self._publish_snapshot()
            states: dict[int, set] = {}
            for n in names:
                m = _EP_RE.match(n)
                if m:
                    states.setdefault(int(m.group(1), 16), set()).add(m.group(2))
            self.disabled = {e for e, st in states.items() if "disabled" in st}
            previous_unknown = set(self.unknown)
            self.unknown = set()  # every relevant entry is re-tested below
            self.unknown_reasons = {}
            # Re-test not only the epochs visible in this listdir but also
            # cached live/locked/unknown ids whose markers disappeared:
            # otherwise a stale entry would make the resolver require a record
            # forever (permanent MISS) or forget a failed lock test.
            for eid in (set(states) | set(self.alive) | set(self.locked)
                        | previous_unknown):
                st = states.get(eid, set())
                if eid == self.own:
                    if not getattr(self, "closed", False) and "running" in st:
                        self.locked.add(eid)
                    else:
                        self.locked.discard(eid)
                    continue
                tainted = "bad" in st or "disabled" in st  # (.disabled is written before .bad)
                if tainted:
                    self.bad.add(eid)
                    self.clean.discard(eid)
                if eid in self._retired:
                    # Proven dead (epoch ids are never reused): do not test its
                    # lock again on every scan.  A late .bad/.disabled still
                    # taints the cached verdict above.
                    self.locked.discard(eid)
                    self.alive.discard(eid)
                    self.unknown.discard(eid)
                    if not tainted and "clean" in st and eid not in self.bad:
                        self.clean.add(eid)
                    continue
                if "running" in st:
                    # A live tainted worker still holds its lock and may keep
                    # serving loads: it belongs in `locked` (completeness), but
                    # only a .disabled one belongs in `alive` (trust view, as
                    # before 0.1.5).
                    alive = self._test_alive(
                        eid, add_alive=(not tainted) or "disabled" in st)
                    if alive is None and eid not in self.unknown:
                        self.unknown.add(eid)
                        self.unknown_reasons.setdefault(
                            eid, "epoch lock test returned unknown")
                    if tainted and "disabled" not in st:
                        self.alive.discard(eid)
                elif eid in self.alive or eid in self.locked or eid in previous_unknown:
                    alive = self._test_alive(eid, add_alive=(eid in self.alive))
                    if alive is None and eid not in self.unknown:
                        self.unknown.add(eid)
                        self.unknown_reasons.setdefault(
                            eid, "epoch lock test returned unknown")
                    if tainted:
                        self.alive.discard(eid)
                elif tainted:
                    # No .running and no lock test.  `.bad` is the retirement
                    # proof; `.disabled` alone is not.
                    if "bad" in st:
                        self.bad.add(eid)
                        self.locked.discard(eid)
                        self.alive.discard(eid)
                        self.unknown.discard(eid)
                        self._retired.add(eid)
                    else:
                        self._mark_unknown(
                            eid, f"missing {self._p(eid, 'running')} without "
                                 f".clean/.bad proof")
                elif "clean" in st and eid not in self.bad:
                    # keep the bad verdict (never upgrade a tainted epoch to
                    # clean/trusted); scan_epochs() uses this set for the janitor
                    self.clean.add(eid)
                    self.locked.discard(eid)
                    self.alive.discard(eid)
                    self.unknown.discard(eid)
                    self._retired.add(eid)
                # only "starting": ignore (nothing was written yet)
            self.scan_ok = True
            self.unknown_reasons = {k: v for k, v in self.unknown_reasons.items()
                                    if k in self.unknown}
            return self._publish_snapshot()

    def state(self, eid: int) -> int:
        """1 = trusted, -1 = known bad, 0 = unknown (peer not visible (yet))."""
        with self._lock:
            for attempt in range(3):
                if eid in self.bad:
                    return -1
                if eid == self.own:
                    return 1
                if eid in self.clean or eid in self.alive:
                    # Cached verdicts are re-validated on EVERY call: taint
                    # markers (a peer may taint itself after we trusted it, also
                    # after .clean) and, for a live peer, its lock.
                    t = self._taint_check(eid)
                    if t > 0:
                        return -1
                    if t < 0:
                        return 0
                    if eid in self.clean:
                        return 1
                    alive = self._test_alive(eid)
                    if alive:
                        return 1
                    if alive is None:  # cannot tell (EMFILE, ENOLCK ...): not trusted
                        return 0
                    continue  # became bad/clean: re-evaluate
                if attempt == 0 and time.monotonic() - self._last_scan > self._min_rescan:
                    self.scan()
                    continue
                break
            return -1 if eid in self.bad else 0

    def any_alive_disabled(self) -> bool:
        with self._lock:
            return any(e in self.alive for e in self.disabled)

    def close(self):
        pass


def scan_epochs(edir: str, mark: bool, own: int | None = None) -> tuple[set, set]:
    """One-shot (good, bad) epoch id sets (offline tools, janitor)."""
    v = EpochView(edir, own=own, mark=mark)
    return set(v.clean) | set(v.alive) | ({own} if own is not None else set()), set(v.bad)


def scan_epochs_report(edir: str, mark: bool, own: int | None = None,
                       logger=None) -> tuple[set, set, dict[int, str]]:
    """One-shot (good, bad, unknown reasons) sets (janitor report)."""
    v = EpochView(edir, own=own, mark=mark, logger=logger)
    good = set(v.clean) | set(v.alive) | ({own} if own is not None else set())
    return good, set(v.bad), dict(v.unknown_reasons)


def epoch_dead(edir: str, eid: int) -> bool:
    """True only if it is PROVEN that no owner holds the epoch lock.

    A lock test that acquires the shared lock means the owner is gone
    (True).  A held lock means alive (False).  A `.running` file that cannot
    be opened/flocked (EIO, EMFILE, ENOLCK, ...) is UNKNOWN and therefore
    False: offline tools must never delete data of an epoch they cannot
    prove dead.  A missing `.running` file is proof with `.clean`
    (clean_shutdown writes .clean before it unlinks .running) or with `.bad`
    (EpochRegistry writes .bad first and only then unlinks .running, after it
    proved the lock free); otherwise it stays unknown as well."""
    running = os.path.join(edir, f"{eid:016x}.running")
    try:
        fd = os.open(running, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK
                     | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        b = _marker_state(edir, eid, "bad")
        if b < 0:
            return False
        if b > 0:
            return True
        return _marker_state(edir, eid, "clean") > 0
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False  # owner alive
        except OSError:
            return False  # cannot tell -> not proven dead
        return True  # lock is free: owner gone
    finally:
        os.close(fd)


class EpochRegistry(EpochView):
    """This process' epoch plus a view of the others."""

    def __init__(self, root: str, logger, scan_interval: float = 0.25):
        self.log = logger
        edir = os.path.join(root, STATE_DIR, EPOCH_SUBDIR)
        os.makedirs(edir, exist_ok=True)
        # An epoch id is NEVER reused: refuse an id for which ANY marker exists
        # (a stale .clean would make an unclean run look clean; a live .running
        # would be replaced under its owner), and create both names exclusively
        # (.running via link(), never rename() over an existing file).
        for _attempt in range(16):
            cand = secrets.randbits(64)
            if any(os.path.lexists(os.path.join(edir, f"{cand:016x}.{k}"))
                   for k in ("starting", "running", "clean", "bad", "disabled")):
                continue
            starting = os.path.join(edir, f"{cand:016x}.starting")
            running = os.path.join(edir, f"{cand:016x}.running")
            try:
                fd = os.open(starting, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o644)
            except FileExistsError:
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.write(fd, json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                                         "t": time.time()}).encode())
                os.fsync(fd)
                os.link(starting, running)  # EEXIST if somebody owns this id; lock stays with the inode
            except FileExistsError:
                os.close(fd)
                os.unlink(starting)
                continue
            except BaseException:
                os.close(fd)
                try:
                    os.unlink(starting)
                except OSError:
                    pass
                raise
            os.unlink(starting)
            self.id, self._fd, self.running = cand, fd, running
            break
        else:
            raise RuntimeError("cannot allocate an unused epoch id")
        fsync_dir(edir)
        self.closed = False
        super().__init__(edir, own=self.id, mark=True, logger=logger,
                         scan_interval=scan_interval)

    def mark_self_bad(self):
        try:
            _touch_synced(self._p(self.id, "bad"))
        except OSError:
            pass
        with self._lock:
            self.bad.add(self.id)

    def mark_self_disabled(self):
        try:
            _touch_synced(self._p(self.id, "disabled"))
        except OSError:
            pass

    def state(self, eid: int) -> int:
        if eid == self.id:
            return -1 if self.id in self.bad else 1
        return super().state(eid)

    def abandon(self):
        """Release the lock without writing any marker (-> epoch counts as unclean)."""
        if self.closed:
            return
        self.closed = True
        self.close()
        os.close(self._fd)

    def clean_shutdown(self):
        if self.closed:
            return
        self.closed = True
        if self.id not in self.bad:
            _touch_synced(self._p(self.id, "clean"))
            fsync_dir(self.dir)
            try:
                os.unlink(self.running)
            except OSError:
                pass
        self.close()
        os.close(self._fd)  # releases the exclusive flock


# --------------------------------------------------------- worker prefixes
class LayoutResolver:
    """Read-only view of the path prefixes published by LIVE workers.

    vLLM computes the block-file folder from FileMapper.fields, and a worker
    and the scheduler can end up with different fields (e.g. the replicated
    MLA layout of a DP/TP=1 worker vs. the scheduler's own fields).  A worker
    therefore publishes `<root>/.nvmekv/layout/<epoch>.json` with the prefix
    it actually writes to; the scheduler asks this class for all such
    prefixes and checks every candidate path.

    COMPLETENESS: prefixes are only returned when EVERY epoch that the
    EpochView reports as LOCKED has a valid layout record.  `locked` (not
    `alive`) is the mandatory set: an epoch that tainted itself with `.bad` /
    `.disabled` still holds its flock and keeps serving loads, so its prefix
    must be checked too.  A missing, unreadable or invalid record (failed
    publication, not written yet, malformed JSON, record of another epoch,
    prefix outside the root, ...) counts as missing and makes the result () ->
    every lookup MISS (fail closed).  Records of dead epochs do not constrain
    the result.  If the liveness state itself is unknown (`EpochView` lock test
    failed, or its listdir failed), the result is () as well.

    The returned prefixes are the LITERAL strings the worker published:
    tombstones are keyed by the literal block-file path string (_tomb_file),
    so a scheduler that rewrote a prefix with os.path.realpath would not find
    a tombstone written by a worker whose root_dir was a symlink or contained
    duplicate/trailing slashes.  realpath() is only used to check that the
    prefix lies below root (no `..`, no symlink out of the root).

    A record is ignored unless its file name is `<16 hex>.json`, matches the
    `epoch` inside, is a regular file <= 4 KiB, has `v == 1`, and its prefix
    is absolute and resolves strictly below `root`.  Malformed JSON, unknown
    fields or any I/O error mean "this record is missing"; the first invalid
    record of an epoch logs one WARNING with the reason.  The result is a
    sorted, de-duplicated tuple of literal prefixes.

    The result is cached, but the cache key includes a signature of the
    layout directory (dir `st_mtime_ns`/`st_ino` plus `st_ino`/`st_size`/
    `st_mtime_ns`/`st_ctime_ns` of every record).  The liveness snapshot and
    the signature are rebuilt at most every `scan_interval_s` seconds
    (default 0.25, configurable); between rebuilds the last complete snapshot
    is used.  A deleted or rewritten record is therefore noticed within one
    interval, not only after `recheck_s`; every probe still checks the file
    header itself.  prefixes() itself does blocking file-system I/O;
    LookupVerifier runs it on its daemon pool under a deadline.  Never
    raises: every problem is an empty/miss result (fail closed)."""

    def __init__(self, root: str, epoch_view: "EpochView | None",
                 recheck_s: float = 2.0, logger=None,
                 scan_interval_s: float = 0.25):
        self.root = root
        self.epoch_view = epoch_view
        self.log = logger or logging.getLogger("nvmekv")
        self._root_real = os.path.realpath(root)
        self._recheck_s = max(0.0, float(recheck_s))
        self._scan_interval_s = max(0.0, float(scan_interval_s))
        self._lock = threading.Lock()
        self._prefixes: tuple[str, ...] = ()
        self._locked: frozenset[int] = frozenset()
        self._sig = None
        self._at = 0.0
        self._loaded = False
        self._snap: ScanResult | None = None
        self._logged_multi_fields = False
        self._warned: set[int] = set()

    def _invalidate(self):
        """Drop the cache (call with self._lock held)."""
        self._prefixes = ()
        self._locked = frozenset()
        self._sig = None
        self._at = 0.0
        self._loaded = False
        self._snap = None

    def _warn_invalid(self, eid: int, reason: str) -> None:
        """One WARNING per epoch (and process) with the concrete reason."""
        if eid in self._warned:
            return
        self._warned.add(eid)
        self.log.warning(
            "nvmekv: live epoch %016x has no valid layout record (%s); all "
            "scheduler lookups MISS until it is repaired", eid, reason)

    def _layout_signature(self, d: str):
        """Cheap fingerprint of the layout dir; None if it cannot be read.

        The directory mtime/inode catches create/delete/rename; per record
        inode/size/mtime/ctime catches an atomic replacement or an in-place
        rewrite (even if mtime is restored).  A missing dir is a valid
        signature (all live epochs are incomplete)."""
        try:
            dst = os.stat(d)
            names = os.listdir(d)
        except FileNotFoundError:
            return ("missing",)
        except OSError:
            return None
        recs = []
        for name in names:
            if LAYOUT_RE.fullmatch(name) is None:
                continue
            try:
                st = os.lstat(os.path.join(d, name))
            except OSError:
                return None
            recs.append((name, st.st_ino, st.st_size, st.st_mtime_ns,
                         st.st_ctime_ns))
        recs.sort()
        return (dst.st_mtime_ns, dst.st_ino, tuple(recs))

    def _read(self, locked: frozenset[int]) -> tuple[tuple[str, ...], frozenset[str]]:
        """One scan of the layout dir: (literal prefixes, fields_sha values).

        The prefixes are () unless every id in `locked` has a fully valid
        record.  fields_sha is diagnostic (one-root warning)."""
        d = os.path.join(self.root, STATE_DIR, LAYOUT_SUBDIR)
        try:
            names = os.listdir(d)
        except FileNotFoundError:
            names = []
        except OSError:
            return (), frozenset()
        found: set[int] = set()
        out: set[str] = set()
        shas: set[str] = set()
        for name in names:
            m = LAYOUT_RE.fullmatch(name)
            if m is None:
                continue
            eid = int(m.group(1), 16)
            if eid not in locked:
                continue
            p = os.path.join(d, name)
            try:
                lst = os.lstat(p)
                if not _stat.S_ISREG(lst.st_mode):
                    self._warn_invalid(eid, "not a regular file")
                    continue
                if lst.st_size > LAYOUT_MAX_BYTES:
                    self._warn_invalid(eid, f"record too large ({lst.st_size} B)")
                    continue
                fd = os.open(p, _OPEN_RD)  # O_NONBLOCK | O_NOFOLLOW
                try:
                    st = os.fstat(fd)
                    if not _stat.S_ISREG(st.st_mode):
                        self._warn_invalid(eid, "not a regular file (race)")
                        continue
                    if st.st_size > LAYOUT_MAX_BYTES:
                        self._warn_invalid(eid, f"record too large ({st.st_size} B)")
                        continue
                    raw = b""
                    while len(raw) <= LAYOUT_MAX_BYTES:
                        chunk = os.read(fd, LAYOUT_MAX_BYTES + 1 - len(raw))
                        if not chunk:
                            break
                        raw += chunk
                finally:
                    os.close(fd)
                if len(raw) > LAYOUT_MAX_BYTES:
                    self._warn_invalid(eid, f"record too large (> {LAYOUT_MAX_BYTES} B)")
                    continue
                try:
                    rec = json.loads(raw)
                except (ValueError, TypeError) as e:
                    self._warn_invalid(eid, f"invalid JSON ({type(e).__name__})")
                    continue
                if not isinstance(rec, dict):
                    self._warn_invalid(eid, "record is not a JSON object")
                    continue
                if type(rec.get("v")) is not int or rec["v"] != 1:
                    self._warn_invalid(eid, f"unsupported record version {rec.get('v')!r}")
                    continue
                if rec.get("epoch") != f"{eid:016x}":
                    self._warn_invalid(eid, "epoch field does not match the file name")
                    continue
                prefix = rec.get("prefix")
                if not isinstance(prefix, str):
                    self._warn_invalid(eid, "prefix is not a string")
                    continue
                if not prefix:
                    self._warn_invalid(eid, "prefix is empty")
                    continue
                if "\x00" in prefix:
                    self._warn_invalid(eid, "prefix contains NUL")
                    continue
                if not os.path.isabs(prefix):
                    self._warn_invalid(eid, "prefix is not absolute")
                    continue
                try:
                    real = os.path.realpath(prefix)
                except OSError as e:
                    self._warn_invalid(eid, f"cannot resolve prefix ({type(e).__name__}: {e})")
                    continue
                if real == self._root_real or not real.startswith(self._root_real + os.sep):
                    self._warn_invalid(eid, "prefix is outside root_dir")
                    continue  # outside the root (or the root itself): invalid
            except OSError as e:
                self._warn_invalid(eid, f"unreadable ({type(e).__name__}: {e})")
                continue
            except Exception as e:  # noqa: BLE001 - any problem = missing record
                self._warn_invalid(eid, f"unreadable ({type(e).__name__}: {e})")
                continue
            # Fully valid: this live epoch is complete.  Keep the LITERAL
            # string (tombstones are keyed by it), not its realpath.
            found.add(eid)
            out.add(prefix)
            sha = rec.get("fields_sha")
            if isinstance(sha, str) and sha:
                shas.add(sha)
        missing = locked - found
        if missing:
            for eid in sorted(missing):
                self._warn_invalid(eid, "no valid layout record")
            return (), frozenset()  # a live epoch is missing/invalid: complete miss
        return tuple(sorted(out)), frozenset(shas)

    def prefixes(self) -> tuple[str, ...]:
        try:
            with self._lock:
                now = time.monotonic()
                ev = self.epoch_view
                scan = getattr(ev, "scan", None) if ev is not None else None
                if ev is None or scan is None:
                    self._invalidate()
                    return ()
                try:
                    snap = scan()  # immutable snapshot, flock test of .running
                except Exception:
                    self._invalidate()
                    return ()
                if not isinstance(snap, ScanResult):
                    # A view that cannot hand out an immutable snapshot is
                    # not trusted (never read its mutable sets).
                    self._invalidate()
                    return ()
                if not snap.ok or snap.unknown:
                    # Liveness unknown: never return a possibly incomplete set.
                    self._invalidate()
                    return ()
                # Throttle: the snapshot and the layout-dir signature are
                # rebuilt at most every scan_interval_s.  Within that window
                # the last complete result is reused.
                if (self._loaded and snap == self._snap
                        and now - self._at < self._scan_interval_s):
                    return self._prefixes
                d = os.path.join(self.root, STATE_DIR, LAYOUT_SUBDIR)
                sig = self._layout_signature(d)
                if sig is None:
                    self._invalidate()
                    return ()
                if (self._loaded and snap.locked == self._locked
                        and sig == self._sig and now - self._at < self._recheck_s):
                    self._snap = snap
                    return self._prefixes
                prefixes, shas = self._read(snap.locked)
                # Re-check the fingerprint: a publication that raced with the
                # read leaves a mixed snapshot, which must not be cached.
                if self._layout_signature(d) != sig:
                    self._invalidate()
                    return ()
                if len(shas) > 1 and not self._logged_multi_fields:
                    self._logged_multi_fields = True
                    self.log.warning(
                        "nvmekv: live worker epochs published %d different fields_sha "
                        "values; run at most ONE engine per root_dir (foreign live "
                        "epochs on the same root force permanent lookup misses): %s",
                        len(shas), sorted(shas))
                self._prefixes = prefixes
                self._locked, self._sig, self._at = snap.locked, sig, now
                self._snap = snap
                self._loaded = True
                return self._prefixes
        except Exception:
            self._invalidate()
            return ()


# ------------------------------------------------------------ mount guard
class MountGuard:
    """Re-checkable fail-closed mount identity.

    Remembers (st_dev, st_ino) of the sentinel and st_dev of the root at
    init.  ok() is two stat() calls; every `interval` seconds the sentinel is
    re-read and its volume id compared.  If the NVMe mount drops (root_dir
    then resolves to the underlying filesystem, where the sentinel does not
    exist) or is replaced by another filesystem, ok() turns False and the
    caller must not write.  A re-written sentinel (same device, same volume
    id) is accepted."""

    def __init__(self, root: str, volume_id: str, interval: float = 5.0):
        self.root, self.vol, self.interval = root, volume_id, interval
        self.sentinel = os.path.join(root, SENTINEL_NAME)
        st = os.stat(self.sentinel)
        self.key = (st.st_dev, st.st_ino)
        self.root_dev = os.stat(root).st_dev
        self._last_full = time.monotonic()
        self.reason = ""

    def ok(self) -> bool:
        try:
            st = os.stat(self.sentinel)
            rdev = os.stat(self.root).st_dev
            now = time.monotonic()
            changed = (st.st_dev, st.st_ino) != self.key
            if st.st_dev != self.key[0] or rdev != self.root_dev:
                self.reason = "root_dir / sentinel is on a different device than at start"
                return False
            if changed or now - self._last_full > self.interval:
                d = read_sentinel(self.root)
                if d.get("volume_id") != self.vol:
                    self.reason = "sentinel volume id changed"
                    return False
                self.key = (st.st_dev, st.st_ino)
                self._last_full = now
            return True
        except Exception as e:
            self.reason = f"sentinel check failed: {type(e).__name__}: {e}"
            return False


def resolve_namespace(root: str, vol, wfp, img, extra, require_ns, log):
    """Shared by writer-side store and scheduler-side verifier.
    Returns (ns_fp, fs_uuid_verified, guard).  Raises on any problem."""
    try:
        absolute = os.path.isabs(root)
    except TypeError:
        absolute = False
    if not absolute:
        # The published worker prefix and the tombstones are path strings; a
        # relative root would make them depend on the process cwd.  Refuse it
        # (the backend is disabled, the scheduler verifier misses everything).
        raise RuntimeError(f"root_dir must be an absolute path (got {root!r})")
    if not os.path.isdir(root):
        raise RuntimeError(f"root_dir {root!r} does not exist (never created)")
    try:
        sent = read_sentinel(root)
    except Exception as e:
        raise RuntimeError(f"sentinel missing/invalid in {root!r}: {e}") from None
    if not vol:
        raise RuntimeError("no expected volume id configured (nvmekv_expect_volume_id)")
    if sent.get("volume_id") != vol:
        raise RuntimeError("sentinel volume id mismatch (wrong filesystem?)")
    verified = False
    want_uuid = sent.get("fs_uuid")
    if want_uuid:
        actual = get_fs_uuid(root)
        if actual is None:
            log.warning("nvmekv: cannot determine fs UUID, relying on sentinel volume id only")
        elif actual != want_uuid:
            raise RuntimeError(f"fs UUID mismatch: {actual} != {want_uuid}")
        else:
            verified = True
    ns = sent.get("ns") or {}
    wfp = wfp or ns.get("weights_fp")
    img = img or ns.get("image_id")
    if require_ns and (not wfp or not img):
        raise RuntimeError("weights fingerprint / image id not configured")
    return namespace_fingerprint(vol, wfp or "", img or "", extra), verified, MountGuard(root, vol)


# ----------------------------------------------------- scheduler-side check
class LookupVerifier:
    """Read-only header-level verification for the SCHEDULER process, so that
    a lookup only reports a hit for a file a worker would accept (namespace,
    block hash, group, size, trusted epoch, healthy backend).  The payload
    checksum is not read here (too expensive); a bad payload still fails the
    load, is unlinked, and is a miss from then on.

    Never raises; any problem is a miss.  `healthy()` is False when the mount
    guard fails, the verifier is disabled, or any LIVE worker epoch published
    a `.disabled` marker (circuit breaker open).  Layout prefixes are only used
    when every LOCKED epoch published a valid record (see LayoutResolver).

    One deadline per lookup: callers that combine health, layout and block
    probes pass the same absolute `deadline` to every step, so the total time
    is bounded by `lookup_timeout` instead of one timeout per step.  Health
    and layout refreshes run on their own single daemon thread (`_aux_pool`),
    separate from the probe pool, so they never wait behind a queue of block
    probes.  A future that outlives the deadline makes the verifier "wedged":
    every lookup is a fast MISS until it returns (fail closed, self-healing)."""

    def __init__(self, root_dir: str, *, expect_volume_id, weights_fp, image_id,
                 extra_ns: str = "", require_ns_fields: bool = True, logger=None,
                 lookup_timeout: float = 2.0, io_threads: int = 4,
                 layout_recheck_s: float = 2.0,
                 scan_interval_s: float = 0.25):
        self.log = logger or logging.getLogger("nvmekv")
        self.root = root_dir
        self.disabled_reason: str | None = None
        self.epochs: EpochView | None = None
        self._layouts: LayoutResolver | None = None
        self._epochs_lock = threading.Lock()
        self._layouts_lock = threading.Lock()
        self._layout_recheck_s = float(layout_recheck_s)
        self._scan_interval_s = max(0.0, float(scan_interval_s))
        self.ns_fp = 0
        self._health_at = 0.0
        self._health = False
        # All file-system access of the verifier runs on daemon threads with a
        # deadline: a wedged open()/pread() (stalled NVMe, odd file) makes
        # lookups MISS; it never blocks the scheduler thread or the lookup
        # thread beyond `lookup_timeout`, and while a probe is still wedged
        # every lookup is a fast MISS (fail closed, self-heals when it returns).
        self.lookup_timeout = float(lookup_timeout)
        self._pool = _DaemonPool(max(1, int(io_threads)), "nvmekv-lookup")
        self._aux_pool = _DaemonPool(1, "nvmekv-lookup-aux")
        self._stuck: set[Future] = set()
        self._stuck_lock = threading.Lock()
        try:
            self.ns_fp, _, self.guard = resolve_namespace(
                root_dir, expect_volume_id, weights_fp, image_id, extra_ns,
                require_ns_fields, self.log)
        except Exception as e:
            self.disabled_reason = f"{type(e).__name__}: {e}"
            self.log.error("nvmekv: lookup verifier DISABLED (all lookups miss): %s",
                           self.disabled_reason)

    @classmethod
    def from_config(cls, root_dir: str, cfg: Mapping, env=None, **kw):
        env = os.environ if env is None else env

        def g(key, envkey, default=None):
            v = cfg.get(key)
            if v in (None, ""):
                v = env.get(envkey)
            return default if v in (None, "") else v
        kw.setdefault("scan_interval_s",
                      float(cfg.get("nvmekv_scan_interval_s", 0.25)))
        return cls(root_dir,
                   expect_volume_id=g("nvmekv_expect_volume_id", "NVMEKV_VOLUME_ID"),
                   weights_fp=g("nvmekv_weights_fp", "NVMEKV_WEIGHTS_FP"),
                   image_id=g("nvmekv_image_id", "NVMEKV_IMAGE_ID"),
                   extra_ns=str(g("nvmekv_extra_ns", "NVMEKV_EXTRA_NS", "")),
                   lookup_timeout=float(cfg.get("nvmekv_lookup_timeout_s", 2.0)), **kw)

    def _epochs(self) -> EpochView | None:
        # Only called from the daemon pool (health scan, layout refresh and
        # probes): constructing/scanning the view touches the file system.
        with self._epochs_lock:
            if self.epochs is None:
                d = os.path.join(self.root, STATE_DIR, EPOCH_SUBDIR)
                if not os.path.isdir(d):
                    return None
                self.epochs = EpochView(d, own=None, mark=False,
                                        scan_interval=self._scan_interval_s,
                                        logger=self.log)
            return self.epochs

    def _layout_refresh(self) -> tuple[str, ...]:
        """(pool thread) create/reuse the resolver and return its prefixes."""
        ev = self._epochs()
        if ev is None:
            return ()
        with self._layouts_lock:
            r = self._layouts
            if r is None or r.epoch_view is not ev:
                r = LayoutResolver(self.root, ev, recheck_s=self._layout_recheck_s,
                                   logger=self.log,
                                   scan_interval_s=self._scan_interval_s)
                self._layouts = r
        return r.prefixes()

    def layout_prefixes(self, deadline: float | None = None) -> tuple[str, ...]:
        """Path prefixes published by live workers (never raises).

        The complete refresh (listdir/open/scan/lstat) runs on the dedicated
        auxiliary daemon thread under the caller's deadline: a stalled layout
        read can not block the scheduler thread or wait behind block probes.
        A refresh that misses the deadline is treated as wedged: this returns
        () and every lookup is a MISS until it returns (fail closed)."""
        try:
            if self._wedged():
                return ()
            done, prefs = self._wait(self._aux_pool.submit(self._layout_refresh),
                                     self._deadline(deadline))
            if not done or not prefs:
                return ()
            return tuple(prefs)
        except Exception:
            return ()

    # -- bounded file-system access
    def _deadline(self, deadline: float | None) -> float:
        """One absolute deadline for a whole lookup (default: full timeout)."""
        return time.monotonic() + self.lookup_timeout if deadline is None else deadline

    def _wedged(self) -> bool:
        with self._stuck_lock:
            return bool(self._stuck)

    def _mark_stuck(self, fut: Future) -> None:
        with self._stuck_lock:
            first = not self._stuck
            self._stuck.add(fut)
        if first:
            self.log.error("nvmekv: a lookup probe / layout refresh is wedged (> %.1fs); "
                           "all lookups MISS until it returns", self.lookup_timeout)
        fut.add_done_callback(self._unstick)

    def _unstick(self, fut: Future) -> None:
        with self._stuck_lock:
            self._stuck.discard(fut)
            if not self._stuck:
                self._health_at = 0.0

    def _wait(self, fut: Future, deadline: float):
        """(finished, value); a probe that misses the deadline is abandoned
        (never started: cancelled, running: tracked as wedged)."""
        try:
            return True, fut.result(timeout=max(0.0, deadline - time.monotonic()))
        except _FutTimeout:
            if not fut.cancel():
                self._mark_stuck(fut)
            return False, None
        except Exception:
            return True, None

    def _refresh_health(self) -> bool:
        ok = self.guard.ok()
        if not ok:
            self.disabled_reason = f"mount guard: {self.guard.reason}"  # fail closed, permanently
            self.log.error("nvmekv: lookup verifier DISABLED: %s", self.disabled_reason)
            return False
        ev = self._epochs()
        if ev is not None:
            ev.scan()
            return not ev.any_alive_disabled()
        return True

    def healthy(self, deadline: float | None = None) -> bool:
        if self.disabled_reason is not None:
            return False
        now = time.monotonic()
        if now - self._health_at < 0.25:
            return self._health
        self._health_at = now
        if self._wedged():
            self._health = False
            return False
        done, ok = self._wait(self._aux_pool.submit(self._refresh_health),
                              self._deadline(deadline))
        self._health = bool(done and ok)
        return self._health

    def _probe(self, file_path: str) -> bool:
        ev = self._epochs()
        return ev is not None and probe_block(file_path, self.ns_fp, ev.state, self.root)

    def check_paths(self, paths, deadline: float | None = None) -> list[bool]:
        """Verify several block files in parallel under ONE deadline.

        `deadline` is absolute (monotonic).  The health refresh and all
        probes share it, so a caller that also refreshed the layout can budget
        the whole lookup against one `lookup_timeout`."""
        paths = list(paths)
        out = [False] * len(paths)
        try:
            if not paths:
                return out
            dl = self._deadline(deadline)
            if not self.healthy(dl) or self._wedged():
                return out
            futs = [self._pool.submit(self._probe, p) for p in paths]
            for i, f in enumerate(futs):
                done, v = self._wait(f, dl)
                out[i] = bool(done and v)
        except Exception:
            return [False] * len(paths)
        return out

    def check_path(self, file_path: str, deadline: float | None = None) -> bool:
        return self.check_paths([file_path], deadline=deadline)[0]


# ------------------------------------------------------------ staging pool
class StagingPool:
    """Fixed number of fixed-size staging buffers, allocated once at init (for
    pinned memory: never at serve time).  Bounded by construction:
    slots * slot_bytes.  An op that needs more than slot_bytes is refused, an op
    that finds no free slot within `timeout` fails (and counts toward the
    breaker), nothing ever grows."""

    def __init__(self, factory, slots: int, slot_bytes: int):
        self.slots, self.slot_bytes = slots, slot_bytes
        self._q: queue.Queue = queue.Queue()
        for _ in range(slots):
            self._q.put(factory(slot_bytes))

    @property
    def total_bytes(self) -> int:
        return self.slots * self.slot_bytes

    @contextlib.contextmanager
    def acquire(self, n: int, timeout: float):
        if n > self.slot_bytes:
            raise KVFileError(f"block file of {n} bytes exceeds staging slot of {self.slot_bytes}")
        try:
            buf = self._q.get(timeout=timeout)
        except queue.Empty:
            raise KVFileError("staging pool exhausted") from None
        try:
            yield memoryview(buf)[:n]
        finally:
            self._q.put(buf)


# ------------------------------------------------------------------- store
class SafeBlockStore:
    """Verified, atomic, fail-closed block file store.

    Never raises from __init__; check `.enabled` / `.disabled_reason`."""

    def __init__(self, root_dir: str, *, expect_volume_id: str | None,
                 weights_fp: str | None, image_id: str | None,
                 extra_ns: str = "", op_timeout: float = 20.0,
                 breaker_max: int = 5, breaker_window: float = 60.0,
                 dir_fsync: str = "each", dir_fsync_interval: float = 0.5,
                 use_epochs: bool = True, staging_factory=None, logger=None,
                 require_ns_fields: bool = True, algo: int | None = None,
                 staging_bytes: int | None = None, staging_slots: int = 16,
                 copy_stall_s: float | None = None, stall_action: str = "hold",
                 scan_interval_s: float = 0.25, file_fsync: bool = True,
                 enospc_policy: str = "breaker", single_read: bool = False,
                 touch_on_hit_s: float = 0.0):
        self.log = logger or logging.getLogger("nvmekv")
        self.root = root_dir
        self.op_timeout = op_timeout
        # file_fsync=False: no fsync per block file.  Durability for the
        # clean-epoch promise is restored by ONE syncfs() of the tier file
        # system in clean_shutdown() before `.clean` is written (an unclean
        # epoch is never trusted anyway, so per-file fsync buys no
        # crash-recovery hits).  A failed syncfs taints the epoch.
        self.file_fsync = bool(file_fsync)
        self._unsynced = False
        # enospc_policy="skip": a full file system fails the store (counted as
        # write_enospc) WITHOUT counting toward the circuit breaker, so loads
        # keep working while the janitor frees space.  "breaker" (default,
        # historic): ENOSPC is an I/O error like any other.
        self.enospc_policy = str(enospc_policy)
        self._enospc_logged_at = 0.0
        # single_read=True: one pread of header+payload per load instead of
        # two (saves one device round trip per cold block).
        self.single_read = bool(single_read)
        # touch_on_hit_s > 0: after a verified load, bump the file mtime when it
        # is older than this, so the janitor's oldest-mtime-first capacity
        # eviction approximates LRU (the tier is mounted noatime).
        self.touch_on_hit_s = float(touch_on_hit_s or 0.0)
        self._scan_interval_s = max(0.0, float(scan_interval_s))
        # a device->destination delivery that runs longer than this is a STALL
        # (see TimedCompletion); 'abort' additionally kills the process, since a
        # destination that cannot be released is unrecoverable for this engine.
        self.copy_stall_s = op_timeout if copy_stall_s is None else float(copy_stall_s)
        self.stall_action = stall_action
        self._abort = lambda: os._exit(70)
        self._bad_local: set[tuple] = set()  # payload-bad files this process could neither unlink nor tombstone
        self.breaker = CircuitBreaker(breaker_max, breaker_window, logger=self.log,
                                      on_open=self._on_breaker_open)
        self.algo = algo or default_algo()
        self._staging_factory = staging_factory or (lambda n: bytearray(n))
        self.pool: StagingPool | None = None
        self.dir_fsync = dir_fsync
        self._dir_interval = dir_fsync_interval
        self._dirty: set[str] = set()
        self._dirty_lock = threading.Lock()
        self._last_dir_flush = time.monotonic()
        self.stats: dict[str, int] = {k: 0 for k in (
            "written", "write_skipped_existing", "write_skipped_partial",
            "read_ok", "read_missing", "corrupt", "io_error", "timeouts",
            "copy_error", "write_enospc", "unsupported_algo", "touched")}
        self._stat_lock = threading.Lock()
        self.epoch: EpochRegistry | None = None
        self.guard: MountGuard | None = None
        self.ns_fp = 0
        self.tainted = False
        self.disabled_reason: str | None = None
        self.fs_uuid_verified = False
        try:
            self._init(expect_volume_id, weights_fp, image_id, extra_ns,
                       use_epochs, require_ns_fields, staging_bytes, staging_slots)
        except Exception as e:  # fail closed, never raise into the engine
            self._disable(f"init failed: {type(e).__name__}: {e}")

    # -- init helpers
    def _disable(self, why: str, publish: bool = True):
        """Permanently disable this backend.  Unless the cause is the mount
        itself, also PUBLISH it (.disabled + .bad epoch markers) so that the
        scheduler's lookups stop reporting hits for files this worker will not
        load (every such hit would be a guaranteed failed load)."""
        if self.disabled_reason is None:
            self.disabled_reason = why
            self.log.error("nvmekv: backend DISABLED: %s", why)
            if publish:
                self._publish_disabled()

    def _publish_disabled(self):
        ep = self.epoch
        if ep is None:
            return
        try:
            if self.guard is not None and not self.guard.ok():
                return  # never write markers to a wrong filesystem
            ep.mark_self_disabled()  # first: schedulers must see it as soon as ...
            ep.mark_self_bad()       # ... the files of this run stop being trusted
        except Exception as e:
            self.log.warning("nvmekv: cannot publish disabled state: %s", e)

    def on_copy_stall(self, label: str = ""):
        """A device copy outlived its stall limit (see TimedCompletion)."""
        self._disable(f"device copy stalled: {label}")
        self._taint(f"device copy stalled: {label}")
        if self.stall_action == "abort":
            self.log.critical("nvmekv: stall_action=abort: terminating the process")
            self._abort()

    def _init(self, vol, wfp, img, extra, use_epochs, require_ns, sbytes, sslots):
        try:
            self.ns_fp, self.fs_uuid_verified, self.guard = resolve_namespace(
                self.root, vol, wfp, img, extra, require_ns, self.log)
        except Exception as e:
            return self._disable(str(e))
        if use_epochs:
            self.epoch = EpochRegistry(self.root, self.log,
                                       scan_interval=self._scan_interval_s)
        if sbytes:
            self.pool = StagingPool(self._staging_factory, max(1, int(sslots)), int(sbytes))

    def _on_breaker_open(self, reason: str):
        """Breaker opened: publish it so peers / the scheduler stop trusting
        and stop using this epoch (only if the mount is still the right one)."""
        if self.epoch is not None and self._mount_ok():
            self._publish_disabled()

    @classmethod
    def from_config(cls, root_dir: str, cfg: Mapping, env=None, **kw):
        env = os.environ if env is None else env

        def g(key, envkey, default=None):
            v = cfg.get(key)
            if v in (None, ""):
                v = env.get(envkey)
            return default if v in (None, "") else v
        return cls(
            root_dir,
            expect_volume_id=g("nvmekv_expect_volume_id", "NVMEKV_VOLUME_ID"),
            weights_fp=g("nvmekv_weights_fp", "NVMEKV_WEIGHTS_FP"),
            image_id=g("nvmekv_image_id", "NVMEKV_IMAGE_ID"),
            extra_ns=str(g("nvmekv_extra_ns", "NVMEKV_EXTRA_NS", "")),
            op_timeout=float(cfg.get("nvmekv_op_timeout_s", 20.0)),
            breaker_max=int(cfg.get("nvmekv_breaker_max", 5)),
            breaker_window=float(cfg.get("nvmekv_breaker_window_s", 60.0)),
            dir_fsync=str(cfg.get("nvmekv_dir_fsync", "each")),
            copy_stall_s=(float(cfg["nvmekv_copy_stall_s"])
                          if cfg.get("nvmekv_copy_stall_s") not in (None, "") else None),
            stall_action=str(cfg.get("nvmekv_stall_action", "hold")),
            scan_interval_s=float(cfg.get("nvmekv_scan_interval_s", 0.25)),
            dir_fsync_interval=float(cfg.get("nvmekv_dir_fsync_interval_s", 0.5)),
            algo=kw.pop("algo", None) or resolve_algo(cfg.get("nvmekv_checksum", "default")),
            file_fsync=_cfg_bool(cfg.get("nvmekv_file_fsync", True)),
            enospc_policy=str(cfg.get("nvmekv_enospc", "breaker")),
            single_read=_cfg_bool(cfg.get("nvmekv_single_read", False)),
            touch_on_hit_s=float(cfg.get("nvmekv_touch_on_hit_s", 0) or 0),
            **kw)

    # -- state
    @property
    def enabled(self) -> bool:
        return self.disabled_reason is None and not self.breaker.is_open

    def _mount_ok(self) -> bool:
        """Re-checked before every write/read: sentinel + device identity."""
        if self.guard is None:
            return True
        if self.guard.ok():
            return True
        self._disable(f"mount guard: {self.guard.reason}", publish=False)  # permanent, logged once
        return False

    def _count(self, k, n=1):
        with self._stat_lock:
            self.stats[k] += n

    @contextlib.contextmanager
    def _stage(self, n: int):
        if self.pool is None:
            yield memoryview(self._staging_factory(n))[:n]
            return
        with self.pool.acquire(n, self.op_timeout) as v:
            yield v

    def _epoch_state(self, eid: int) -> int:
        return 1 if self.epoch is None else self.epoch.state(eid)

    def _taint(self, why: str):
        if not self.tainted:
            self.tainted = True
            self.log.error("nvmekv: epoch tainted (%s): no more writes, files of "
                           "this run will be ignored after restart", why)
            if self.epoch is not None and self._mount_ok():
                self.epoch.mark_self_bad()

    def _device_copy(self, fn, i, view, what: str):
        """Run a device<->host copy callback; non-I/O failures (CUDA, missing
        library, ...) count toward the breaker and become KVFileError."""
        try:
            fn(i, view)
        except KVFileError:
            raise
        except Exception as e:
            self._count("copy_error")
            self.breaker.record("copy", f"{what} {type(e).__name__}")
            raise KVFileError(f"device copy failed ({what}): {type(e).__name__}: {e}") from e

    # -- header-only check (also usable by a custom lookup manager)
    def check_header(self, file_path: str) -> bool:
        if self.disabled_reason is not None or not self._mount_ok():
            return False
        return probe_block(file_path, self.ns_fp, self._epoch_state, self.root,
                           self._bad_local)

    # -- write
    @staticmethod
    def _coverage(ops: Sequence[tuple[int, int]]) -> int | None:
        pos = 0
        for off, sz in sorted(ops):
            if sz <= 0 or off != pos:
                return None
            pos += sz
        return pos or None

    def write_file(self, file_path: str, ops: Sequence[tuple[int, int]],
                   copy_in: Callable[[int, memoryview], None],
                   strict: bool = False) -> bool:
        """Write one block file.  ops = [(payload_offset, size)], copy_in(i, view)
        must fill the view with the bytes of op i.  Returns True if written or
        already valid.  Not written (disabled / tainted / bad mount / incomplete
        coverage): returns False, or with strict=True raises KVFileError so the
        caller reports a FAILED store (never "success" for a file that is not there).
        Raises KVFileError/OSError on failure (tmp file cleaned up)."""
        def skip(why: str, cls=KVFileError):
            if strict:
                raise cls(f"not stored: {why}")
            return False
        if not self.enabled or self.tainted:
            return skip(self.disabled_reason or ("epoch tainted" if self.tainted
                                                 else "circuit breaker open"), DisabledError)
        if self.epoch is not None and self.epoch.closed:  # clean/abandoned: nothing may be written any more
            return skip("epoch closed (shutdown)", DisabledError)
        if not self._mount_ok():
            return skip(self.disabled_reason or "mount guard", DisabledError)
        bh, grp = parse_path(file_path)
        plen = self._coverage(ops)
        if plen is None:
            self._count("write_skipped_partial")
            return skip("incomplete payload coverage")
        if self.check_header(file_path):
            self._count("write_skipped_existing")
            return True
        if os.path.lexists(file_path):  # existing but bad: replace
            self._unlink(file_path)
        tmp = f"{file_path}_{uuid.uuid4().hex}.tmp"
        fd = None
        try:
            with self._stage(HDR_SIZE + plen) as buf:
                payload = buf[HDR_SIZE:]
                for i, (off, sz) in enumerate(ops):
                    self._device_copy(copy_in, i, payload[off:off + sz], "d2h")
                eid = self.epoch.id if self.epoch else 0
                buf[:HDR_SIZE] = pack_header(self.ns_fp, bh, grp, plen, eid,
                                             checksum64(payload, self.algo), self.algo)
                if not self._mount_ok():  # re-check right before touching the fs
                    raise DisabledError(self.disabled_reason or "mount guard")
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o644)
                pos, total = 0, HDR_SIZE + plen
                while pos < total:
                    n = os.write(fd, buf[pos:total])
                    if n <= 0:
                        raise OSError(errno.EIO, "zero write")
                    pos += n
            if self.file_fsync:
                try:
                    os.fsync(fd)
                except OSError:
                    self._taint("fsync failed")
                    raise
            else:
                self._unsynced = True  # syncfs() before `.clean` (clean_shutdown)
            os.close(fd)
            fd = None
            if not self._mount_ok():  # mount may have dropped during the write
                raise DisabledError(self.disabled_reason or "mount guard")
            try:
                os.replace(tmp, file_path)
            except FileExistsError:
                os.unlink(tmp)
            self._note_dir(os.path.dirname(file_path))
            self._count("written")
            return True
        except BaseException as e:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            except OSError as ce:
                self.log.warning("nvmekv: cannot remove tmp %s: %s", tmp, ce)
            if isinstance(e, OSError):
                if (e.errno in (errno.ENOSPC, errno.EDQUOT)
                        and self.enospc_policy == "skip"):
                    self._count("write_enospc")
                    now = time.monotonic()
                    if now - self._enospc_logged_at > 60.0:
                        self._enospc_logged_at = now
                        self.log.warning("nvmekv: tier file system full (%s); stores are "
                                         "skipped, loads continue (run the janitor)", e)
                else:
                    self._count("io_error")
                    self.breaker.record("write", f"{type(e).__name__} {e.errno}")
            raise

    def _note_dir(self, d: str):
        if self.dir_fsync == "none":
            self._unsynced = True  # dir entries: one syncfs() before `.clean`
            return
        if self.dir_fsync == "each":
            try:
                fsync_dir(d)
            except OSError:
                self._taint("dir fsync failed")
                raise
            return
        with self._dirty_lock:
            self._dirty.add(d)
        if time.monotonic() - self._last_dir_flush > self._dir_interval:
            self.flush_dirs()

    def flush_dirs(self):
        with self._dirty_lock:
            dirs, self._dirty = self._dirty, set()
            self._last_dir_flush = time.monotonic()
        for d in dirs:
            try:
                fsync_dir(d)
            except FileNotFoundError:
                pass
            except OSError:
                self._taint("dir fsync failed")

    # -- read
    def _local_key(self, path: str, st) -> tuple:
        return (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

    def _unlink(self, path: str, ino: int | None = None) -> bool:
        """Best-effort removal.  True = the path is gone (or was replaced)."""
        try:
            if ino is not None and os.stat(path).st_ino != ino:
                return True  # replaced by a fresh file meanwhile
            os.unlink(path)
            return True
        except FileNotFoundError:
            return True
        except OSError as e:
            self.log.warning("nvmekv: cannot unlink %s: %s", path, e)
            return False

    def _quarantine(self, path: str, st) -> None:
        """A file proved untrustworthy: remove it.  If it cannot be removed
        (EROFS/EPERM/immutable/foreign uid ...) it would stay a lookup hit and
        every request touching it would pay a failed load, so tombstone this
        exact file instance (dev, ino, size, mtime) in the state dir, where the
        scheduler's verifier and all workers see it, and count the failure
        toward the breaker (a store that cannot clean up after itself is sick)."""
        if st is None:
            try:
                st = os.lstat(path)
            except OSError:
                return  # gone
        if self._unlink(path, st.st_ino):
            return
        self.breaker.record("unlink", os.path.basename(path))
        if not write_tomb(self.root, path, st):
            self._bad_local.add(self._local_key(path, st))
            self.log.error("nvmekv: cannot unlink or tombstone %s: it stays a lookup hit "
                           "for the scheduler (this worker will refuse it)", path)

    def read_file(self, file_path: str, ops: Sequence[tuple[int, int]],
                  copy_out: Callable[[int, memoryview], None]) -> None:
        """Verify the whole file, then deliver op i via copy_out(i, view).
        Nothing is delivered unless header and payload checksum are valid.
        Once delivery starts (commit point) the op can no longer be reported
        as expired.  Raises KVFileError subclasses on any problem."""
        if self.disabled_reason is not None:
            raise DisabledError(self.disabled_reason)
        if self.breaker.is_open:
            raise DisabledError("circuit breaker open")
        if not self._mount_ok():
            raise DisabledError(self.disabled_reason or "mount guard")
        bh, grp = parse_path(file_path)
        with self._stage_for_read(file_path) as stage:
            st = None
            known_bad = False
            try:
                try:
                    fd, st = open_block_ro(file_path)
                except FileNotFoundError:
                    self._count("read_missing")
                    raise MissingFileError(file_path) from None
                try:
                    whole = None
                    if self.single_read and self._single_read_ok(st.st_size):
                        # Known-bad state needs only (path, stat): decide it
                        # BEFORE reading anything, as the two-read path does.
                        ts = tomb_state(self.root, file_path, st)
                        if ts < 0:
                            raise MissingFileError(f"{file_path}: tombstone state unknown")
                        if ts > 0 or self._local_key(file_path, st) in self._bad_local:
                            known_bad = True
                            raise CorruptFileError("known payload-bad file (could not be unlinked)")
                        whole = stage(st.st_size)
                        pos = 0
                        while pos < st.st_size:
                            n = os.preadv(fd, [whole[pos:st.st_size]], pos)
                            if n <= 0:
                                raise CorruptFileError("unexpected EOF")
                            pos += n
                        raw = bytes(whole[:HDR_SIZE])
                    else:
                        raw = os.pread(fd, HDR_SIZE, 0)
                    h = parse_header(raw)
                    if h["ns"] != self.ns_fp:
                        raise CorruptFileError("foreign namespace fingerprint")
                    if h["bhash"] != bh:
                        raise CorruptFileError("block hash mismatch")
                    if h["group"] != grp:
                        raise CorruptFileError("group id mismatch")
                    es = self._epoch_state(h["epoch"])  # re-tests taint markers + peer liveness every time
                    if es < 0:
                        raise CorruptFileError("epoch of an unclean shutdown")
                    if es == 0:  # unknown epoch: miss, but do NOT delete (may be a fresh peer)
                        raise MissingFileError(f"{file_path}: epoch unknown")
                    plen = h["plen"]
                    if st.st_size != HDR_SIZE + plen:
                        raise CorruptFileError("size mismatch (truncated/extended)")
                    ts = tomb_state(self.root, file_path, st)
                    if ts < 0:
                        raise MissingFileError(f"{file_path}: tombstone state unknown")
                    if ts > 0 or self._local_key(file_path, st) in self._bad_local:
                        known_bad = True
                        raise CorruptFileError("known payload-bad file (could not be unlinked)")
                    for off, sz in ops:
                        if off < 0 or sz <= 0 or off + sz > plen:
                            raise CorruptFileError("op outside payload")
                    if whole is not None:
                        buf = whole[HDR_SIZE:HDR_SIZE + plen]
                    else:
                        buf = stage(plen)
                        pos = 0
                        while pos < plen:
                            n = os.preadv(fd, [buf[pos:plen]], HDR_SIZE + pos)
                            if n <= 0:
                                raise CorruptFileError("unexpected EOF")
                            pos += n
                finally:
                    os.close(fd)
                try:
                    ck = checksum64(buf, h["algo"])
                except UnsupportedAlgoError:
                    self._count("unsupported_algo")
                    raise
                if ck != h["pck"]:
                    raise CorruptFileError("payload checksum")
                # The writer's epoch may have been tainted / died unclean while the payload
                # was read: re-test right before the commit point (trust is revoked at once).
                es = self._epoch_state(h["epoch"])
                if es < 0:
                    raise CorruptFileError("epoch of an unclean shutdown (during read)")
                if es == 0:
                    raise MissingFileError(f"{file_path}: epoch unknown (during read)")
            except CorruptFileError as e:
                self._count("corrupt")
                if not known_bad:
                    self._quarantine(file_path, st)
                raise CorruptFileError(f"{file_path}: {e}") from None
            except OSError as e:
                self._count("io_error")
                self.breaker.record("read", f"{type(e).__name__} {e.errno}")
                raise KVFileError(f"{file_path}: {e}") from e
            _commit_delivery()  # from here on this op can no longer expire
            for i, (off, sz) in enumerate(ops):
                self._device_copy(copy_out, i, buf[off:off + sz], "h2d")
            self._count("read_ok")
        if self.touch_on_hit_s > 0 and st is not None:
            try:
                if time.time() - st.st_mtime > self.touch_on_hit_s:
                    os.utime(file_path)  # janitor LRU hint only; best effort
                    self._count("touched")
            except OSError:
                pass

    def _single_read_ok(self, size: int) -> bool:
        if size <= HDR_SIZE:
            return False
        if self.pool is not None:
            return size <= self.pool.slot_bytes
        return size <= (64 << 20)

    @contextlib.contextmanager
    def _stage_for_read(self, file_path: str):
        """Yields stage(n) -> buffer; the buffer is released when the with exits.
        (The size is only known after the header was read.)"""
        cm = None

        def stage(n: int):
            nonlocal cm
            cm = self._stage(n)
            return cm.__enter__()
        try:
            yield stage
        finally:
            if cm is not None:
                cm.__exit__(None, None, None)

    # -- shutdown
    def clean_shutdown(self):
        """Declare this epoch clean.  Call only after all I/O has drained."""
        try:
            self.flush_dirs()
            if self._unsynced and not self.tainted and self._mount_ok():
                # file_fsync=False: make every block durable before `.clean`
                try:
                    syncfs(self.root)
                    self._unsynced = False
                except OSError as e:
                    self._taint(f"syncfs failed: {e}")
            if self.breaker.timeouts and not self.tainted:
                self._taint("I/O timeouts occurred (hung writes possible)")
            if self.epoch is not None:
                if not self._mount_ok():
                    self.epoch.abandon()  # never write markers to a wrong filesystem
                    return
                if self.tainted:
                    self.epoch.mark_self_bad()
                self.epoch.clean_shutdown()
        except OSError as e:
            self.log.warning("nvmekv: clean shutdown marker failed: %s", e)
