#!/usr/bin/env python3
"""T1: C row reader vs numpy reference on synthetic shards (no GPU; Linux; numpy + built .so).

usage: test_rowstore.py [--quick] [--dir DIR] [--keep]
  ERS_LIB=<path to _dsv41_engram_rowstore.so> overrides the library lookup (see ers_ctypes.py).
Checks: single-shard stores per (layer, rank) incl. boundaries/-1/out-of-range/duplicates for many T;
mode matrix NOWAIT x SCALES x threads x INLINE_ROWS; valid<part; multi-segment with file_row_off != 0;
cold path after DONTNEED; two stores in two threads; open errors; I/O errors -> zero rows + ers_error
(no abort), and SIGABRT only with FLAG_ABORT_ON_IO_ERROR."""
import argparse
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ers_ctypes as E  # noqa: E402
import make_synth_shards as M  # noqa: E402

RB, SB = M.DIM, M.DIM // M.BLOCK
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg, flush=True)
    return cond


def ids_for(rng, lo, hi, T, valid):
    ids = rng.integers(lo, hi, size=(T, valid), dtype=np.int64)
    specials = [lo, hi - 1, -1, hi, lo - 1, lo, lo]  # boundaries, padding, out of range, duplicates
    flat = ids.reshape(-1)
    for k, v in enumerate(specials[: flat.size]):
        flat[(k * 7919) % flat.size] = v
    if flat.size > 8:
        flat[-1] = flat[0]  # duplicate row in one lookup
    return flat.reshape(T, valid).astype(np.int32)


def store_for(root, lmeta, shard_ids, part, valid, vs, ve, **kw):
    segs = []
    for sid in shard_ids:
        sh = lmeta["shards"][sid]
        a, b = max(sh["vocab_start"], vs), min(sh["vocab_end"], ve)
        if a < b:
            segs.append((root / sh["weight_file"], root / sh["scale_file"], a, b, a - sh["vocab_start"]))
    return E.Store(RB, SB, valid, part, vs, ve, segs, **kw), segs


def compare(st, segs, ids, part, valid, vs, ve, label, host=False):
    w, s = (st.lookup_host if host else st.lookup)(ids)
    We, Se = E.expected(ids, part, valid, vs, ve, segs, RB, SB)
    ok = np.array_equal(w, We) and np.array_equal(s, Se)
    if not ok:
        bad = np.nonzero((w != We).any(1) | (s != Se).any(1))[0]
        check(False, f"{label}: {bad.size} rows differ, first {bad[:8].tolist()}")
    return ok


def t_single(root, man, Ts, rng):
    print("[2] single-shard stores per (layer, rank)")
    for lid, lm in man["layers"].items():
        for sid, sh in enumerate(lm["shards"]):
            part = valid = 2
            st, segs = store_for(root, lm, [sid], part, valid, sh["vocab_start"], sh["vocab_end"])
            for T in Ts:
                compare(st, segs, ids_for(rng, sh["vocab_start"], sh["vocab_end"], T, valid), part, valid,
                        sh["vocab_start"], sh["vocab_end"], f"layer {lid} shard {sid} T={T}")
            compare(st, segs, ids_for(rng, sh["vocab_start"], sh["vocab_end"], 6, valid), part, valid,
                    sh["vocab_start"], sh["vocab_end"], f"layer {lid} shard {sid} host entry", host=True)
            st.close()


def t_matrix(root, man, Ts, rng, quick):
    print("[3] mode matrix NOWAIT x SCALES x threads x INLINE_ROWS")
    lm = man["layers"]["14"]
    sh = lm["shards"][1]
    vs, ve = sh["vocab_start"], sh["vocab_end"]
    for nowait, scales, threads, inl in itertools.product((0, 1), ("mmap", "ram", "pread"), (1, 8),
                                                          ("0", "1000000000")):
        os.environ["VLLM_DSV41_ENGRAM_HOSTFUNC_INLINE_ROWS"] = inl
        flags = E.FLAG_FADV_RANDOM | E.SCALE_FLAGS[scales] | (E.FLAG_NOWAIT | E.FLAG_LOCK_SCALES if nowait else 0)
        st, segs = store_for(root, lm, [1], 2, 2, vs, ve, nthreads=threads, flags=flags)
        for T in (Ts if not quick else (1, 6, 96, 1000)):
            compare(st, segs, ids_for(rng, vs, ve, T, 2), 2, 2, vs, ve,
                    f"matrix nowait={nowait} scales={scales} threads={threads} inline={inl} T={T}")
        stt = st.stats()
        if inl == "0":
            check(stt["pool_calls"] > 0, f"matrix {scales}/{threads}: pool path not used {stt}")
        else:
            check(stt["pool_calls"] == 0 and stt["inline_calls"] > 0, f"matrix {scales}: inline path not used {stt}")
        st.close()
    os.environ.pop("VLLM_DSV41_ENGRAM_HOSTFUNC_INLINE_ROWS", None)
    # ZERO diagnostic flag
    st, segs = store_for(root, lm, [1], 2, 2, vs, ve, flags=E.FLAG_ZERO | E.FLAG_SCALES_MMAP)
    w, s = st.lookup(ids_for(rng, vs, ve, 24, 2))
    check(not w.any() and not s.any(), "ZERO flag returned non-zero bytes")
    st.close()


def t_valid_lt_part(tmp, rng):
    print("[4] valid < part (7 heads, part=2: last rank valid=1)")
    root = tmp / "v7"
    root.mkdir()
    hs = M.head_sizes_for(3, 7)
    lm = M.write_layer(root, 3, hs, [2, 2, 2, 1], rng)
    sh = lm["shards"][3]
    st, segs = store_for(root, lm, [3], 2, 1, sh["vocab_start"], sh["vocab_end"])
    for T in (1, 5, 64, 777):
        ids = ids_for(rng, sh["vocab_start"], sh["vocab_end"], T, 1)
        if compare(st, segs, ids, 2, 1, sh["vocab_start"], sh["vocab_end"], f"valid<part T={T}"):
            w, s = st.lookup(ids)
            check(not w[1::2].any() and not s[1::2].any(), "padding head not zero")
    st.close()


def t_multi(tmp, rng):
    print("[5] multi-segment rank range across 3 shard files, file_row_off != 0")
    root = tmp / "multi"
    root.mkdir()
    hs = M.head_sizes_for(5, 8)
    lm = M.write_layer(root, 5, hs, [2, 2, 2, 2], rng)
    vs, ve = sum(hs[:1]), sum(hs[:5])  # heads [1,5) -> shards 0 (partial), 1, 2 (partial)
    st, segs = store_for(root, lm, [0, 1, 2, 3], 4, 4, vs, ve)
    check(len(segs) == 3 and segs[0][4] != 0, f"multi: unexpected segments {[(a, b, o) for _, _, a, b, o in segs]}")
    for T in (1, 3, 50, 1500):
        compare(st, segs, ids_for(rng, vs, ve, T, 4), 4, 4, vs, ve, f"multi T={T}")
    st.close()


def drop_cache(paths):
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        finally:
            os.close(fd)


def t_cold(root, man, rng):
    print("[6] cold path after POSIX_FADV_DONTNEED")
    lm = man["layers"]["1"]
    sh = lm["shards"][2]
    vs, ve = sh["vocab_start"], sh["vocab_end"]
    for scales in ("ram", "mmap", "pread"):
        drop_cache([root / sh["weight_file"], root / sh["scale_file"]])
        st, segs = store_for(root, lm, [2], 2, 2, vs, ve,
                             flags=E.FLAG_NOWAIT | E.FLAG_FADV_RANDOM | E.SCALE_FLAGS[scales])
        drop_cache([root / sh["weight_file"]])
        compare(st, segs, ids_for(rng, vs, ve, 200, 2), 2, 2, vs, ve, f"cold scales={scales}")
        stt = st.stats()
        fs_cached = stt["w_misses"] == 0
        print(f"    cold {scales}: {stt}  ({'no misses: tmpfs/overlay keeps pages' if fs_cached else 'misses seen'})")
        if os.environ.get("ERS_STRICT_COLD") == "1":
            check(stt["w_misses"] > 0 or stt["nowait_disabled"], f"cold: no misses recorded {stt}")
        st.close()


def t_concurrency(root, man, rng, iters):
    print(f"[7] two stores in two threads, {iters} iterations")
    errs = []

    def worker(lid, sid, seed):
        r = np.random.default_rng(seed)
        lm = man["layers"][lid]
        sh = lm["shards"][sid]
        vs, ve = sh["vocab_start"], sh["vocab_end"]
        st, segs = store_for(root, lm, [sid], 2, 2, vs, ve)
        for i in range(iters):
            T = int(r.integers(1, 64))
            ids = ids_for(r, vs, ve, T, 2)
            w, s = st.lookup(ids)
            We, Se = E.expected(ids, 2, 2, vs, ve, segs, RB, SB)
            if not (np.array_equal(w, We) and np.array_equal(s, Se)):
                errs.append((lid, sid, i))
                break
        st.close()

    th = [threading.Thread(target=worker, args=("1", 0, 11)), threading.Thread(target=worker, args=("14", 3, 12))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    check(not errs, f"concurrency mismatches {errs}")


def t_open_errors(root, man, tmp):
    print("[8] open errors (truncated file, coverage gap)")
    lm = man["layers"]["1"]
    sh = lm["shards"][0]
    bad = tmp / "trunc_w.bin"
    data = (root / sh["weight_file"]).read_bytes()
    bad.write_bytes(data[: len(data) // 2])
    vs, ve = sh["vocab_start"], sh["vocab_end"]
    try:
        E.Store(RB, SB, 2, 2, vs, ve, [(bad, root / sh["scale_file"], vs, ve, 0)])
        check(False, "truncated file accepted")
    except E.OpenError as e:
        print("    ok:", e)
        check("too small" in str(e), f"unexpected message {e}")
    try:
        E.Store(RB, SB, 2, 2, vs, ve + 10, [(root / sh["weight_file"], root / sh["scale_file"], vs, ve, 0)])
        check(False, "coverage gap accepted")
    except E.OpenError as e:
        print("    ok:", e)
    try:
        E.Store(RB, SB, 2, 2, vs, ve, [(tmp / "missing.bin", root / sh["scale_file"], vs, ve, 0)])
        check(False, "missing file accepted")
    except E.OpenError as e:
        print("    ok:", e)


IOERR_CHILD = r"""
import os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np, ers_ctypes as E
w, s, vs, ve, flags = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
st = E.Store(256, 8, 2, 2, vs, ve, [(w, s, vs, ve, 0)], flags=flags)
os.truncate(w, 4096)  # rows >= 16 of this shard now end in EOF
ids = np.array([[vs, ve - 1], [ve - 2, vs + 1]], dtype=np.int32)  # output rows 1 and 2 fail, 0 and 3 are fine
wo, so = st.lookup(ids)
n, msg = st.error()
print("RESULT", n, int(wo[1].any() or so[1].any() or wo[2].any() or so[2].any()), int(wo[0].any() and wo[3].any()),
      st.stats()["io_retries"])
print("MSG", msg)
"""


def t_io_error(root, man, tmp):
    print("[9] I/O errors: retried, then zero rows + sticky ers_error (no abort); abort only with the opt-in flag")
    lm = man["layers"]["14"]
    sh = lm["shards"][0]
    cases = [(E.FLAG_NOWAIT | E.FLAG_SCALES_RAM, False), (E.FLAG_NOWAIT | E.FLAG_SCALES_MMAP, False),
             (E.FLAG_SCALES_PREFETCH, False), (E.FLAG_NOWAIT | E.FLAG_SCALES_RAM | E.FLAG_ABORT_ON_IO_ERROR, True)]
    for flags, aborts in cases:
        w = tmp / f"ioerr_w_{flags}.bin"
        s = tmp / f"ioerr_s_{flags}.bin"
        shutil.copy(root / sh["weight_file"], w)
        shutil.copy(root / sh["scale_file"], s)
        p = subprocess.run([sys.executable, "-c", IOERR_CHILD, str(HERE), str(w), str(s), str(sh["vocab_start"]),
                            str(sh["vocab_end"]), str(flags)], capture_output=True, text=True, timeout=120)
        if aborts:
            check(p.returncode == -6, f"ioerr flags={flags}: returncode {p.returncode} (expected -6 SIGABRT)")
            check("engram rowstore FATAL" in p.stderr, f"ioerr flags={flags}: stderr {p.stderr[-400:]!r}")
            continue
        check(p.returncode == 0, f"ioerr flags={flags}: returncode {p.returncode}, stderr {p.stderr[-400:]!r}")
        res = [ln.split()[1:] for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
        msg = [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("MSG")]
        if not check(len(res) == 1, f"ioerr flags={flags}: no result, out={p.stdout!r} err={p.stderr[-400:]!r}"):
            continue
        n, failed_nonzero, good_nonzero, retries = map(int, res[0])
        check(n == 2, f"ioerr flags={flags}: ers_error count {n} (expected 2)")
        check(failed_nonzero == 0, f"ioerr flags={flags}: failed rows not zeroed")
        check(good_nonzero == 1, f"ioerr flags={flags}: good rows lost")
        check(retries >= 2, f"ioerr flags={flags}: no retries recorded ({retries})")
        check(bool(msg) and w.name in msg[0] and "EOF" in msg[0], f"ioerr flags={flags}: message {msg!r}")
        check("I/O ERROR" in p.stderr, f"ioerr flags={flags}: no stderr report")
        print(f"    ok flags={flags}: errors={n} retries={retries} msg={msg[0] if msg else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    print("library:", E.lib_path())
    E.lib()
    tmp = Path(a.dir) if a.dir else Path(tempfile.mkdtemp(prefix="ers-test-"))
    tmp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    try:
        root = tmp / "shm"
        print("[1] synthetic shards ->", root)
        man = M.make(root, layers=(1, 14), heads=8, num_shards=4, seed=1)
        Ts = (1, 2, 3, 6, 24, 96, 1000) if a.quick else (1, 2, 3, 6, 24, 96, 1000, 4096)
        t_single(root, man, Ts, rng)
        t_matrix(root, man, Ts, rng, a.quick)
        t_valid_lt_part(tmp, rng)
        t_multi(tmp, rng)
        t_cold(root, man, rng)
        t_concurrency(root, man, rng, 200 if a.quick else 2000)
        t_open_errors(root, man, tmp)
        t_io_error(root, man, tmp)
    finally:
        if not a.keep and not a.dir:
            shutil.rmtree(tmp, ignore_errors=True)
    if FAILS:
        print(f"\n{len(FAILS)} FAILURE(S)")
        sys.exit(1)
    print("\nALL ROWSTORE TESTS PASSED")


if __name__ == "__main__":
    main()
