#!/usr/bin/env python3
"""T1b: C row reader vs np.memmap on the REAL Engram shard files (read-only; no GPU).

usage: test_real_shards.py --root <prepared Engram directory> [--ids 10000] [--cold] [--tp 4]
Per (layer, rank) with TP-sized head split (TP4: one shard file per rank and layer):
  * 10k random ids compared bytewise with np.memmap slices
  * RWF_NOWAIT support on this kernel/filesystem (stats nowait_disabled)
  * hit/miss counts and microseconds per lookup at T=1, 6, 48 (warm; with --cold also after DONTNEED)
--cold drops the page cache of the shard files (POSIX_FADV_DONTNEED): run it only while production is stopped."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ers_ctypes as E  # noqa: E402


def drop(paths):
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def bench(st, rng, vs, ve, valid, T, reps):
    st0 = st.stats()
    t = []
    for _ in range(reps):
        ids = rng.integers(vs, ve, size=(T, valid)).astype(np.int32)
        a = time.perf_counter_ns()
        st.lookup(ids)
        t.append(time.perf_counter_ns() - a)
    st1 = st.stats()
    d = {k: st1[k] - st0[k] for k in st1}
    t = np.array(t) / 1e3
    reads = d["w_hits"] + d["w_misses"]
    return (f"T={T:3d}: avg {t.mean():8.1f}us p50 {np.median(t):8.1f}us max {t.max():8.1f}us  "
            f"w_hit {100.0 * d['w_hits'] / max(1, reads):5.1f}%  w_miss {d['w_misses']}  s_miss {d['s_misses']}  "
            f"C-side avg {d['ns_total'] / max(1, d['lookups']) / 1e3:.1f}us")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory written by scripts/prepare-engram.sh")
    ap.add_argument("--ids", type=int, default=10000)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--scales", default="ram", choices=("mmap", "ram", "pread"))
    a = ap.parse_args()
    root = Path(a.root)
    man = json.loads((root / "manifest.json").read_text())
    rng = np.random.default_rng(0)
    fails = 0
    flags = E.FLAG_NOWAIT | E.FLAG_FADV_RANDOM | E.FLAG_LOCK_SCALES | E.SCALE_FLAGS[a.scales]
    print("library:", E.lib_path(), "scales:", a.scales)
    for lid, lm in sorted(man["layers"].items(), key=lambda kv: int(kv[0])):
        rb, sb = int(lm["dim"]), int(lm["dim"]) // int(lm["block_size"])
        shards = lm["shards"]
        # rank ranges: TP ranks split the hash heads evenly; with num_shards == tp each rank owns shard[rank]
        if len(shards) % a.tp:
            sys.exit(f"layer {lid}: {len(shards)} shards not divisible by tp={a.tp}")
        per = len(shards) // a.tp
        for rank in range(a.tp):
            own = shards[rank * per:(rank + 1) * per]
            vs, ve = own[0]["vocab_start"], own[-1]["vocab_end"]
            segs = [(root / s["weight_file"], root / s["scale_file"], s["vocab_start"], s["vocab_end"], 0) for s in own]
            # heads per rank are unknown from the manifest alone; use valid=part=1 (layout is per id anyway)
            st = E.Store(rb, sb, 1, 1, vs, ve, segs, nthreads=8, flags=flags)
            ids = rng.integers(vs, ve, size=(a.ids, 1)).astype(np.int32)
            w, s = st.lookup(ids)
            We, Se = E.expected(ids, 1, 1, vs, ve, segs, rb, sb)
            ok = np.array_equal(w, We) and np.array_equal(s, Se)
            fails += not ok
            stt = st.stats()
            # E4M3 0x7F/0xFF: NaN in the default bf16 CPU gather, +-480*scale in the GPU dequant (README)
            nan_codes = int(((w & 0x7F) == 0x7F).sum())
            print(f"layer {lid} rank {rank} rows [{vs},{ve}) files {[s['weight_file'] for s in own]}: "
                  f"{'OK' if ok else 'MISMATCH'}  nowait={'off (unsupported)' if stt['nowait_disabled'] else 'on'}  "
                  f"nan_codes={nan_codes}  scales_locked={stt['scale_locked_bytes'] / 2**30:.2f}GiB  "
                  f"io_errors={stt['io_errors']}")
            st.close()
            if rank == 0:
                st = E.Store(rb, sb, 3, 3, vs, ve, segs, nthreads=8, flags=flags)
                print("   warm  ", bench(st, rng, vs, ve, 3, 1, a.reps))
                for T in (1, 6, 48):
                    print("   warm  ", bench(st, rng, vs, ve, 3, T, a.reps))
                if a.cold:
                    for T in (1, 6, 48):
                        drop([p for sg in segs for p in sg[:1]])
                        print("   cold  ", bench(st, rng, vs, ve, 3, T, max(1, a.reps // 10)))
                st.close()
    if fails:
        sys.exit(f"{fails} MISMATCH(ES)")
    print("REAL SHARDS OK")


if __name__ == "__main__":
    main()
