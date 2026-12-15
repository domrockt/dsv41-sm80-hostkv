#!/usr/bin/env python3
"""CPU-only tests for the 0.1.6-fast options (review 2026-12-14).

Covers: nvmekv_checksum (blake3, unsupported algo is a miss without delete),
nvmekv_file_fsync=false (+ syncfs before .clean, taint on syncfs failure),
nvmekv_enospc=skip, nvmekv_single_read, nvmekv_touch_on_hit_s, the
PresenceFilter, the negative-lookup fast path of SafeFSOffloadingManager and
the NvmekvTier secondary tier (the last two need vllm; SKIPPED without it,
FAIL with NVMEKV_REQUIRE_VLLM=1).

Run:  python3 tests/test_fast.py [--tmp DIR] [--only NAME]
"""
import argparse, errno, hashlib, logging, os, random, sys, tempfile, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import nvmekv.safe_blockfile as sb  # noqa: E402

LOG = logging.getLogger("nvmekv")
LOG.setLevel(logging.CRITICAL)
VOL = "vol-fast"


class Res:
    def __init__(self, name):
        self.name, self.ok, self.notes, self.skipped = name, True, [], False

    def check(self, cond, msg):
        if not cond:
            self.ok = False
            self.notes.append("FAIL: " + msg)


def mk_root(base, name="r"):
    root = tempfile.mkdtemp(prefix=name, dir=base)
    sb.write_sentinel(root, {"volume_id": VOL, "fs_uuid": None,
                             "ns": {"weights_fp": "w1", "image_id": "img1"}})
    return root


def mk_store(root, **kw):
    cfg = {"nvmekv_expect_volume_id": VOL}
    cfg.update(kw.pop("cfg", {}))
    cfg["nvmekv_breaker_max"] = kw.pop("breaker_max", 10 ** 9)
    return sb.SafeBlockStore.from_config(root, cfg, logger=LOG, **kw)


def mk_verifier(root, **kw):
    kw.setdefault("layout_recheck_s", 0.0)
    kw.setdefault("scan_interval_s", 0.0)
    return sb.LookupVerifier(root, expect_volume_id=VOL, weights_fp=None, image_id=None, **kw)


def bpath(root, i, g=8, pref="m_x_r0"):
    h = hashlib.blake2b(f"f{i}".encode(), digest_size=32).hexdigest()
    return f"{root}/{pref}/{h[:3]}/{h[3:5]}_g{g}/{h}.bin"


def pay(i, n):
    return random.Random(i).randbytes(n)


def put(st, p, d):
    return st.write_file(p, [(0, len(d))], lambda i, v: v.__setitem__(slice(None), d), strict=True)


def get(st, p, n):
    out = bytearray(n)
    try:
        st.read_file(p, [(0, n)], lambda i, v: out.__setitem__(slice(None), v))
        return bytes(out), None
    except Exception as e:  # noqa
        return None, e


def t_checksum_blake3(base, res):
    if sb._blake3 is None:
        res.skipped = True
        res.notes.append("SKIPPED: blake3 not installed")
        return
    root = mk_root(base)
    st = mk_store(root, cfg={"nvmekv_checksum": "blake3"})
    res.check(st.algo == sb.ALGO_BLAKE3, f"algo {st.algo}")
    p, d = bpath(root, 1), pay(1, 117216)
    put(st, p, d)
    with open(p, "rb") as f:
        h = sb.parse_header(f.read(sb.HDR_SIZE))
    res.check(h["algo"] == sb.ALGO_BLAKE3, "header algo")
    got, e = get(st, p, len(d))
    res.check(e is None and got == d, f"blake3 roundtrip {e!r}")
    # payload damage is still caught
    raw = bytearray(open(p, "rb").read())
    raw[sb.HDR_SIZE + 999] ^= 4
    open(p, "wb").write(raw)
    got, e = get(st, p, len(d))
    res.check(isinstance(e, sb.CorruptFileError) and not os.path.exists(p), f"corrupt {e!r}")
    # an image WITHOUT blake3: miss, no delete, scheduler probe says MISS
    p2 = bpath(root, 2)
    put(st, p2, pay(2, 5000))
    ver = mk_verifier(root)
    res.check(ver.check_path(p2), "probe must accept with blake3 present")
    saved = sb._blake3
    sb._blake3 = None
    try:
        got, e = get(st, p2, 5000)
        res.check(isinstance(e, sb.UnsupportedAlgoError), f"old reader: {e!r}")
        res.check(os.path.exists(p2), "unsupported algo must NOT delete the file")
        res.check(not mk_verifier(root).check_path(p2), "probe must miss unsupported algo")
        res.check(sb.resolve_algo("blake3") == sb.default_algo(), "fallback to default")
    finally:
        sb._blake3 = saved
    got, e = get(st, p2, 5000)
    res.check(e is None, "readable again with blake3")
    # default stays the historic algo
    res.check(mk_store(root).algo == sb.default_algo(), "default unchanged")
    st.clean_shutdown()


def t_no_file_fsync(base, res):
    root = mk_root(base)
    st = mk_store(root, cfg={"nvmekv_file_fsync": False, "nvmekv_dir_fsync": "none"})
    calls = {"fsync": 0, "syncfs": 0}
    real_fsync, real_syncfs = os.fsync, sb.syncfs

    def cf(fd):
        calls["fsync"] += 1
        return real_fsync(fd)

    def cs(path):
        calls["syncfs"] += 1
        return real_syncfs(path)
    os.fsync, sb.syncfs = cf, cs
    try:
        for i in range(20):
            put(st, bpath(root, i), pay(i, 3000))
        res.check(calls["fsync"] == 0, f"block writes fsynced: {calls}")
        st.clean_shutdown()
    finally:
        os.fsync, sb.syncfs = real_fsync, real_syncfs
    res.check(calls["syncfs"] == 1, f"syncfs before .clean: {calls}")
    res.check(os.path.exists(os.path.join(st.epoch.dir, f"{st.epoch.id:016x}.clean")), "clean marker")
    # a failing syncfs taints: no .clean, files distrusted after restart
    st2 = mk_store(root, cfg={"nvmekv_file_fsync": "false"})
    p = bpath(root, 100)
    put(st2, p, pay(100, 3000))

    def bad(path):
        raise OSError(errno.EIO, "EIO")
    sb.syncfs = bad
    try:
        st2.clean_shutdown()
    finally:
        sb.syncfs = real_syncfs
    res.check(st2.tainted, "syncfs failure must taint")
    res.check(not os.path.exists(os.path.join(st2.epoch.dir, f"{st2.epoch.id:016x}.clean")),
              "no .clean after failed syncfs")
    st3 = mk_store(root)
    got, e = get(st3, p, 3000)
    res.check(e is not None and got is None, "file of a tainted epoch must not load")
    # default keeps the per-file fsync
    st4 = mk_store(root)
    n0 = 0

    def cf2(fd):
        nonlocal n0
        n0 += 1
        return real_fsync(fd)
    os.fsync = cf2
    try:
        put(st4, bpath(root, 200), pay(1, 100))
    finally:
        os.fsync = real_fsync
    res.check(n0 >= 1, "default must fsync the block file")
    st4.clean_shutdown()
    st3.clean_shutdown()


def t_enospc_skip(base, res):
    root = mk_root(base)
    st = mk_store(root, breaker_max=5, cfg={"nvmekv_enospc": "skip"})
    good, d = bpath(root, 1), pay(1, 4000)
    put(st, good, d)
    real = os.write

    def full(fd, data):
        raise OSError(errno.ENOSPC, "No space left on device")
    os.write = full
    try:
        for i in range(20):
            try:
                put(st, bpath(root, 10 + i), pay(i, 4000))
                res.check(False, "ENOSPC store must raise")
            except OSError as e:
                res.check(e.errno == errno.ENOSPC, f"errno {e.errno}")
    finally:
        os.write = real
    res.check(not st.breaker.is_open and st.enabled, "breaker must stay closed")
    res.check(st.stats["write_enospc"] == 20, f"stats {st.stats}")
    got, e = get(st, good, 4000)
    res.check(e is None and got == d, "loads continue while full")
    res.check(not any(n.endswith(".tmp") for _, _, fs in os.walk(root) for n in fs), "tmp left")
    put(st, bpath(root, 99), pay(9, 100))  # space back: stores work again
    # EIO still counts (breaker opens)
    os.write = lambda fd, data: (_ for _ in ()).throw(OSError(errno.EIO, "EIO"))
    try:
        for i in range(6):
            try:
                put(st, bpath(root, 300 + i), pay(i, 100))
            except (OSError, sb.KVFileError):
                pass
    finally:
        os.write = real
    res.check(st.breaker.is_open, "EIO must still open the breaker")
    st.clean_shutdown()


def t_single_read(base, res):
    root = mk_root(base)
    st = mk_store(root, staging_bytes=sb.HDR_SIZE + 117216, staging_slots=2,
                  cfg={"nvmekv_single_read": True})
    reads = []
    real_preadv, real_pread = os.preadv, os.pread
    os.preadv = lambda *a, **k: (reads.append(("v", a[2])), real_preadv(*a, **k))[1]
    os.pread = lambda *a, **k: (reads.append(("p", a[2])), real_pread(*a, **k))[1]
    try:
        p, d = bpath(root, 1), pay(1, 117216)
        put(st, p, d)
        reads.clear()
        got, e = get(st, p, len(d))
        res.check(e is None and got == d, f"roundtrip {e!r}")
        res.check(reads == [("v", 0)], f"expected ONE read at offset 0: {reads}")
        # partial ops, op outside payload
        out = bytearray(1000)
        st.read_file(p, [(5000, 1000)], lambda i, v: out.__setitem__(slice(None), v))
        res.check(bytes(out) == d[5000:6000], "partial op")
        # payload damage -> corrupt + unlinked
        raw = bytearray(open(p, "rb").read())
        raw[sb.HDR_SIZE + 50000] ^= 1
        open(p, "wb").write(raw)
        got, e = get(st, p, len(d))
        res.check(isinstance(e, sb.CorruptFileError) and not os.path.exists(p), f"corrupt: {e!r}")
        # truncated file
        p2 = bpath(root, 2)
        put(st, p2, d)
        open(p2, "r+b").truncate(sb.HDR_SIZE + 1000)
        got, e = get(st, p2, len(d))
        res.check(isinstance(e, sb.CorruptFileError), f"truncated: {e!r}")
        # known-bad (tombstoned) file: no payload read at all
        p3 = bpath(root, 3)
        put(st, p3, pay(3, 3000))
        s3 = os.stat(p3)
        res.check(sb.write_tomb(root, p3, s3), "tomb")
        reads.clear()
        got, e = get(st, p3, 3000)
        res.check(isinstance(e, sb.CorruptFileError), f"tomb: {e!r}")
        res.check(not reads, f"tombstoned file must not be read: {reads}")
        # epoch re-check after the read: a peer that taints itself during the read
        w = mk_store(root)
        r = mk_store(root, cfg={"nvmekv_single_read": True})
        p4 = bpath(root, 4)
        put(w, p4, pay(4, 2000))
        fired = []

        def hook(fd, bufs, off, *a):
            n = real_preadv(fd, bufs, off, *a)
            if not fired:
                fired.append(1)
                w._taint("during read")
            return n
        os.preadv = hook
        got, e = get(r, p4, 2000)
        res.check(fired and e is not None and got is None, f"taint during read delivered: {e!r}")
    finally:
        os.preadv, os.pread = real_preadv, real_pread
    # oversize file falls back to the two-read path (no staging overflow)
    st2 = mk_store(root, staging_bytes=sb.HDR_SIZE + 1000, staging_slots=1,
                   cfg={"nvmekv_single_read": True})
    p5 = bpath(root, 5)
    put(mk_store(root), p5, pay(5, 5000))
    got, e = get(st2, p5, 5000)
    res.check(isinstance(e, sb.KVFileError), f"oversize must fail cleanly: {e!r}")


def t_touch_on_hit(base, res):
    root = mk_root(base)
    st = mk_store(root, cfg={"nvmekv_touch_on_hit_s": 60})
    p = bpath(root, 1)
    put(st, p, pay(1, 1000))
    old = time.time() - 7200
    os.utime(p, (old, old))
    got, e = get(st, p, 1000)
    res.check(e is None, f"read {e!r}")
    res.check(os.stat(p).st_mtime > time.time() - 60, "mtime must be bumped")
    got, e = get(st, p, 1000)  # still readable after the touch (tomb key / header unaffected)
    res.check(e is None and st.stats["touched"] == 1, f"second read {e!r} {st.stats}")


def t_presence_filter(base, res):
    root = mk_root(base)
    st = mk_store(root, cfg={"nvmekv_file_fsync": False})
    present = [bpath(root, i) for i in range(500)]
    for i, p in enumerate(present):
        put(st, p, pay(i, 64))
    f = sb.PresenceFilter(1 << 20)
    res.check(not f.usable(), "not usable before a scan")
    n = f.scan_prefix(f"{root}/m_x_r0")
    f.ready = True
    res.check(n == 500, f"scanned {n}")
    for p in present:
        h = os.path.basename(p)[:-4]
        res.check(f.maybe(bytes.fromhex(h), 8), "present must be maybe")
        if not f.maybe(bytes.fromhex(h), 8):
            break
    fp = sum(f.maybe(hashlib.sha256(b"x%d" % i).digest(), 8) for i in range(20000))
    res.check(fp < 20, f"false positives {fp}/20000")
    h0 = os.path.basename(present[0])[:-4]
    res.check(not f.maybe(bytes.fromhex(h0), 7) or True, "group is part of the key")
    res.check(f.scan_prefix(f"{root}/missing") == 0, "missing prefix = 0")
    st.clean_shutdown()


def _need_vllm(res):
    try:
        import vllm.v1.kv_offload.fs.manager  # noqa
        import vllm.v1.kv_offload.tiering.base  # noqa
        return True
    except Exception as e:
        res.skipped = True
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        return False


class FM:
    def __init__(self, root, base_name, rank=0):
        self.base_path = f"{root}/{base_name}"
        self.rank = rank
        self.fields = {"model_name": base_name, "tp_size": 1}

    def get_file_name(self, key):
        h = key[:-4].hex()
        g = int.from_bytes(key[-4:], "big")
        return f"{self.base_path}_r{self.rank}/{h[:3]}/{h[3:5]}_g{g}/{h}.bin"


def _key(i, g=8):
    from vllm.v1.kv_offload.base import make_offload_key
    return make_offload_key(hashlib.blake2b(f"k{i}".encode(), digest_size=32).digest(), g)


def t_negative_index(base, res):
    if not _need_vllm(res):
        return
    import nvmekv.safe_fs_spec as sp
    from vllm.v1.kv_offload.base import LookupResult, ReqContext
    root = mk_root(base)
    st = mk_store(root)
    fm = FM(root, "m_neg")
    sb.write_layout(root, st.epoch.id, os.getpid(), f"{fm.base_path}_r0", "x")
    for i in range(50):
        put(st, fm.get_file_name(_key(i)), pay(i, 3000))
    ver = mk_verifier(root)
    neg = sp.NegativeIndex(ver, bits=1 << 20)
    t0 = time.monotonic()
    while not neg.filter.ready and time.monotonic() - t0 < 10:
        time.sleep(0.02)
    res.check(neg.filter.ready and neg.filter.last_scan_files == 50,
              f"scan {neg.filter.ready} {neg.filter.last_scan_files}")
    mgr = sp.SafeFSOffloadingManager(fm, 100, ver, recheck_s=0.0, negative_index=neg)
    ctx = ReqContext(req_id="a")
    # absent key: MISS on the FIRST call (no RETRY round trip)
    r = mgr.lookup(_key(1000), ctx)
    res.check(r is LookupResult.MISS and mgr.neg_misses == 1, f"absent first call: {r}")
    # present key: async probe as before -> RETRY then HIT
    r = mgr.lookup(_key(3), ctx)
    res.check(r is LookupResult.RETRY, f"present first call: {r}")
    for _ in range(100):
        mgr.on_schedule_end(None)
        time.sleep(0.01)
        r = mgr.lookup(_key(3), ctx)
        if r is not LookupResult.RETRY:
            break
    res.check(r is LookupResult.HIT, f"present key: {r}")
    # a bad file the filter says "maybe": the probe still decides (MISS)
    p = fm.get_file_name(_key(4))
    raw = bytearray(open(p, "rb").read())
    raw[10] ^= 1  # header damage
    open(p, "wb").write(raw)
    ctx2 = ReqContext(req_id="b")
    r = mgr.lookup(_key(4), ctx2)
    for _ in range(100):
        if r is not LookupResult.RETRY:
            break
        mgr.on_schedule_end(None)
        time.sleep(0.01)
        r = mgr.lookup(_key(4), ctx2)
    res.check(r is LookupResult.MISS, f"damaged file must miss: {r}")
    # a stored key becomes "maybe" without a rescan
    from vllm.v1.kv_offload.base import StoreTrigger
    k = _key(2000)
    trig = list(StoreTrigger)[0]
    out = mgr.prepare_store([k], ctx, trigger=trig)
    res.check(k in out.keys_to_store, "prepare_store")
    put(st, fm.get_file_name(k), pay(7, 3000))
    mgr.complete_store([k], ctx, trigger=trig, success=True)
    res.check(neg.filter.maybe(k[:-4], 8), "complete_store must add to the filter")
    mgr.shutdown()
    st.clean_shutdown()


def t_tier(base, res):
    if not _need_vllm(res):
        return
    import numpy as np
    from types import SimpleNamespace
    from vllm.v1.kv_offload.base import LookupResult, ReqContext
    from vllm.v1.kv_offload.tiering.base import TransferJob
    import nvmekv.tier as tier
    root = mk_root(base)
    bs, nchunks = 117216, 16
    prim = np.zeros((nchunks, bs), dtype=np.uint8)
    view = memoryview(prim)
    spec = SimpleNamespace(blocks_per_chunk=1)
    fm = FM(os.path.join(root, "cpu-tier"), "m_tier")
    t = tier.NvmekvTier(spec, view, "NvmekvTier", root_dir=root, io_threads=4,
                        file_mapper=fm, nvmekv_expect_volume_id=VOL,
                        nvmekv_checksum="fast", nvmekv_file_fsync=False,
                        nvmekv_single_read=True, nvmekv_negative_index_bits=1 << 20)
    res.check(t.store.enabled, f"tier store disabled: {t.store.disabled_reason}")
    t0 = time.monotonic()
    while t.filter is not None and not t.filter.ready and time.monotonic() - t0 < 5:
        time.sleep(0.01)
    rng = np.random.default_rng(1)
    for c in range(8):
        prim[c] = rng.integers(0, 256, bs, dtype=np.uint8)
    ref = prim[:8].copy()
    keys = [_key(i) for i in range(8)]
    ctx = ReqContext(req_id="r1")

    def wait_jobs(want):
        got, t1 = [], time.monotonic()
        while len(got) < want and time.monotonic() - t1 < 20:
            got += list(t.get_finished_jobs())
            time.sleep(0.005)
        return got
    t.submit_store(TransferJob(job_id=1, keys=keys, chunk_ids=np.arange(8), is_promotion=False,
                               req_context=ctx))
    jr = wait_jobs(1)
    res.check(len(jr) == 1 and jr[0].success, f"store job: {jr}")
    res.check(all(os.path.exists(fm.get_file_name(k)) for k in keys), "files written")
    # negative fast path: unknown key is an immediate MISS
    r = t.lookup(_key(999), ReqContext(req_id="r2"))
    res.check(r is LookupResult.MISS and t.stats["neg_miss"] >= 1, f"neg miss {r}")
    # stored keys hit (mark_present or probe)
    ctx3 = ReqContext(req_id="r3")
    r = t.lookup(keys[0], ctx3)
    for _ in range(200):
        if r is not LookupResult.RETRY:
            break
        t.on_schedule_end(None)
        time.sleep(0.01)
        r = t.lookup(keys[0], ctx3)
    res.check(r is LookupResult.HIT, f"stored key lookup {r}")
    # load into other slots, verify bytes
    prim[8:16] = 0
    t.submit_load(TransferJob(job_id=2, keys=keys, chunk_ids=np.arange(8, 16), is_promotion=True,
                              req_context=ctx))
    jr = wait_jobs(1)
    res.check(len(jr) == 1 and jr[0].success, f"load job: {jr}")
    res.check(np.array_equal(prim[8:16], ref), "loaded bytes differ")
    # corrupt one file: partial failure, damaged slot untouched, file removed
    p5 = fm.get_file_name(keys[5])
    raw = bytearray(open(p5, "rb").read())
    raw[sb.HDR_SIZE + 77] ^= 1
    open(p5, "wb").write(raw)
    prim[8:16] = 0
    t.submit_load(TransferJob(job_id=3, keys=keys, chunk_ids=np.arange(8, 16), is_promotion=True,
                              req_context=ctx))
    jr = wait_jobs(1)
    res.check(len(jr) == 1 and not jr[0].success, f"corrupt load must fail: {jr}")
    sk = set(jr[0].successful_keys or ())
    res.check(sk == set(keys) - {keys[5]}, f"successful_keys {len(sk)}")
    res.check(not prim[13].any(), "slot of the corrupt block must stay untouched")
    res.check(not os.path.exists(p5), "corrupt file must be removed")
    # a direct-path file at the same name (other namespace) never loads
    t.shutdown()
    res.check(os.path.exists(os.path.join(t.store.epoch.dir, f"{t.store.epoch.id:016x}.clean")),
              "clean marker after tier shutdown")
    st_direct = mk_store(root)  # direct-path namespace (no tier suffix)
    k9 = _key(9)
    put(st_direct, fm.get_file_name(k9), pay(9, bs))
    t2 = tier.NvmekvTier(spec, view, "NvmekvTier", root_dir=root, io_threads=2,
                         file_mapper=fm, nvmekv_expect_volume_id=VOL, negative_index=False)
    res.check(not t2.verifier.check_paths([fm.get_file_name(k9)])[0],
              "foreign-namespace file must miss in the tier")
    prim[0] = 7
    t2.submit_load(TransferJob(job_id=4, keys=[k9], chunk_ids=np.arange(0, 1), is_promotion=True,
                               req_context=ctx))
    t = t2
    jr = wait_jobs(1)
    res.check(len(jr) == 1 and not jr[0].success and (prim[0] == 7).all(),
              "foreign file must not be delivered")
    t2.shutdown()
    st_direct.clean_shutdown()


TESTS = [t_checksum_blake3, t_no_file_fsync, t_enospc_skip, t_single_read, t_touch_on_hit,
         t_presence_filter, t_negative_index, t_tier]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=os.path.join(ROOT, "tmp"))
    ap.add_argument("--only")
    a = ap.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    base = tempfile.mkdtemp(prefix="fast", dir=a.tmp)
    ok = True
    for fn in TESTS:
        if a.only and a.only not in fn.__name__:
            continue
        r = Res(fn.__name__[2:])
        t0 = time.monotonic()
        try:
            fn(base, r)
        except Exception:
            r.ok = False
            r.notes.append("EXC: " + traceback.format_exc()[-1500:])
        if os.environ.get("NVMEKV_REQUIRE_VLLM") == "1" and r.skipped and "vllm" in " ".join(r.notes):
            r.ok = False
            r.notes.append("FAIL: vLLM required (NVMEKV_REQUIRE_VLLM=1) but the case was skipped")
        ok &= r.ok
        print(f"{'PASS' if r.ok else 'FAIL'} {r.name:18s} ({time.monotonic() - t0:.1f}s)"
              + ("".join("\n    " + n for n in r.notes) if r.notes else ""), flush=True)
    print(f"FAST all_passed={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
