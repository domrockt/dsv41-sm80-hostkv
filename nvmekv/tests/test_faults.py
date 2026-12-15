#!/usr/bin/env python3
"""CPU-only fault-injection suite for nvmekv (host buffers, no torch, no GPU).

Run:  python3 tests/test_faults.py [--tmp DIR] [--json OUT] [--quick]
accepted_bad counts every injected fault after which corrupt data was either
delivered to the destination buffer or reported as a successful read.
"""
import argparse, errno, hashlib, json, logging, os, random, shutil, signal, subprocess
import sys, tempfile, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import nvmekv.safe_blockfile as sb  # noqa: E402
from nvmekv.safe_blockfile import (HDR_SIZE, DisabledError, KVFileError, KVTimeoutError,  # noqa: E402
                            MissingFileError, SafeBlockStore, submit_timed)
sys.path.insert(0, HERE)
import _writer  # noqa: E402

LOG = logging.getLogger("nvmekv")
LOG.setLevel(logging.CRITICAL)
VOL = "vol-test"
RNG = random.Random(1234)
REAL = dict(write=os.write, fsync=os.fsync, preadv=os.preadv)


class Res:
    def __init__(self, name):
        self.name, self.injected, self.bad, self.notes, self.ok = name, 0, 0, [], True
        self.skipped = False

    def inj(self, accepted_bad=False, n=1):
        self.injected += n
        if accepted_bad:
            self.bad += 1

    def check(self, cond, msg):
        if not cond:
            self.ok = False
            self.notes.append("FAIL: " + msg)


def mk_root(base, name="r", vol=VOL, ns=None):
    root = tempfile.mkdtemp(prefix=name, dir=base)
    sb.write_sentinel(root, {"volume_id": vol, "fs_uuid": None,
                             "ns": {"weights_fp": "w1", "image_id": "img1"} if ns is None else ns})
    return root


def mk_store(root, **kw):
    kw.setdefault("expect_volume_id", VOL)
    kw.setdefault("weights_fp", None)
    kw.setdefault("image_id", None)
    kw.setdefault("breaker_max", 10**9)
    kw.setdefault("scan_interval_s", 0.0)  # deterministic peer visibility in tests
    return SafeBlockStore(root, **kw)


def bpath(root, i, g=0, model="m_abc_r0"):
    h = hashlib.blake2b(f"blk{i}".encode(), digest_size=32).hexdigest()
    return f"{root}/{model}/{h[:3]}/{h[3:5]}_g{g}/{h}.bin"


def pay(i, size):
    return random.Random(i).randbytes(size)


def split(size, nops, rng):
    cuts = sorted(rng.sample(range(1, size), nops - 1)) if nops > 1 else []
    b = [0] + cuts + [size]
    ops = [(b[k], b[k + 1] - b[k]) for k in range(nops)]
    rng.shuffle(ops)
    return ops


def put(st, path, data, nops=3, rng=RNG):
    nops = min(nops, len(data))
    ops = split(len(data), nops, rng)
    return st.write_file(path, ops, lambda i, v: v.__setitem__(slice(None), data[ops[i][0]:ops[i][0] + ops[i][1]]))


def get(st, path, size, nops=3, rng=RNG):
    """returns (dest, exception_or_None); dest pre-filled with 0xAA."""
    dest = bytearray(b"\xAA" * size)
    ops = split(size, min(nops, size), rng)

    def out(i, v):
        o, s = ops[i]
        dest[o:o + s] = v
    try:
        st.read_file(path, ops, out)
        return dest, None
    except KVFileError as e:
        return dest, e


def untouched(dest):
    return dest == bytearray(b"\xAA" * len(dest))


def judge(res, dest, exc):
    """Record one injected fault: must be rejected, destination untouched."""
    if exc is not None:
        res.inj(accepted_bad=not untouched(dest))
        if not untouched(dest):
            res.notes.append("dest touched on rejected read")
    else:
        res.inj(accepted_bad=True)  # fault accepted as good data


def file_bytes(p):
    with open(p, "rb") as f:
        return f.read()


def raw_write(p, b):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(b)


def listfiles(root):
    out = []
    for dp, _, fn in os.walk(root):
        out += [os.path.join(dp, n) for n in fn]
    return out


def tmps(root):
    return [f for f in listfiles(root) if f.endswith(".tmp")]


# ------------------------------------------------------------------ tests
def t_roundtrip(base, res):
    root = mk_root(base)
    st = mk_store(root)
    assert st.enabled
    for i in range(300):
        size = RNG.choice([1, 17, 4096, 70001, 262144])
        nops = RNG.choice([1, 2, 3, 5])
        g = RNG.randrange(4)
        d = pay(i, size)
        res.check(put(st, bpath(root, i, g), d, nops) is True, "write returned False")
        dest, exc = get(st, bpath(root, i, g), size, nops)
        res.check(exc is None and bytes(dest) == d, f"roundtrip mismatch {i}")
        buf = bytearray(size)
        st.read_file(bpath(root, i, g), [(0, size)], lambda k, v: buf.__setitem__(slice(None), v))
        res.check(bytes(buf) == d, "full-range read")
        if size >= 4096:  # sub-range read
            sub = bytearray(100)
            st.read_file(bpath(root, i, g), [(1000, 100)], lambda k, v: sub.__setitem__(slice(None), v))
            res.check(bytes(sub) == d[1000:1100], "sub-range read")
    res.check(not tmps(root), "tmp left")
    res.check(put(st, bpath(root, 0, 0), file_bytes(bpath(root, 0, 0))[HDR_SIZE:]) is True, "idempotent rewrite")
    res.notes.append(f"stats={st.stats}")


def t_truncation(base, res):
    root = mk_root(base)
    st = mk_store(root)
    for i in range(60):
        size = RNG.choice([300, 4096, 20000])
        total = HDR_SIZE + size
        lens = sorted({0, 1, 64, 127, 128, 129, total // 2, total - 8, total - 1, total // 3 + 1})
        assert len(lens) == 10, lens
        d = pay(i, size)
        p = bpath(root, i)
        for L in lens:
            put(st, p, d)
            good = file_bytes(p)
            raw_write(p, good[:L])
            dest, exc = get(st, p, size)
            judge(res, dest, exc)
            if exc is not None:
                res.check(not os.path.exists(p), "truncated file not unlinked")
        raw_write(p, good + b"\0" * 7)  # trailing garbage
        dest, exc = get(st, p, size)
        judge(res, dest, exc)


def t_bitflips(base, res):
    root = mk_root(base)
    st = mk_store(root)
    size = 2048
    p = bpath(root, 7)
    put(st, p, pay(7, size))
    good = file_bytes(p)
    for k in range(7000):
        if k < 2000:
            bit = RNG.randrange(HDR_SIZE * 8)
        else:
            bit = HDR_SIZE * 8 + RNG.randrange(size * 8)
        b = bytearray(good)
        b[bit // 8] ^= 1 << (bit % 8)
        raw_write(p, bytes(b))
        dest, exc = get(st, p, size)
        judge(res, dest, exc)
    res.notes.append("2000 random header bit flips, 5000 random payload bit flips")


def t_zero_filled(base, res):
    root = mk_root(base)
    st = mk_store(root)
    size = 4096
    for k in range(200):
        L = RNG.choice([0, 1, 128, HDR_SIZE + size, HDR_SIZE + size - 1, HDR_SIZE + size + 5, 1 << 16, RNG.randrange(1, 9000)])
        p = bpath(root, k)
        raw_write(p, b"\0" * L)
        dest, exc = get(st, p, size)
        judge(res, dest, exc)


def t_foreign_fp(base, res):
    root = mk_root(base)
    a = mk_store(root, weights_fp="W-A", image_id="I-A")
    variants = {
        "weights": dict(weights_fp="W-B", image_id="I-A"),
        "image": dict(weights_fp="W-A", image_id="I-B"),
        "extra": dict(weights_fp="W-A", image_id="I-A", extra_ns="x"),
    }
    n = 0
    for name, kw in variants.items():
        b = mk_store(root, **kw)
        for i in range(150):
            n += 1
            p = bpath(root, n)
            put(b, p, pay(n, 1000))
            dest, exc = get(a, p, 1000)
            judge(res, dest, exc)
    c = mk_store(root, weights_fp="W-A", image_id="I-A")
    put(c, bpath(root, 99999), pay(1, 500))
    dest, exc = get(a, bpath(root, 99999), 500)
    res.check(exc is None, "same-namespace read must work")


def t_group_hash(base, res):
    root = mk_root(base)
    st = mk_store(root)
    for i in range(300):
        size = 800
        d = pay(i, size)
        src = bpath(root, i, 1)
        put(st, src, d)
        dst = bpath(root, i, RNG.choice([0, 2, 3, 7]))  # wrong group id
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        dest, exc = get(st, dst, size)
        judge(res, dest, exc)
        put(st, src, d)
        dst2 = bpath(root, i + 10000, 1)  # wrong block hash
        os.makedirs(os.path.dirname(dst2), exist_ok=True)
        shutil.copy(src, dst2)
        dest, exc = get(st, dst2, size)
        judge(res, dest, exc)


def t_leftover_tmp(base, res):
    root = mk_root(base)
    st = mk_store(root)
    for i in range(200):
        size = 1500
        p = bpath(root, i)
        src = bpath(root, i + 5000)
        put(st, src, pay(i, size))
        good = file_bytes(src)
        os.unlink(src)
        tmp = f"{p}_{os.urandom(8).hex()}.tmp"
        raw_write(tmp, good if i % 2 else good[:RNG.randrange(len(good))])  # perfect or torn tmp
        dest, exc = get(st, p, size)
        judge(res, dest, exc)
        res.check(isinstance(exc, MissingFileError), "tmp must read as plain miss")
        res.check(not st.check_header(p), "check_header true for tmp-only")
    old = time.time() - 7200
    for p in tmps(root):
        os.utime(p, (old, old))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "janitor.py"), "--root", root,
                        "--expect-volume-id", VOL, "--tmp-age-s", "-1", "--apply"],
                       capture_output=True, text=True)
    res.check(r.returncode == 0 and not tmps(root), f"janitor left {len(tmps(root))} tmp: {r.stdout[-200:]}{r.stderr[-200:]}")


class _Patch:
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        for k, v in self.kw.items():
            setattr(os, k, v)

    def __exit__(self, *a):
        for k in self.kw:
            setattr(os, k, REAL[k])


def _clean_after_fail(root, p):
    return not os.path.exists(p) and not tmps(root)


def t_enospc_eio(base, res):
    root = mk_root(base)
    st = mk_store(root)

    def mk_write_fail(err):
        def w(fd, data):
            n = RNG.randrange(0, max(1, len(data)))
            if n:
                REAL["write"](fd, bytes(data[:n]))  # partial real write, then error
            raise OSError(err, os.strerror(err))
        return w
    for err, label in ((errno.ENOSPC, "ENOSPC"), (errno.EIO, "EIO write")):
        for i in range(300):
            p = bpath(root, i + (0 if err == errno.ENOSPC else 1000))
            with _Patch(write=mk_write_fail(err)):
                try:
                    put(st, p, pay(i, 5000))
                    raised = False
                except OSError as e:
                    raised = e.errno == err
            dest, exc = get(st, p, 5000)
            res.inj(accepted_bad=(not raised) or exc is None or not _clean_after_fail(root, p))
            res.check(raised, f"{label}: no OSError raised")
    for i in range(200):  # EIO on fsync: epoch tainted, fresh store each
        s2 = mk_store(root)
        p = bpath(root, 20000 + i)

        def bad_fsync(fd):
            raise OSError(errno.EIO, "EIO")
        with _Patch(fsync=bad_fsync):
            try:
                put(s2, p, pay(i, 3000))
                raised = False
            except OSError:
                raised = True
        res.check(s2.tainted and raised, "fsync EIO must raise + taint")
        again = put(s2, bpath(root, 30000 + i), pay(i, 100))  # tainted store refuses writes
        s2.clean_shutdown()  # must NOT produce a clean marker
        s3 = mk_store(root)
        dest, exc = get(s3, p, 3000)
        res.inj(accepted_bad=(not raised) or exc is None or again is not False or not _clean_after_fail(root, p)
                or os.path.exists(os.path.join(s2.epoch.dir, f"{s2.epoch.id:016x}.clean")))
    p = bpath(root, 424242)  # EIO on read
    d = pay(1, 6000)
    put(st, p, d)
    for i in range(300):
        def bad_pread(fd, bufs, off, *a):
            raise OSError(errno.EIO, "EIO")
        with _Patch(preadv=bad_pread):
            dest, exc = get(st, p, 6000)
        judge(res, dest, exc)
    res.check(os.path.exists(p), "transient EIO must not delete a good file")
    # breaker via repeated ENOSPC; logged exactly once
    log_msgs = []
    h = logging.Handler()
    h.emit = lambda r: log_msgs.append(r.getMessage())
    LOG.addHandler(h)
    LOG.setLevel(logging.ERROR)
    s4 = mk_store(root, breaker_max=5, breaker_window=60)
    for i in range(7):
        with _Patch(write=mk_write_fail(errno.ENOSPC)):
            try:
                put(s4, bpath(root, 50000 + i), pay(i, 1000))
            except OSError:
                pass
    LOG.removeHandler(h)
    LOG.setLevel(logging.CRITICAL)
    before = set(listfiles(root))
    w = put(s4, bpath(root, 50100), pay(1, 1000))
    dest, exc = get(s4, p, 6000)
    res.inj(accepted_bad=(not s4.breaker.is_open) or w is not False or not isinstance(exc, DisabledError)
            or set(listfiles(root)) != before or not untouched(dest))
    res.check(sum("circuit breaker" in m for m in log_msgs) == 1, f"breaker must log once: {log_msgs}")


def _sleep_wrap(real, secs):
    def f(*a, **k):
        time.sleep(secs)
        return real(*a, **k)
    return f


def t_hang_breaker(base, res):
    root = mk_root(base)
    st = mk_store(root, op_timeout=0.25)
    pool = ThreadPoolExecutor(80)
    reads = []
    for i in range(30):
        p = bpath(root, i)
        put(st, p, pay(i, 4000))
        reads.append(p)
    touched = []

    def rd(p):
        dest = bytearray(b"\xAA" * 4000)

        def out(i, v):
            touched.append(p)
            dest[:] = v
        st.read_file(p, [(0, 4000)], out)

    def wr(p, i):
        put(st, p, pay(i, 4000), nops=2)
    comps = []
    t0 = time.monotonic()
    wpaths = [bpath(root, 1000 + i) for i in range(30)]
    with _Patch(preadv=_sleep_wrap(REAL["preadv"], 1.2), write=_sleep_wrap(REAL["write"], 1.2)):
        for p in reads:
            comps.append(submit_timed(pool, rd, p, timeout=0.25, breaker=st.breaker, label="r"))
        for i, p in enumerate(wpaths):
            comps.append(submit_timed(pool, wr, p, 1000 + i, timeout=0.25, breaker=st.breaker, label="w"))
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not all(c.done() for c in comps):
            time.sleep(0.02)
        took = time.monotonic() - t0
        for c in comps:
            ok = c.done()
            try:
                c.result(timeout=0.5)
                exc = None
            except KVTimeoutError as e:
                exc = e
            except Exception:
                exc = True
            res.inj(accepted_bad=(not ok) or exc is None)
        res.check(took < 1.1, f"completions not done within timeout window ({took:.2f}s)")
        time.sleep(1.8)  # hung threads wake up (still patched)
    pool.shutdown(wait=True)
    res.check(not touched, f"late read touched destination: {len(touched)}")
    res.bad += len(touched)
    res.check(not tmps(root), "tmp left after late writes")
    s2 = mk_store(root)
    for p in wpaths:
        if os.path.exists(p):
            dest, exc = get(s2, p, 4000, nops=1)
            res.check(exc is None, "late-written file must be valid")
    res.check(st.breaker.timeouts >= 60, f"timeouts recorded {st.breaker.timeouts}")
    # breaker opening after 5 timeouts, logged once, clean marker withheld
    msgs = []
    h = logging.Handler()
    h.emit = lambda r: msgs.append(r.getMessage())
    LOG.addHandler(h)
    LOG.setLevel(logging.ERROR)
    s3 = mk_store(root, op_timeout=0.2, breaker_max=5, breaker_window=30)
    pool = ThreadPoolExecutor(16)
    cs = []
    with _Patch(write=_sleep_wrap(REAL["write"], 1.0)):
        for i in range(8):
            cs.append(submit_timed(pool, lambda i=i: put(s3, bpath(root, 7000 + i), pay(i, 900)),
                                   timeout=0.2, breaker=s3.breaker))
        time.sleep(0.5)
        for c in cs:
            c.done()
        time.sleep(1.2)
    pool.shutdown(wait=True)
    LOG.removeHandler(h)
    LOG.setLevel(logging.CRITICAL)
    before = set(listfiles(root))
    w = put(s3, bpath(root, 7100), pay(1, 900))
    dest, exc = get(s3, reads[0], 4000, nops=1)
    res.inj(accepted_bad=s3.enabled or w is not False or not isinstance(exc, DisabledError)
            or set(listfiles(root)) != before or not untouched(dest))
    res.check(sum("circuit breaker" in m for m in msgs) == 1, f"breaker log count: {msgs}")
    s3.clean_shutdown()
    res.check(not os.path.exists(os.path.join(root, ".nvmekv", "epochs", f"{s3.epoch.id:016x}.clean")),
              "epoch with timeouts must not be marked clean")
    # queue timeout: pool of 2, expired queued ops never run
    ran = []
    pool = ThreadPoolExecutor(2)
    s5 = mk_store(root)
    cs = [submit_timed(pool, lambda i=i: (ran.append(i), time.sleep(1.0)), timeout=0.2,
                       queue_timeout=0.5, breaker=s5.breaker) for i in range(6)]
    time.sleep(0.8)
    nd = sum(c.done() for c in cs)
    time.sleep(2.5)
    pool.shutdown(wait=True)
    res.inj(accepted_bad=nd != 6 or len(ran) > 2)
    res.check(nd == 6 and len(ran) <= 2, f"queued ops expired={nd} ran={ran}")


def t_kill9(base, res, reps=200):
    # How many kills land in the middle of a write depends on the speed of the disk. Go on until enough of them did.
    torn_final = leftover_tmp_iters = verified_ok = rejected_epoch = it = 0
    while it < reps or (leftover_tmp_iters <= reps // 4 and it < reps * 5):
        root = mk_root(base, "k")
        seed = it + 1
        size = 12 * 1024 * 1024
        pr = subprocess.Popen([sys.executable, os.path.join(HERE, "_writer.py"), root, str(seed),
                               str(size), "-1", "kill"], stderr=subprocess.DEVNULL)
        t0 = time.time()
        while time.time() - t0 < 10:  # a tmp file exists => write in flight
            if tmps(root):
                break
            time.sleep(0.001)
        time.sleep(RNG.random() * 0.05)
        pr.send_signal(signal.SIGKILL)
        pr.wait()
        files = listfiles(root)
        if tmps(root):
            leftover_tmp_iters += 1
        n = len([f for f in files if f.endswith(".bin")]) + 40
        # (a) file layer alone (epoch check off): every final file must be fully valid
        ep_off = mk_store(root, use_epochs=False)
        for i in range(n):
            p = _writer.path_for(root, seed, i)
            if not os.path.exists(p):
                continue
            dest, exc = get(ep_off, p, size, nops=2)
            if exc is None:
                if bytes(dest) == _writer.data_for(seed, i, size):
                    verified_ok += 1
                else:
                    res.bad += 1
            else:
                torn_final += 1
        # (b) with epochs: nothing from the killed epoch may be served
        ep_on = mk_store(root)
        n_srv = 0
        for i in range(n):
            p = _writer.path_for(root, seed, i)
            if not os.path.exists(p):
                continue
            dest, exc = get(ep_on, p, size, nops=2)
            if exc is None:
                n_srv += 1
            else:
                rejected_epoch += 1
        res.inj(accepted_bad=n_srv > 0)
        shutil.rmtree(root, ignore_errors=True)
        it += 1
    res.check(torn_final == 0, f"{torn_final} final files failed verification (atomicity broken)")
    res.notes.append(f"reps={it} iterations_with_leftover_tmp={leftover_tmp_iters} "
                     f"final_files_ok_with_epoch_check_off={verified_ok} torn_final={torn_final} "
                     f"files_rejected_by_epoch={rejected_epoch}")
    res.check(leftover_tmp_iters > reps // 4, "too few iterations killed mid-write (test too weak)")


def t_epochs(base, res):
    for it in range(50):  # unclean exit => files ignored
        root = mk_root(base, "e")
        subprocess.run([sys.executable, os.path.join(HERE, "_writer.py"), root, str(it), "2000", "20", "exit"], check=True)
        st = mk_store(root)
        for i in range(20):
            dest, exc = get(st, _writer.path_for(root, it, i), 2000, nops=1)
            judge(res, dest, exc)
        res.check(any(n.endswith(".bad") for n in os.listdir(os.path.join(root, ".nvmekv", "epochs"))), "no .bad marker")
        shutil.rmtree(root, ignore_errors=True)
    root = mk_root(base, "e")  # clean exit => files served
    subprocess.run([sys.executable, os.path.join(HERE, "_writer.py"), root, "5", "2000", "20", "clean"], check=True)
    st = mk_store(root)
    ok = sum(get(st, _writer.path_for(root, 5, i), 2000, nops=1)[1] is None for i in range(20))
    res.check(ok == 20, f"clean epoch files served: {ok}/20")
    root = mk_root(base, "e")  # 4 'ranks' init in parallel: nobody poisons anybody
    stores = []
    ths = [threading.Thread(target=lambda: stores.append(mk_store(root))) for _ in range(4)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    res.check(len(stores) == 4 and all(s.enabled for s in stores), "parallel init disabled a store")
    put(stores[0], bpath(root, 1), pay(1, 1000))
    res.check(all(get(s, bpath(root, 1), 1000)[1] is None for s in stores), "live peer's file not readable")
    res.check(not [n for n in os.listdir(stores[0].epoch.dir) if n.endswith(".bad")], "live peer marked bad")
    pr = subprocess.Popen([sys.executable, os.path.join(HERE, "_writer.py"), root, "9", "2000", "-1", "kill"])
    time.sleep(0.8)  # late peer starts while a writer in another process is alive
    late = mk_store(root)
    n_ok = sum(get(late, _writer.path_for(root, 9, i), 2000, nops=1)[1] is None
               for i in range(5) if os.path.exists(_writer.path_for(root, 9, i)))
    pr.kill()
    pr.wait()
    res.check(n_ok >= 1, "live writer's files must be readable by a peer")
    shutil.rmtree(root, ignore_errors=True)


def t_sentinel(base, res):
    def check(root, store, label):
        before = sorted(listfiles(root))
        w = put(store, bpath(root, 1), pay(1, 500))
        dest, exc = get(store, bpath(root, 1), 500)
        bad = store.enabled or w is not False or not isinstance(exc, DisabledError) or before != sorted(listfiles(root))
        res.inj(accepted_bad=bad)
        if bad:
            res.notes.append(f"{label}: enabled={store.enabled} w={w} exc={exc}")
    for k in range(10):  # missing root: must not be created
        r = os.path.join(base, f"nonexist{k}")
        s = mk_store(r)
        w = put(s, bpath(r, 1), pay(1, 500))
        res.inj(accepted_bad=s.enabled or os.path.exists(r) or w is not False)
        res.check(s.disabled_reason is not None, "missing root not disabled")
    for k in range(10):  # exists, no sentinel (wrong filesystem)
        r = tempfile.mkdtemp(prefix="nos", dir=base)
        check(r, mk_store(r), "no sentinel")
        res.check(not os.path.exists(os.path.join(r, ".nvmekv")), ".nvmekv created on unsentineled root")
    for k in range(5):
        r = mk_root(base, "wv", vol="other")
        check(r, mk_store(r), "wrong volume")
    for k in range(5):
        r = mk_root(base, "nv")
        check(r, mk_store(r, expect_volume_id=None), "no expected volume")
    for k in range(5):
        r = mk_root(base, "nw", ns={})
        check(r, mk_store(r), "no weights/image anywhere")
    for k in range(5):
        r = mk_root(base, "cs")
        raw_write(os.path.join(r, sb.SENTINEL_NAME), b"{not json")
        check(r, mk_store(r), "corrupt sentinel")
    r = mk_root(base, "fu")
    sb.write_sentinel(r, {"volume_id": VOL, "fs_uuid": "00000000-dead", "ns": {"weights_fp": "a", "image_id": "b"}})
    if sb.get_fs_uuid(r) is not None:
        check(r, mk_store(r), "fs uuid mismatch")
    else:
        res.notes.append("fs UUID not determinable on this host: uuid-mismatch case not testable")
    r = mk_root(base, "pc")  # incomplete coverage must never create a file
    s = mk_store(r)
    for ops in ([(10, 90)], [(0, 40), (50, 50)], [(0, 60), (50, 50)], []):
        w = s.write_file(bpath(r, 3), ops, lambda i, v: None)
        res.inj(accepted_bad=w is not False or os.path.exists(bpath(r, 3)))
    res.check(not s.tainted and s.enabled, "partial writes must not trip anything")


def t_janitor_init(base, res):
    root = mk_root(base, "j")
    a = mk_store(root)
    foreign = mk_store(root, weights_fp="OTHER")
    keepers = []
    for i in range(30):
        p = bpath(root, i)
        put(a, p, pay(i, 5000))
        keepers.append(p)
    for i in range(30, 40):
        put(foreign, bpath(root, i), pay(i, 5000))
    junk = bpath(root, 77)
    raw_write(junk, b"garbage" * 50)
    old_tmp = bpath(root, 78) + "_x.tmp"
    raw_write(old_tmp, b"x")
    os.utime(old_tmp, (0, 0))
    new_tmp = bpath(root, 79) + "_y.tmp"
    raw_write(new_tmp, b"x")
    other = os.path.join(root, "m_abc_r0", "config.json")
    raw_write(other, b"{}")
    cmd = [sys.executable, os.path.join(ROOT, "tools", "janitor.py"), "--root", root, "--expect-volume-id", VOL]
    n0 = len(listfiles(root))
    r = subprocess.run(cmd, capture_output=True, text=True)
    res.check(r.returncode == 0 and len(listfiles(root)) == n0, "dry-run must not delete")
    r = subprocess.run(cmd + ["--apply"], capture_output=True, text=True)
    res.check(not os.path.exists(junk) and not os.path.exists(old_tmp) and os.path.exists(new_tmp)
              and os.path.exists(other), f"janitor classification wrong: {r.stdout}")
    res.check(all(os.path.exists(p) for p in keepers), "janitor removed valid files")
    res.check(all(not os.path.exists(bpath(root, i)) for i in range(30, 40)), "foreign not removed")
    r = subprocess.run(cmd + ["--apply", "--max-bytes", str(10 * (5000 + HDR_SIZE)), "--target-fraction", "1.0"],
                       capture_output=True, text=True)
    left = [p for p in keepers if os.path.exists(p)]
    res.check(len(left) == 10, f"capacity limit left {len(left)} files: {r.stdout}")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "janitor.py"), "--root", root, "--expect-volume-id", "nope", "--apply"],
                       capture_output=True, text=True)
    res.check(r.returncode == 2, "janitor must refuse wrong volume")
    w = os.path.join(base, "weights")
    os.makedirs(w)
    raw_write(os.path.join(w, "a.safetensors"), os.urandom(100000))
    raw_write(os.path.join(w, "config.json"), b"{}")
    init = os.path.join(ROOT, "tools", "nvmekv-init.py")
    cache = os.path.join(base, "wc.json")
    fp = [sys.executable, init, "fingerprint", "--weights-dir", w, "--cache", cache]
    r1 = subprocess.run(fp, capture_output=True, text=True)
    r2 = subprocess.run(fp, capture_output=True, text=True)
    res.check(r1.stdout == r2.stdout and "newly_hashed=0" in r2.stderr and "newly_hashed=2" in r1.stderr,
              f"cache: {r1.stderr} {r2.stderr}")
    raw_write(os.path.join(w, "a.safetensors"), os.urandom(100000))
    r3 = subprocess.run(fp, capture_output=True, text=True)
    res.check(r3.stdout != r1.stdout and "newly_hashed=1" in r3.stderr, "weights change not detected")
    nr = os.path.join(base, "no_such_mount")
    r = subprocess.run([sys.executable, init, "init", "--root", nr], capture_output=True, text=True)
    res.check(r.returncode != 0 and not os.path.exists(nr), "init created root without --create-root")
    nr2 = tempfile.mkdtemp(prefix="init", dir=base)
    r = subprocess.run([sys.executable, init, "init", "--root", nr2, "--weights-dir", w, "--image-id", "sha256:abc",
                        "--volume-id", "vv"], capture_output=True, text=True)
    s = mk_store(nr2, expect_volume_id="vv")
    res.check(r.returncode == 0 and s.enabled, f"init+store: {r.stdout}{r.stderr} {s.disabled_reason}")


def t_backend_class(base, res):
    try:
        import torch  # noqa
        import vllm.v1.kv_offload.fs.worker  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_backend as m
    from vllm.v1.kv_offload.fs.worker import FileOp

    class FM:
        pass
    root = mk_root(base)
    cfg = {"nvmekv_expect_volume_id": VOL, "nvmekv_io_threads": 2}
    be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=torch.device("cpu"),
                         kv_caches=None, root_dir=root, extra_config=cfg)
    res.check(be._store.enabled, "backend store disabled")
    mem = {1000 + i: bytearray(pay(i, 2048)) for i in range(4)}
    be._d2h = lambda op, view: view.__setitem__(slice(None), mem[op.device_ptr])
    be._h2d = lambda op, view: mem[op.device_ptr].__setitem__(slice(None), view)
    p = bpath(root, 1)
    be.write_block(p, [FileOp(1000, 2048, 0), FileOp(1001, 2048, 2048)])
    mem[1000][:] = b"\0" * 2048
    mem[1001][:] = b"\0" * 2048
    be.read_block(p, [FileOp(1000, 2048, 0), FileOp(1001, 2048, 2048)])
    res.check(bytes(mem[1000]) == pay(0, 2048) and bytes(mem[1001]) == pay(1, 2048), "backend round trip")
    raw = bytearray(file_bytes(p))
    raw[500] ^= 1
    raw_write(p, bytes(raw))
    mem[1002][:] = b"\xAA" * 2048
    try:
        be.read_block(p, [FileOp(1002, 2048, 0), FileOp(1003, 2048, 2048)])
        res.inj(accepted_bad=True)
    except KVFileError:
        res.inj(accepted_bad=mem[1002] != bytearray(b"\xAA" * 2048))
    be.wait(set())
    be.shutdown()
    d = os.path.join(root, ".nvmekv", "epochs")
    res.check(any(n.endswith(".clean") for n in os.listdir(d)), "shutdown_backend did not write clean marker")
    be2 = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=torch.device("cpu"), kv_caches=None,
                          root_dir=os.path.join(base, "nope"), extra_config=cfg)
    res.check(not be2._store.enabled and not os.path.exists(os.path.join(base, "nope")), "disabled init")
    be2.shutdown()


# ------------------------------------------------- regression tests (review round 2)
PY = sys.executable
WRITER = os.path.join(HERE, "_writer.py")


def t_epoch_race(base, res, iters=100):
    """Finding 1: 4 'ranks' start at the same instant after a crash; none may
    trust the dead (unclean) epoch's file."""
    for it in range(iters):
        root = mk_root(base, "er")
        subprocess.run([PY, WRITER, root, str(it), "2000", "1", "exit"], check=True)
        p = _writer.path_for(root, it, 0)
        barrier = threading.Barrier(4)
        out = []

        def worker():
            barrier.wait()
            st = mk_store(root)
            out.append(get(st, p, 2000, nops=1))
            stores.append(st)
        stores = []
        ths = [threading.Thread(target=worker) for _ in range(4)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        for st in stores:  # release fds / locks (suite runs hundreds of stores)
            st.epoch.abandon()
        res.check(len(out) == 4, "worker died")
        for dest, exc in out:
            judge(res, dest, exc)
        shutil.rmtree(root, ignore_errors=True)


def t_epoch_revalidate(base, res, iters=20):
    """Finding 2: a peer that was alive (and trusted) and then gets SIGKILLed
    must be distrusted at the very next read, including files it wrote later."""
    for it in range(iters):
        root = mk_root(base, "ev")
        pr = subprocess.Popen([PY, WRITER, root, str(it), "2000", "-1", "kill"])
        try:
            p0 = _writer.path_for(root, it, 0)
            t0 = time.time()
            while not os.path.exists(p0) and time.time() - t0 < 10:
                time.sleep(0.01)
            b = mk_store(root)
            d, exc = get(b, p0, 2000, nops=1)
            res.check(exc is None, "live peer's file must be readable")
            res.check(len(getattr(b.epoch, "alive", [1])) >= 1, "live peer not tracked as alive")
            time.sleep(0.05)  # peer keeps writing
        finally:
            pr.kill()
            pr.wait()
        i = 0
        while os.path.exists(_writer.path_for(root, it, i)):
            dest, exc = get(b, _writer.path_for(root, it, i), 2000, nops=1)
            judge(res, dest, exc)
            i += 1
        b.epoch.abandon()
        res.check(i >= 1, "no files to judge")
        shutil.rmtree(root, ignore_errors=True)


def t_mount_recheck(base, res):
    """Finding 3: the sentinel/device identity is re-checked on every write and read."""
    def fresh(name):
        root = mk_root(base, name)
        st = mk_store(root)
        p = bpath(root, 1)
        put(st, p, pay(1, 1000))
        res.check(get(st, p, 1000)[1] is None, f"{name}: baseline read")
        return root, st, p

    def refused(root, st, p, what):
        p2 = bpath(root, 2, g=1)
        dirs_before = sorted(listfiles(root))
        r = st.write_file(p2, [(0, 1000)], lambda i, v: v.__setitem__(slice(None), pay(2, 1000)))
        res.inj(accepted_bad=bool(r) or os.path.exists(os.path.dirname(p2)))
        try:
            st.write_file(p2, [(0, 1000)], lambda i, v: None, strict=True)
            res.inj(accepted_bad=True)
        except DisabledError:
            res.inj()
        dest, exc = get(st, p, 1000)
        res.check(isinstance(exc, DisabledError) and untouched(dest), f"{what}: read must be refused")
        res.check(sorted(listfiles(root)) == dirs_before, f"{what}: files created/changed after refusal")
        st.clean_shutdown()
        ed = os.path.join(root, ".nvmekv", "epochs")
        res.check(not os.path.isdir(ed) or not [n for n in os.listdir(ed) if n.endswith(".clean")],
                  f"{what}: clean marker written to a lost mount")

    root, st, p = fresh("m1")  # (a) mount dropped: sentinel gone
    os.unlink(os.path.join(root, sb.SENTINEL_NAME))
    refused(root, st, p, "sentinel removed")
    root, st, p = fresh("m2")  # (b) another volume's sentinel
    sb.write_sentinel(root, {"volume_id": "other-volume", "fs_uuid": None, "ns": {}})
    refused(root, st, p, "foreign sentinel")
    root, st, p = fresh("m3")  # (c) re-written sentinel of the same volume stays valid
    sb.write_sentinel(root, {"volume_id": VOL, "fs_uuid": None, "ns": {"weights_fp": "w1", "image_id": "img1"}})
    p3 = bpath(root, 3)
    res.check(put(st, p3, pay(3, 500)) is True and get(st, p3, 500)[1] is None, "re-written same-volume sentinel rejected")
    root, st, p = fresh("m4")  # (d) root swapped for a fresh empty directory
    os.rename(root, root + ".old")
    os.mkdir(root)
    refused(root, st, p, "root replaced")
    res.check(os.listdir(root) == [], "files created in the replacement directory")
    root, st, p = fresh("m5")  # (e) different device
    st.guard.root_dev = -1
    refused(root, st, p, "device changed")
    root, st, p = fresh("m6")  # (f) mount drops DURING a write: nothing is published
    real = os.fsync
    state = {"n": 0}

    def fsync_then_drop(fd):
        real(fd)
        state["n"] += 1
        if state["n"] == 1:
            os.unlink(os.path.join(root, sb.SENTINEL_NAME))
    os.fsync = fsync_then_drop
    p6 = bpath(root, 6, g=2)
    try:
        st.write_file(p6, [(0, 700)], lambda i, v: v.__setitem__(slice(None), pay(6, 700)))
        res.inj(accepted_bad=True)
    except KVFileError:
        res.inj(accepted_bad=os.path.exists(p6))
    finally:
        os.fsync = real
    res.check(not tmps(root), "tmp left behind after mid-write mount loss")


def vcheck(ver, p):
    ver._health_at = 0.0
    return ver.check_path(p)


def mk_verifier(root, **kw):
    kw.setdefault("layout_recheck_s", 0.0)
    kw.setdefault("scan_interval_s", 0.0)
    return sb.LookupVerifier(root, expect_volume_id=VOL, weights_fp=None, image_id=None, **kw)


def publish_layout(root, st, fm):
    """Publish the worker prefix like SafeFSBackend does (manager tests)."""
    fields = getattr(fm, "fields", {})
    sha = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    sb.write_layout(root, st.epoch.id, os.getpid(),
                    f"{fm.base_path}_r{fm.rank}", sha)


def t_lookup_verifier(base, res):
    """Finding 4 (scheduler side, CPU): lookups hit only for files a worker accepts."""
    root = mk_root(base, "lv")
    st = mk_store(root, breaker_max=3)
    ver = mk_verifier(root)
    res.check(ver.disabled_reason is None, f"verifier disabled: {ver.disabled_reason}")
    good = bpath(root, 1)
    put(st, good, pay(1, 3000))
    res.check(vcheck(ver, good), "valid file must be a lookup hit")
    res.check(not vcheck(ver, bpath(root, 99)), "missing file must miss")
    raw = file_bytes(good)

    def variant(name, mutate, i):
        q = bpath(root, i)
        raw_write(q, mutate(raw, q))
        ok = vcheck(ver, q)
        res.inj(accepted_bad=ok)
        if ok:
            res.notes.append(f"lookup accepted: {name}")
    # corrupt header bits, truncation, trailing garbage, zero file
    for k in range(100):
        pos = RNG.randrange(0, HDR_SIZE)
        variant("hdr-flip", lambda r, q, pos=pos: r[:pos] + bytes([r[pos] ^ (1 << RNG.randrange(8))]) + r[pos + 1:], 1000 + k)
    variant("trunc", lambda r, q: r[:-1], 2000)
    variant("trunc-hdr", lambda r, q: r[:60], 2001)
    variant("garbage", lambda r, q: r + b"x", 2002)
    variant("zeros", lambda r, q: bytes(len(r)), 2003)
    # wrong group / wrong block hash (file copied under another name)
    variant("wrong-group", lambda r, q: r, 2004)  # same bytes, different hash name -> hash mismatch
    other = bpath(root, 1, g=3)
    raw_write(other, raw)
    res.inj(accepted_bad=vcheck(ver, other))
    # foreign namespace (other extra_ns)
    st2 = mk_store(root, extra_ns="other")
    fp = bpath(root, 3000)
    put(st2, fp, pay(1, 3000))
    res.inj(accepted_bad=vcheck(ver, fp))
    # unclean epoch
    subprocess.run([PY, WRITER, root, "7", "2000", "3", "exit"], check=True)
    for i in range(3):
        res.inj(accepted_bad=vcheck(ver, _writer.path_for(root, 7, i)))
    # payload corruption is not seen by the header check, but the load kills the file
    q = bpath(root, 4000)
    put(st, q, pay(4, 3000))
    bad = bytearray(file_bytes(q))
    bad[HDR_SIZE + 5] ^= 1
    raw_write(q, bytes(bad))
    res.check(vcheck(ver, q), "header-level check cannot see payload damage (documented)")
    dest, exc = get(st, q, 3000)
    res.check(isinstance(exc, KVFileError) and not os.path.exists(q), "load must reject and unlink")
    res.inj(accepted_bad=vcheck(ver, q))
    # breaker open on a live worker -> scheduler-side health goes down, lookups miss
    st3 = mk_store(root, breaker_max=3)
    live = bpath(root, 5000)
    put(st3, live, pay(5, 3000))
    res.check(vcheck(ver, live), "live peer file hit before breaker")
    for _ in range(3):
        st.breaker.record("write", "EIO")
    ed = os.path.join(root, ".nvmekv", "epochs")
    res.check(any(n.endswith(".disabled") for n in os.listdir(ed)), "no .disabled marker published")
    res.inj(accepted_bad=vcheck(ver, live))
    st.clean_shutdown()  # the disabled worker is gone -> healthy again
    res.check(vcheck(ver, live), "health did not recover after the disabled worker exited")
    # mount lost: permanent miss
    os.unlink(os.path.join(root, sb.SENTINEL_NAME))
    res.inj(accepted_bad=vcheck(ver, live))
    res.check(ver.disabled_reason is not None, "verifier not disabled after mount loss")
    # wrong volume at construction
    sb.write_sentinel(root, {"volume_id": "zzz", "fs_uuid": None, "ns": {}})
    res.check(mk_verifier(root).disabled_reason is not None, "verifier accepted a foreign volume")


def t_lookup_manager(base, res):
    """Finding 4 (container only): SafeFSOffloadingManager with real vllm classes."""
    try:
        import vllm.v1.kv_offload.fs.manager  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_spec as sp
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key

    class FM:
        def __init__(self, root):
            self.root = root
            self.base_path = f"{root}/m_abc"
            self.rank = 0
            self.fields = {"model_name": "m_abc"}

        def get_file_name(self, key):
            h = key[:-4].hex()
            g = int.from_bytes(key[-4:], "big")
            return f"{self.root}/m_abc_r0/{h[:3]}/{h[3:5]}_g{g}/{h}.bin"

    root = mk_root(base, "lm")
    st = mk_store(root, breaker_max=3)
    fm = FM(root)
    publish_layout(root, st, fm)
    ver = mk_verifier(root)
    mgr = sp.SafeFSOffloadingManager(fm, 100, ver, recheck_s=0.0)
    ctx = ReqContext(req_id="r1")

    def key(i, g=0):
        return make_offload_key(hashlib.blake2b(f"k{i}".encode(), digest_size=32).digest(), g)

    def look(k, ctx=ctx):
        for _ in range(60):
            r = mgr.lookup(k, ctx)
            mgr.on_schedule_end(None)
            if r is not LookupResult.RETRY:
                return r
            time.sleep(0.05)
        return LookupResult.RETRY
    k1, k2, k3 = key(1), key(2), key(3)
    put(st, fm.get_file_name(k1), pay(1, 2000))
    put(st, fm.get_file_name(k2), pay(2, 2000))
    ver._health_at = 0
    res.check(look(k1) is LookupResult.HIT, "valid file must hit")
    res.check(look(k3, ReqContext(req_id="r3")) is LookupResult.MISS, "absent file must miss")
    # corrupt file: probe must MISS (stock manager would say HIT)
    p2 = fm.get_file_name(k2)
    b = bytearray(file_bytes(p2))
    b[20] ^= 1
    raw_write(p2, bytes(b))
    time.sleep(0.3)
    r = look(k2, ReqContext(req_id="r2"))
    res.inj(accepted_bad=r is not LookupResult.MISS)
    # indexed key whose file went bad afterwards leaves the index and misses
    mgr.complete_store([k1], ReqContext(req_id="r4"), trigger=None, success=True)
    res.check(k1 in mgr._index, "stored key not remembered")
    p1 = fm.get_file_name(k1)
    b = bytearray(file_bytes(p1))
    b[HDR_SIZE - 3] ^= 4
    raw_write(p1, bytes(b))
    time.sleep(0.3)
    res.inj(accepted_bad=mgr.lookup(k1, ctx) is not LookupResult.MISS)
    res.check(k1 not in mgr._index, "bad key stayed in the index")
    # failed store is not remembered
    mgr.complete_store([k3], ReqContext(req_id="r5"), trigger=None, success=False)
    res.check(k3 not in mgr._index, "failed store remembered")
    # unhealthy (breaker open on a live worker): miss + nothing to store
    ok = key(10)
    put(st, fm.get_file_name(ok), pay(10, 2000))
    st_other = mk_store(root, breaker_max=2)
    for _ in range(2):
        st_other.breaker.record("write", "EIO")
    time.sleep(0.3)
    res.inj(accepted_bad=mgr.lookup(ok, ctx) is not LookupResult.MISS)
    out = mgr.prepare_store([key(11)], ctx, trigger=None)
    res.check(out is not None and out.keys_to_store == [], "prepare_store must offer no keys when unhealthy")
    mgr.shutdown()


def t_staging_and_copy_errors(base, res):
    """Finding 5 (c)+(d): bounded staging, copy errors reach the breaker (CPU)."""
    root = mk_root(base, "sg")
    calls = []

    def factory(n):
        calls.append(n)
        return bytearray(n)
    st = mk_store(root, staging_factory=factory, staging_bytes=64 * 1024, staging_slots=3, op_timeout=0.5)
    res.check(calls == [64 * 1024] * 3, f"pool must be allocated once at init: {calls}")
    errs = []

    def work(t):
        try:
            for j in range(15):
                i = t * 100 + j
                p = bpath(root, i)
                put(st, p, pay(i, 4096), nops=2)
                d, e = get(st, p, 4096, nops=2)
                if e is not None or bytes(d) != pay(i, 4096):
                    errs.append((i, e))
        except Exception as e:
            errs.append(e)
    ths = [threading.Thread(target=work, args=(t,)) for t in range(12)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    res.check(not errs, f"concurrent ops through 3 slots failed: {errs[:2]}")
    res.check(len(calls) == 3, f"staging grew under load: {len(calls)} allocations")
    p = bpath(root, 7777)  # oversize: refused, nothing written
    try:
        put(st, p, pay(1, 100 * 1024), nops=1)
        res.inj(accepted_bad=True)
    except KVFileError:
        res.inj(accepted_bad=os.path.exists(p) or bool(tmps(root)))
    held = [st.pool.acquire(10, 1) for _ in range(3)]  # exhaust the pool
    [h.__enter__() for h in held]
    t0 = time.time()
    try:
        put(st, bpath(root, 8888), pay(1, 1000))
        res.inj(accepted_bad=True)
    except KVFileError:
        res.inj()
    res.check(time.time() - t0 < 3, "exhausted pool must fail fast, not hang")
    [h.__exit__(None, None, None) for h in held]
    # RuntimeError from the copy callback (e.g. 'libcudart not found') opens the breaker
    root2 = mk_root(base, "sg2")
    st2 = mk_store(root2, breaker_max=3)
    good = bpath(root2, 1)
    put(st2, good, pay(1, 2000))

    def boom(i, v):
        raise RuntimeError("libcudart not found")
    for _ in range(3):
        try:
            st2.read_file(good, [(0, 2000)], boom)
            res.inj(accepted_bad=True)
        except KVFileError:
            res.inj()
    res.check(os.path.exists(good), "a device-copy failure must not delete a valid file")
    res.check(not st2.enabled, "breaker did not open on repeated RuntimeError copies")
    res.check(any(n.endswith(".disabled") for n in os.listdir(st2.epoch.dir)), "no .disabled marker")
    try:
        st2.read_file(good, [(0, 2000)], lambda i, v: None)
        res.inj(accepted_bad=True)
    except DisabledError:
        res.inj()
    res.check(st2.write_file(bpath(root2, 2), [(0, 10)], boom) is False, "write after breaker must be refused")
    root3 = mk_root(base, "sg3")
    st3 = mk_store(root3, breaker_max=3)
    for k in range(3):
        try:
            st3.write_file(bpath(root3, k), [(0, 100)], boom)
            res.inj(accepted_bad=True)
        except KVFileError:
            res.inj(accepted_bad=bool([f for f in listfiles(root3) if f.endswith((".tmp", ".bin"))]))
    res.check(not st3.enabled, "breaker did not open on repeated RuntimeError in write copies")


def t_backend_failclosed(base, res):
    """Finding 4+5 (container only): strict stores, fail-closed GPU init, no CUDA touched."""
    try:
        import torch  # noqa
        import vllm.v1.kv_offload.fs.worker  # noqa
        import types
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_backend as m
    from vllm.v1.kv_offload.fs.worker import FileOp
    cfg = {"nvmekv_expect_volume_id": VOL, "nvmekv_io_threads": 2}

    class FM:
        pass
    root = mk_root(base, "bf")
    be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=torch.device("cpu"),
                         kv_caches=None, root_dir=root, extra_config=cfg)
    mem = {1: bytearray(pay(1, 512))}
    be._d2h = lambda op, view: view.__setitem__(slice(None), mem[op.device_ptr])
    p = bpath(root, 1)
    be.write_block(p, [FileOp(1, 512, 0)])
    be._store._disable("test")
    try:
        be.write_block(bpath(root, 2), [FileOp(1, 512, 0)])
        res.inj(accepted_bad=True)  # silent 'success' for a file that was not written
    except KVFileError:
        res.inj()
    be.shutdown()
    # partial coverage must be a failed store too
    be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=torch.device("cpu"),
                         kv_caches=None, root_dir=mk_root(base, "bf2"), extra_config=cfg)
    be._d2h = lambda op, view: None
    try:
        be.write_block(bpath(be._store.root, 3), [FileOp(1, 512, 100)])
        res.inj(accepted_bad=True)
    except KVFileError:
        res.inj()
    be.shutdown()
    # fake 'cuda' device (nothing touches CUDA): pinned allocation failure -> disabled, no raise
    dev = types.SimpleNamespace(type="cuda", index=0)
    real_f = m._pinned_factory
    m._pinned_factory = lambda n: (_ for _ in ()).throw(RuntimeError("no pinned memory"))
    try:
        be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=dev, kv_caches=None,
                             root_dir=mk_root(base, "bf3"), extra_config=dict(cfg, nvmekv_staging_bytes=4096))
        res.inj(accepted_bad=be._store.enabled)
        res.check(be._copy is None, "copy path created although the backend is disabled")
        be.shutdown()
        # self-test failure -> disabled; self-test ok -> pool sized from kv_caches
        m._pinned_factory = lambda n: bytearray(n)
        real_st = m.SafeFSBackend._selftest
        m.SafeFSBackend._selftest = lambda self: (_ for _ in ()).throw(RuntimeError("selftest boom"))
        be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=dev, kv_caches=None,
                             root_dir=mk_root(base, "bf4"), extra_config=dict(cfg, nvmekv_staging_bytes=4096))
        res.inj(accepted_bad=be._store.enabled)
        res.check("self-test" in (be._store.disabled_reason or ""), "reason missing")
        be.shutdown()
        m.SafeFSBackend._selftest = lambda self: None
        kvc = types.SimpleNamespace(group_data_refs=[[types.SimpleNamespace(page_size_bytes=1000, mapping=None)] * 2,
                                                     [types.SimpleNamespace(page_size_bytes=500, mapping=None)]])
        be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=2, device=dev, kv_caches=kvc,
                             root_dir=mk_root(base, "bf5"), extra_config=dict(cfg, nvmekv_staging_slots=4))
        res.check(be._store.enabled and be._store.pool is not None
                  and be._store.pool.slot_bytes == 2 * 2 * 1000 + sb.HDR_SIZE and be._store.pool.slots == 4,
                  f"pool sizing wrong: {be._store.pool and (be._store.pool.slots, be._store.pool.slot_bytes)}")
        be.shutdown()
        be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=2, device=dev, kv_caches=kvc,
                             root_dir=mk_root(base, "bf6"), extra_config=dict(cfg, nvmekv_pinned_budget_bytes=1000))
        res.inj(accepted_bad=be._store.enabled)  # budget too small for 2 slots: disabled
        be.shutdown()
    finally:
        m._pinned_factory = real_f
        m.SafeFSBackend._selftest = real_st


# ------------------------------------------------- round 2 (blocker/major findings)
import inspect  # noqa: E402

_SUBMIT_KW = set(inspect.signature(submit_timed).parameters)


def _epdir(root):
    return os.path.join(root, ".nvmekv", "epochs")


def _markers(root, kind):
    return [n for n in os.listdir(_epdir(root)) if n.endswith("." + kind)]


def t_late_copy_after_timeout(base, res):
    """R2-1: an h2d copy already in flight when the op timeout passes must never
    land in a destination the engine has already reclaimed (commit point)."""
    root = mk_root(base, "lc")
    st = mk_store(root, op_timeout=0.3)
    p = bpath(root, 1)
    put(st, p, pay(1, 4000))
    kw = {"stall_timeout": 30.0} if "stall_timeout" in _SUBMIT_KW else {}
    for it in range(12):
        pool = ThreadPoolExecutor(2)
        dest = bytearray(b"\xAA" * 4000)

        def out(i, v):
            time.sleep(0.8)  # stalled DMA: outlives the 0.3 s op timeout
            dest[:] = v
        comp = submit_timed(pool, st.read_file, p, [(0, 4000)], out, timeout=0.3,
                            breaker=st.breaker, label="lc", **kw)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 4 and not comp.done():
            time.sleep(0.01)
        # the engine considers the destination free the moment done() is reported
        dest[:] = b"\x5A" * 4000
        time.sleep(1.2)  # a late copy (old code) lands here
        res.inj(accepted_bad=(dest != bytearray(b"\x5A" * 4000)))
        pool.shutdown(wait=True)
    # a delivery that outlives the stall limit: never reported done, breaker trips,
    # the scheduler is told (.disabled), and the late copy is still not a surprise
    root2 = mk_root(base, "lc2")
    s2 = mk_store(root2, op_timeout=0.2, breaker_max=50)
    p2 = bpath(root2, 1)
    put(s2, p2, pay(2, 4000))
    gate = threading.Event()
    dest = bytearray(b"\xAA" * 4000)
    kw = ({"stall_timeout": 0.4, "on_stall": s2.on_copy_stall}
          if "on_stall" in _SUBMIT_KW else {})
    pool = ThreadPoolExecutor(2)

    def out2(i, v):
        gate.wait(10)
        dest[:] = v
    comp = submit_timed(pool, s2.read_file, p2, [(0, 4000)], out2, timeout=0.2,
                        breaker=s2.breaker, label="stall", **kw)
    time.sleep(1.2)
    done_early = comp.done()
    res.inj(accepted_bad=done_early)
    res.check(not done_early, "a stalled delivery was reported as done (destination reusable)")
    res.check(s2.breaker.is_open, "breaker did not trip on a stalled device copy")
    res.check(bool(_markers(root2, "disabled")), "stall not published (.disabled)")
    gate.set()
    t0 = time.monotonic()
    while not comp.done() and time.monotonic() - t0 < 3:
        time.sleep(0.01)
    res.check(comp.done(), "completion never finished after the copy returned")
    pool.shutdown(wait=True)
    # stall_action=abort terminates the process (here: recorded instead of os._exit)
    root3 = mk_root(base, "lc3")
    s3 = mk_store(root3, op_timeout=0.2, breaker_max=50)
    s3.stall_action = "abort"
    hit = []
    s3._abort = lambda: hit.append(1)
    p3 = bpath(root3, 1)
    put(s3, p3, pay(3, 1000))
    gate = threading.Event()
    pool = ThreadPoolExecutor(2)
    comp = submit_timed(pool, s3.read_file, p3, [(0, 1000)], lambda i, v: gate.wait(10), timeout=0.2,
                        breaker=s3.breaker, label="abort",
                        **({"stall_timeout": 0.3, "on_stall": s3.on_copy_stall}
                           if "on_stall" in _SUBMIT_KW else {}))
    time.sleep(0.9)
    comp.done()
    res.inj(accepted_bad=not hit)
    gate.set()
    pool.shutdown(wait=True)


def t_peer_taint_after_trust(base, res, iters=30):
    """R2-2: a peer cached as alive/clean that taints itself later (.bad /
    .disabled, also after .clean) must lose the trust of every rank at once."""
    for it in range(iters):
        # (a) alive peer taints itself
        root = mk_root(base, "pt")
        w = mk_store(root)
        r = mk_store(root)
        ver = mk_verifier(root)
        p = bpath(root, 1)
        put(w, p, pay(1, 2000))
        d, e = get(r, p, 2000)
        res.check(e is None and vcheck(ver, p), "live peer's file must be readable before the taint")
        w._taint("injected fsync failure")
        res.inj(accepted_bad=vcheck(mk_verifier(root), p))
        res.inj(accepted_bad=vcheck(ver, p))
        d, e = get(r, p, 2000)
        judge(res, d, e)
        w.epoch.abandon()
        r.epoch.abandon()
        # (b) clean peer, .bad written late
        root = mk_root(base, "pt")
        w = mk_store(root)
        r = mk_store(root)
        p = bpath(root, 1)
        put(w, p, pay(1, 2000))
        w.clean_shutdown()
        d, e = get(r, p, 2000)
        res.check(e is None, "clean peer's file must be readable before the late taint")
        sb._touch_synced(os.path.join(_epdir(root), f"{w.epoch.id:016x}.bad"))
        d, e = get(r, p, 2000)
        judge(res, d, e)
        r.epoch.abandon()
        # (c) .disabled only (written before .bad), alive peer
        root = mk_root(base, "pt")
        w = mk_store(root)
        r = mk_store(root)
        p = bpath(root, 1)
        put(w, p, pay(1, 2000))
        d, e = get(r, p, 2000)
        res.check(e is None, "live peer's file must be readable")
        w.epoch.mark_self_disabled()
        d, e = get(r, p, 2000)
        judge(res, d, e)
        w.epoch.abandon()
        r.epoch.abandon()


def t_liveness_fd_exhaustion(base, res, iters=30):
    """R2-3: when the liveness probe itself fails (EMFILE) a peer is NOT trusted
    on the strength of an old 'alive' verdict."""
    for it in range(iters):
        root = mk_root(base, "fx")
        w = mk_store(root)
        r = mk_store(root)
        p = bpath(root, 1)
        put(w, p, pay(1, 2000))
        d, e = get(r, p, 2000)
        res.check(e is None, "live peer's file must be readable")
        w.epoch.abandon()  # dies unclean: no marker
        hogs = []
        try:
            while True:
                hogs.append(os.open(os.devnull, os.O_RDONLY))
        except OSError:
            pass
        os.close(hogs.pop())  # exactly one fd left: the data file takes it
        try:
            d, e = get(r, p, 2000)
        finally:
            for fd in hogs:
                os.close(fd)
        judge(res, d, e)
        r.epoch.abandon()


def t_epoch_id_reuse(base, res):
    """R2-4: an epoch id is never reused: no stale .clean can vouch for an
    unclean run, and a live owner's .running is never replaced."""
    import secrets as _secrets
    real = _secrets.randbits

    def forced(first):
        used = []

        def f(k):
            if not used:
                used.append(1)
                return first
            return real(k)
        return f
    for mode in ("then-random", "always"):
        # dead CLEAN epoch X, new owner collides with X, dies unclean, a peer reads its file
        root = mk_root(base, "ri")
        d1 = mk_store(root)
        x = d1.epoch.id
        put(d1, bpath(root, 1), pay(1, 2000))
        d1.clean_shutdown()
        ino_clean = os.stat(os.path.join(_epdir(root), f"{x:016x}.clean")).st_ino
        _secrets.randbits = (forced(x) if mode == "then-random" else (lambda k: x))
        try:
            n = mk_store(root)
        finally:
            _secrets.randbits = real
        got_x = n.epoch is not None and n.epoch.id == x
        res.inj(accepted_bad=got_x)
        if n.enabled and n.epoch is not None:
            put(n, bpath(root, 2), pay(2, 2000))
            n.epoch.abandon()  # unclean death
            peer = mk_store(root)
            d, e = get(peer, bpath(root, 2), 2000)
            judge(res, d, e)
            peer.epoch.abandon()
        else:
            res.check(mode == "always", "random retry after a collision must give a fresh id")
            res.inj()
        res.check(os.stat(os.path.join(_epdir(root), f"{x:016x}.clean")).st_ino == ino_clean,
                  "stale .clean was touched")
        # live owner Y, newcomer collides with Y
        root = mk_root(base, "ri")
        w = mk_store(root)
        y = w.epoch.id
        ino_run = os.stat(os.path.join(_epdir(root), f"{y:016x}.running")).st_ino
        _secrets.randbits = (forced(y) if mode == "then-random" else (lambda k: y))
        try:
            n2 = mk_store(root)
        finally:
            _secrets.randbits = real
        res.inj(accepted_bad=(n2.epoch is not None and n2.epoch.id == y))
        res.inj(accepted_bad=os.stat(os.path.join(_epdir(root), f"{y:016x}.running")).st_ino != ino_run)
        probe = mk_store(root)
        put(w, bpath(root, 3), pay(3, 2000))
        d, e = get(probe, bpath(root, 3), 2000)
        res.check(e is None, "live owner no longer visible as alive after a colliding start")
        for s in (w, n2, probe):
            if s.epoch is not None:
                s.epoch.abandon()


def t_worker_disable_published(base, res):
    """R2-5: ANY worker-side disable (not only a breaker) is published, so the
    scheduler stops reporting hits for files this worker will refuse."""
    root = mk_root(base, "wd")
    w = mk_store(root)
    p = bpath(root, 1)
    put(w, p, pay(1, 2000))
    w.clean_shutdown()
    ver = mk_verifier(root)
    res.check(vcheck(ver, p), "valid file of a clean epoch must hit before the disable")
    s2 = mk_store(root)
    s2._disable("device copy self-test failed: RuntimeError: boom")  # as SafeFSBackend does
    res.check(bool(_markers(root, "disabled")), "disable not published (.disabled marker)")
    res.inj(accepted_bad=vcheck(ver, p))
    for _ in range(3):
        d, e = get(s2, p, 2000)
        judge(res, d, e)
        res.check(isinstance(e, DisabledError), "disabled worker must raise DisabledError")
    s2.epoch.abandon()
    # a mount-guard disable must NOT write markers to the (wrong) filesystem
    root2 = mk_root(base, "wd2")
    s3 = mk_store(root2)
    os.unlink(os.path.join(root2, sb.SENTINEL_NAME))
    s3._mount_ok()
    res.check(not s3.enabled and not _markers(root2, "disabled"), "mount-loss disable wrote a marker")
    s3.epoch.abandon()


def t_load_policy(base, res):
    """R2-6: kv_load_failure_policy != 'recompute' / sync loads are refused."""
    f = getattr(sb, "load_policy_problem", None)
    if f is None:
        res.inj(accepted_bad=True)
        res.notes.append("load_policy_problem missing: policy is not checked")
        return
    res.inj(accepted_bad=f("fail", {}) is None)
    res.inj(accepted_bad=f("recompute", {"sync_load_budget_bytes": 1 << 20}) is None)
    res.inj(accepted_bad=f("recompute", {"sync_load_budget_bytes": "4096"}) is None)
    res.check(f("recompute", {}) is None, "recompute must be accepted")
    res.check(f("recompute", {"sync_load_budget_bytes": 0}) is None, "sync budget 0 must be accepted")
    res.check(f(None, {}) is None, "unknown policy is a warning, not an error")


def t_lookup_no_hang(base, res):
    """R2-7: a FIFO or a wedged read can never hang the verifying lookup."""
    root = mk_root(base, "lh")
    st = mk_store(root)
    good = bpath(root, 1)
    put(st, good, pay(1, 3000))
    try:
        ver = mk_verifier(root, lookup_timeout=0.4)
    except TypeError:
        ver = mk_verifier(root)
    res.check(vcheck(ver, good), "valid file must hit")

    def call(fn, *a, limit=3.0):
        out = []
        t = threading.Thread(target=lambda: out.append(fn(*a)), daemon=True)
        t0 = time.monotonic()
        t.start()
        t.join(limit)
        return (out[0] if out else "HUNG"), time.monotonic() - t0
    # (a) FIFO at a block path
    fifo = bpath(root, 2)
    os.makedirs(os.path.dirname(fifo), exist_ok=True)
    os.mkfifo(fifo)
    try:
        v, dt = call(vcheck, ver, fifo)
        res.inj(accepted_bad=v is not False)
        res.check(v is False, f"lookup on a FIFO: {v} after {dt:.1f}s")
        dest = bytearray(b"\xAA" * 100)
        v, dt = call(lambda: get(st, fifo, 100)[1])
        res.inj(accepted_bad=not isinstance(v, KVFileError))
        res.check(isinstance(v, KVFileError), f"worker read of a FIFO: {v} after {dt:.1f}s")
    finally:
        try:
            wfd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)  # releases a blocked reader
            os.close(wfd)
        except OSError:
            pass
    # (b) header read that never returns (stalled NVMe)
    gate = threading.Event()
    real_pread = os.pread

    def stuck_pread(fd, n, off):
        if n == HDR_SIZE and off == 0 and not gate.is_set():
            gate.wait(8)
        return real_pread(fd, n, off)
    os.pread = stuck_pread
    try:
        ver._health_at = 0.0
        v, dt = call(ver.check_path, good)
        res.inj(accepted_bad=v is not False)
        res.check(v is False and dt < 2.5, f"wedged probe: {v} after {dt:.1f}s")
        v2, dt2 = call(ver.check_path, bpath(root, 1))
        res.check(v2 is False and dt2 < 1.0, f"second lookup while wedged: {v2} after {dt2:.1f}s")
    finally:
        gate.set()
        os.pread = real_pread
    t0 = time.monotonic()
    rec = False
    while time.monotonic() - t0 < 3:
        ver._health_at = 0.0
        if vcheck(ver, good):
            rec = True
            break
        time.sleep(0.1)
    res.check(rec, "verifier did not recover after the wedged probe returned")


def t_unlinkable_bad_file(base, res):
    """R2-8: a payload-bad file that cannot be unlinked still becomes a miss."""
    for variant in ("patched-unlink", "read-only-dir"):
        if variant == "read-only-dir" and os.geteuid() == 0:
            continue
        root = mk_root(base, "ub")
        st = mk_store(root, breaker_max=50)
        ver = mk_verifier(root)
        p = bpath(root, 1)
        put(st, p, pay(1, 4000))
        raw = bytearray(file_bytes(p))
        raw[HDR_SIZE + 7] ^= 1
        raw_write(p, bytes(raw))
        res.check(vcheck(ver, p), "header-level check cannot see payload damage (documented)")
        real_unlink = os.unlink
        reads = []
        real_preadv = os.preadv
        os.preadv = lambda *a, **k: (reads.append(1), real_preadv(*a, **k))[1]
        if variant == "patched-unlink":
            def no_unlink(path, *a, **k):
                if str(path) == p:
                    raise PermissionError(errno.EPERM, "immutable", str(path))
                return real_unlink(path, *a, **k)
            os.unlink = no_unlink
        else:
            os.chmod(os.path.dirname(p), 0o555)
        try:
            counts = []
            for k in range(3):
                reads.clear()
                dest, exc = get(st, p, 4000)
                judge(res, dest, exc)
                res.check(isinstance(exc, sb.CorruptFileError), f"load {k}: {exc!r}")
                counts.append(len(reads))
                res.check(os.path.exists(p), "file must still exist (could not be unlinked)")
                res.inj(accepted_bad=vcheck(ver, p))        # scheduler side
                res.inj(accepted_bad=vcheck(mk_verifier(root), p))
                res.inj(accepted_bad=st.check_header(p))   # writer side
            res.check(counts[1] == 0 and counts[2] == 0, f"payload re-read for a known-bad file: {counts}")
            res.check(len(st.breaker._ev) >= 1, "failed cleanup not counted toward the breaker")
        finally:
            os.unlink = real_unlink
            os.preadv = real_preadv
            if variant == "read-only-dir":
                os.chmod(os.path.dirname(p), 0o755)
        # a rewritten file (new instance) is trusted again
        os.unlink(p)
        put(st, p, pay(1, 4000))
        res.check(vcheck(ver, p), "a fresh file at the same path must hit again")
        d, e = get(st, p, 4000)
        res.check(e is None and bytes(d) == pay(1, 4000), "fresh file must load")


def t_manager_failed_load(base, res):
    """R2-8 (container only): a finished load re-verifies its keys at the next lookup."""
    try:
        import vllm.v1.kv_offload.fs.manager  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_spec as sp
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key

    class FM:
        def __init__(self, root):
            self.root = root
            self.base_path = f"{root}/m_abc"
            self.rank = 0
            self.fields = {"model_name": "m_abc"}

        def get_file_name(self, key):
            h = key[:-4].hex()
            g = int.from_bytes(key[-4:], "big")
            return f"{self.root}/m_abc_r0/{h[:3]}/{h[3:5]}_g{g}/{h}.bin"
    root = mk_root(base, "mf")
    st = mk_store(root, breaker_max=50)
    fm = FM(root)
    publish_layout(root, st, fm)
    ver = mk_verifier(root)
    mgr = sp.SafeFSOffloadingManager(fm, 100, ver, recheck_s=1000.0)  # no timed recheck
    ctx = ReqContext(req_id="r1")
    k = make_offload_key(hashlib.blake2b(b"k1", digest_size=32).digest(), 0)
    p = fm.get_file_name(k)
    put(st, p, pay(1, 2000))
    mgr.complete_store([k], ctx, trigger=None, success=True)
    res.check(mgr.lookup(k, ctx) is LookupResult.HIT, "stored key must hit")
    raw = bytearray(file_bytes(p))
    raw[HDR_SIZE + 3] ^= 1
    raw_write(p, bytes(raw))
    real_unlink = os.unlink

    def no_unlink(path, *a, **kw):
        if str(path) == p:
            raise PermissionError(errno.EROFS, "ro", str(path))
        return real_unlink(path, *a, **kw)
    os.unlink = no_unlink
    try:
        dest, exc = get(st, p, 2000)
        judge(res, dest, exc)
    finally:
        os.unlink = real_unlink
    mgr.complete_load([k], ctx)
    time.sleep(0.3)
    r = mgr.lookup(k, ctx)
    res.inj(accepted_bad=r is not LookupResult.MISS)
    res.check(k not in mgr._index, "failed key stayed in the index")
    mgr.shutdown()
    # spec refuses an unsafe load-failure policy / sync loads
    try:
        from vllm.v1.kv_offload.config import (OffloadingCacheConfig, OffloadingConfig,
                                               OffloadingModelConfig, OffloadingParallelConfig)
        extra = {"spec_name": "SafeFSOffloadingSpec", "spec_module_path": "nvmekv.safe_fs_spec",
                 "fs_backend": "SafeFSBackend", "fs_backend_module_path": "nvmekv.safe_fs_backend",
                 "root_dir": root}
        mk_cfg = lambda e: OffloadingConfig(
            groups=(), worker_kv_bytes_per_block=1, enable_kv_cache_events=False, extra_config=e,
            engine_id="t", model=OffloadingModelConfig(name="m", dtype="float16", max_model_len=16),
            cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
            parallel=OffloadingParallelConfig(0, 1, 1, 1, 1, 1, 1, 0, 1, None, False))
    except Exception as e:
        res.notes.append(f"spec construction not testable here: {type(e).__name__}: {e}")
        return
    real_pol = sp.current_load_failure_policy
    try:
        for pol, e2, refuse in (("fail", {}, True), ("recompute", {}, False),
                                ("recompute", {"sync_load_budget_bytes": 1}, True),
                                ("fail", {"nvmekv_allow_unsafe_policy": True}, False)):
            sp.current_load_failure_policy = lambda pol=pol: pol
            try:
                sp.SafeFSOffloadingSpec(mk_cfg(dict(extra, **e2)))
                refused = False
            except ValueError as ve:
                refused = "nvmekv" in str(ve)
            except Exception as ex:
                res.notes.append(f"spec construction failed unrelated: {type(ex).__name__}: {ex}")
                return
            res.inj(accepted_bad=(refused != refuse) and refuse)
            res.check(refused == refuse, f"policy={pol} extra={e2}: refused={refused}")
    finally:
        sp.current_load_failure_policy = real_pol



def t_backend_policy_and_publish(base, res):
    """R2-5/6 (container only): backend refuses unsafe policy; init disables are published."""
    try:
        import torch  # noqa
        import vllm.v1.kv_offload.fs.worker  # noqa
        import types
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_backend as m
    cfg = {"nvmekv_expect_volume_id": VOL, "nvmekv_io_threads": 2}

    class FM:
        pass
    real_pol = getattr(m, "current_load_failure_policy", None)
    for pol, extra, want_enabled in (("fail", {}, False), ("recompute", {}, True),
                                     ("fail", {"nvmekv_allow_unsafe_policy": True}, True),
                                     ("recompute", {"sync_load_budget_bytes": 4096}, False)):
        m.current_load_failure_policy = lambda pol=pol: pol
        root = mk_root(base, "bp")
        be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=torch.device("cpu"),
                             kv_caches=None, root_dir=root, extra_config=dict(cfg, **extra))
        res.inj(accepted_bad=(be._store.enabled and not want_enabled))
        res.check(be._store.enabled == want_enabled, f"policy={pol} {extra}: enabled={be._store.enabled}")
        if not want_enabled:
            res.check(bool(_markers(root, "disabled")), "policy disable not published")
        be.shutdown()
    m.current_load_failure_policy = lambda: "recompute"
    # worker-side init disables reach the scheduler
    dev = types.SimpleNamespace(type="cuda", index=0)
    real_f, real_st = m._pinned_factory, m.SafeFSBackend._selftest
    try:
        m._pinned_factory = lambda n: (_ for _ in ()).throw(RuntimeError("no pinned memory"))
        root = mk_root(base, "bp")
        be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=dev, kv_caches=None,
                             root_dir=root, extra_config=dict(cfg, nvmekv_staging_bytes=4096))
        res.inj(accepted_bad=be._store.enabled or not _markers(root, "disabled"))
        be.shutdown()
        m._pinned_factory = lambda n: bytearray(n)
        m.SafeFSBackend._selftest = lambda self: (_ for _ in ()).throw(RuntimeError("selftest boom"))
        root = mk_root(base, "bp")
        be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=1, device=dev, kv_caches=None,
                             root_dir=root, extra_config=dict(cfg, nvmekv_staging_bytes=4096))
        ok_marker = bool(_markers(root, "disabled"))
        ver = mk_verifier(root)
        ver._health_at = 0.0
        res.inj(accepted_bad=be._store.enabled or not ok_marker or ver.healthy())
        be.shutdown()
        m.SafeFSBackend._selftest = lambda self: None
        kvc = types.SimpleNamespace(group_data_refs=[[types.SimpleNamespace(page_size_bytes=1000, mapping=None)] * 2])
        root = mk_root(base, "bp")
        be = m.SafeFSBackend(file_mapper=FM(), blocks_per_file=2, device=dev, kv_caches=kvc,
                             root_dir=root, extra_config=dict(cfg, nvmekv_pinned_budget_bytes=1000))
        res.inj(accepted_bad=be._store.enabled or not _markers(root, "disabled"))
        be.shutdown()
    finally:
        m._pinned_factory = real_f
        m.SafeFSBackend._selftest = real_st
        if real_pol is not None:
            m.current_load_failure_policy = real_pol


class _FM:
    """FileMapper stand-in used by the manager regression tests."""
    def __init__(self, root):
        self.root = root
        self.base_path = f"{root}/m_abc"
        self.rank = 0
        self.fields = {"model_name": "m_abc"}

    def get_file_name(self, key):
        h = key[:-4].hex()
        g = int.from_bytes(key[-4:], "big")
        return f"{self.root}/m_abc_r0/{h[:3]}/{h[3:5]}_g{g}/{h}.bin"


def t_lookup_no_flipflop(base, res):
    """R3-1 (container only): after a failed recheck the SAME request must keep
    seeing MISS (stock AsyncLookupManager caches the old True verdict)."""
    try:
        import vllm.v1.kv_offload.fs.manager  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_spec as sp
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key

    def key(i):
        return make_offload_key(hashlib.blake2b(f"ff{i}".encode(), digest_size=32).digest(), 0)

    for variant, recheck in (("deleted", 0.0), ("corrupt_header", 0.0), ("deleted", 0.2),
                             ("complete_load", 1000.0), ("evicted_complete_load", 1000.0)):
        if True:
            root = mk_root(base, "ff")
            st = mk_store(root, breaker_max=50)
            fm = _FM(root)
            publish_layout(root, st, fm)
            ver = mk_verifier(root)
            mgr = sp.SafeFSOffloadingManager(fm, 100, ver, recheck_s=recheck)
            ctx = ReqContext(req_id="r1")
            k = key(1)
            p = fm.get_file_name(k)
            put(st, p, pay(1, 2000))

            def look():
                for _ in range(60):
                    r = mgr.lookup(k, ctx)
                    mgr.on_schedule_end(None)
                    if r is not LookupResult.RETRY:
                        return r
                    time.sleep(0.05)
                return LookupResult.RETRY
            res.check(look() is LookupResult.HIT, f"{variant}: valid file must hit")
            if variant == "deleted":
                os.unlink(p)
            elif variant == "corrupt_header":
                b = bytearray(file_bytes(p))
                b[20] ^= 1
                raw_write(p, bytes(b))
            else:  # the load fails: the worker removes the file, the manager hears complete_load
                os.unlink(p)
                if variant == "evicted_complete_load":
                    mgr._index.pop(k, None)
                mgr.complete_load([k], ctx)
            if 0 < recheck < 10:
                time.sleep(recheck + 0.05)
            seq = []
            for _ in range(8):
                r = mgr.lookup(k, ctx)
                mgr.on_schedule_end(None)
                seq.append(r)
                time.sleep(0.02)
            for r in seq:
                res.inj(accepted_bad=r is LookupResult.HIT)
            res.check(LookupResult.HIT not in seq,
                      f"{variant}/recheck={recheck}: lookup flip-flops to HIT: {[r.name for r in seq]}")
            mgr.shutdown()


def t_read_epoch_recheck(base, res, iters=10):
    """R3-3: a peer that taints itself while the payload is being read must not
    get its file delivered (epoch state re-checked right before the commit)."""
    for it in range(iters):
        root = mk_root(base, "er")
        w = mk_store(root)
        r = mk_store(root)
        p = bpath(root, 1)
        put(w, p, pay(1, 2000))
        d, e = get(r, p, 2000)
        res.check(e is None, "live peer's file must be readable before the taint")
        real = os.preadv
        fired = []

        def hook(fd, bufs, off, *a):
            n = real(fd, bufs, off, *a)
            if off > 0 and not fired:
                fired.append(1)
                w._taint("injected during read")
            return n
        os.preadv = hook
        try:
            d, e = get(r, p, 2000)
        finally:
            os.preadv = real
        res.check(fired, "hook did not fire")
        judge(res, d, e)
        w.epoch.abandon()
        r.epoch.abandon()


def t_no_write_after_clean_shutdown(base, res):
    """R3-4: after clean_shutdown() no file may be created (clean = nothing written later)."""
    for strict in (False, True):
        root = mk_root(base, "cs")
        st = mk_store(root)
        put(st, bpath(root, 1), pay(1, 1000))
        st.clean_shutdown()
        p = bpath(root, 2)
        data = pay(2, 1000)
        try:
            ok = st.write_file(p, [(0, 1000)], lambda i, v: v.__setitem__(slice(None), data), strict=strict)
        except KVFileError:
            ok = False
        res.inj(accepted_bad=ok or os.path.exists(p) or bool(tmps(root)))


def t_init_show_clean_error(base, res):
    """R3-5: `nvmekv-init.py show` on a root without sentinel exits with a message, no traceback."""
    root = tempfile.mkdtemp(prefix="sh", dir=base)
    for target in (root, os.path.join(root, "missing")):
        pr = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "nvmekv-init.py"),
                             "show", "--root", target], capture_output=True, text=True, timeout=60)
        res.inj(accepted_bad=pr.returncode == 0 or "Traceback" in pr.stderr)
        res.check(pr.returncode != 0 and "Traceback" not in pr.stderr and "sentinel" in pr.stderr.lower(),
                  f"show on {target}: rc={pr.returncode} stderr={pr.stderr[-200:]!r}")





TESTS = [t_roundtrip, t_truncation, t_bitflips, t_zero_filled, t_foreign_fp, t_group_hash,
         t_leftover_tmp, t_enospc_eio, t_hang_breaker, t_kill9, t_epochs, t_sentinel,
         t_janitor_init, t_backend_class,
         t_epoch_race, t_epoch_revalidate, t_mount_recheck, t_lookup_verifier,
         t_lookup_manager, t_staging_and_copy_errors, t_backend_failclosed,
         t_late_copy_after_timeout, t_peer_taint_after_trust, t_liveness_fd_exhaustion,
         t_epoch_id_reuse, t_worker_disable_published, t_load_policy, t_lookup_no_hang,
         t_unlinkable_bad_file, t_manager_failed_load, t_backend_policy_and_publish,
         t_lookup_no_flipflop, t_read_epoch_recheck, t_no_write_after_clean_shutdown, t_init_show_clean_error]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=os.path.join(ROOT, "tmp"))
    ap.add_argument("--json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only")
    a = ap.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    base = tempfile.mkdtemp(prefix="run", dir=a.tmp)
    out = []
    try:
        for fn in TESTS:
            if a.only and a.only not in fn.__name__:
                continue
            res = Res(fn.__name__[2:])
            t0 = time.time()
            try:
                if fn is t_kill9 and a.quick:
                    fn(base, res, reps=20)
                else:
                    fn(base, res)
            except Exception:
                res.ok = False
                res.notes.append("EXCEPTION " + traceback.format_exc()[-700:])
            res.ok = res.ok and res.bad == 0
            if os.environ.get("NVMEKV_REQUIRE_VLLM") == "1" and res.skipped:
                # Container runs must never be vacuous: a vLLM case that
                # skipped there means the suite did not test what it claims.
                res.ok = False
                res.notes.append("FAIL: vLLM required (NVMEKV_REQUIRE_VLLM=1) "
                                 "but the case was SKIPPED")
            print(f"{'PASS' if res.ok else 'FAIL'} {res.name:16s} injected={res.injected:6d} accepted_bad={res.bad} "
                  f"({time.time() - t0:.1f}s){' SKIPPED' if res.skipped else ''}", flush=True)
            for n in res.notes:
                print("     ", n[:400])
            out.append(dict(name=res.name, injected=res.injected, accepted_bad=res.bad, passed=res.ok,
                            notes="; ".join(res.notes)[:600]))
    finally:
        shutil.rmtree(base, ignore_errors=True)
    inj = sum(o["injected"] for o in out)
    bad = sum(o["accepted_bad"] for o in out)
    print(f"TOTAL injected={inj} accepted_bad={bad} all_passed={all(o['passed'] for o in out)}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return 0 if bad == 0 and all(o["passed"] for o in out) else 1


if __name__ == "__main__":
    sys.exit(main())
