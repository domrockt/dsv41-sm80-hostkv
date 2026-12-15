#!/usr/bin/env python3
"""CPU-only tests for worker-prefix publication (nvmekv 0.1.5).

The worker and the scheduler can hash different FileMapper parallelism fields
into different folder names.  Each worker therefore publishes its actual
prefix in `<root>/.nvmekv/layout/<epoch>.json`; the scheduler's LayoutResolver
only accepts records of LOCKED epochs (including live .bad/.disabled epochs),
requires a valid record from EVERY locked epoch (completeness), and every
lookup needs a valid header under EVERY published prefix.  Prefixes are used as
the literal strings the workers published (tombstones are keyed by the literal
path).  A record deletion/invalidation is detected immediately (layout-dir
signature), and unknown liveness yields no prefixes.

Run:  python3 tests/test_layout.py [--tmp DIR] [--json OUT]
The SafeFSOffloadingManager cases need vllm (they are SKIPPED without it);
the resolver, verifier and janitor cases run on a plain host.
"""
import argparse, contextlib, errno, hashlib, importlib.util, io, json, logging, os
import random, shutil, subprocess, sys, tempfile, threading, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import nvmekv.safe_blockfile as sb  # noqa: E402
from nvmekv.safe_blockfile import (EpochRegistry, EpochView, LayoutResolver,  # noqa: E402
                            ScanResult)

LOG = logging.getLogger("nvmekv")
LOG.setLevel(logging.CRITICAL)
VOL = "vol-test"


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


def mk_root(base, name="r", vol=VOL):
    root = tempfile.mkdtemp(prefix=name, dir=base)
    sb.write_sentinel(root, {"volume_id": vol, "fs_uuid": None,
                             "ns": {"weights_fp": "w1", "image_id": "img1"}})
    return root


def mk_store(root, **kw):
    kw.setdefault("expect_volume_id", VOL)
    kw.setdefault("weights_fp", None)
    kw.setdefault("image_id", None)
    kw.setdefault("breaker_max", 10**9)
    kw.setdefault("scan_interval_s", 0.0)  # deterministic peer visibility in tests
    return sb.SafeBlockStore(root, **kw)


def mk_verifier(root, **kw):
    kw.setdefault("layout_recheck_s", 0.0)
    kw.setdefault("scan_interval_s", 0.0)
    return sb.LookupVerifier(root, expect_volume_id=VOL, weights_fp=None,
                             image_id=None, **kw)


def pay(i, size):
    return random.Random(i).randbytes(size)


def put(st, path, data):
    return st.write_file(path, [(0, len(data))],
                         lambda i, v: v.__setitem__(slice(None), data))


def raw_write(p, b):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(b)


def file_bytes(p):
    with open(p, "rb") as f:
        return f.read()


def layout_dir(root):
    return os.path.join(root, sb.STATE_DIR, sb.LAYOUT_SUBDIR)


def layout_path(root, eid):
    return os.path.join(layout_dir(root), f"{eid:016x}.json")


def make_resolver(root, recheck_s=0.0, scan_interval_s=0.0):
    ev = EpochView(os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR),
                   own=None, mark=False, scan_interval=0.0)
    return LayoutResolver(root, ev, recheck_s=recheck_s,
                          scan_interval_s=scan_interval_s)


def publish(root, eid, prefix, fields_sha="0" * 64):
    return sb.write_layout(root, eid, os.getpid(), prefix, fields_sha)


def live_epoch(root):
    return EpochRegistry(root, LOG)


def sha_fields(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def block_path(prefix, tag):
    """A FileMapper-like block path below a (possibly non-canonical) prefix."""
    h = hashlib.blake2b(tag.encode(), digest_size=32).hexdigest()
    return f"{prefix}/{h[:3]}/{h[3:5]}_g0/{h}.bin"


# ------------------------------------------------------------------ tests
def t_resolver_empty(base, res):
    """No layout record (and no state dir at all) -> no prefix -> MISS."""
    root = mk_root(base, "le")
    reg = live_epoch(root)
    r = make_resolver(root)
    res.check(r.prefixes() == (), f"no record must give no prefix: {r.prefixes()}")
    # a live epoch without a record is not a prefix
    res.inj(accepted_bad=bool(r.prefixes()))
    reg.clean_shutdown()
    res.check(r.prefixes() == (), "dead clean epoch must not publish a prefix")

    root2 = mk_root(base, "le2")  # no .nvmekv/epochs at all
    r2 = make_resolver(root2)
    res.check(r2.prefixes() == (), "missing epoch dir must give no prefix")
    res.check(not os.path.exists(os.path.join(root2, sb.STATE_DIR)), "resolver created the state dir")


def t_resolver_live(base, res):
    """A record of every live epoch is used: literal, sorted and unique."""
    root = mk_root(base, "ll")
    pref_a = os.path.join(root, "m_worker_a_r0")
    pref_b = os.path.join(root, "m_worker_b_r0")
    os.makedirs(pref_a)
    os.makedirs(pref_b)
    reg1 = live_epoch(root)
    p = publish(root, reg1.id, pref_a, "a" * 64)
    r = make_resolver(root)
    # prefixes are the LITERAL published strings (0.1.4), not realpath()
    res.check(r.prefixes() == (pref_a,), f"live prefix missing: {r.prefixes()}")
    rec = json.loads(file_bytes(p))
    res.check(rec.get("v") == 1 and rec.get("epoch") == f"{reg1.id:016x}"
              and rec.get("pid") == os.getpid() and rec.get("prefix") == pref_a
              and rec.get("fields_sha") == "a" * 64, f"bad record: {rec}")
    reg2 = live_epoch(root)
    publish(root, reg2.id, pref_b, "b" * 64)
    want = tuple(sorted({pref_a, pref_b}))
    res.check(r.prefixes() == want, f"not sorted/unique: {r.prefixes()} != {want}")
    reg3 = live_epoch(root)
    publish(root, reg3.id, pref_a, "c" * 64)  # same prefix from another worker: unique
    res.check(r.prefixes() == want, f"not sorted/unique: {r.prefixes()} != {want}")
    res.check(not [f for f in os.listdir(layout_dir(root)) if f.endswith(".tmp")],
              "layout tmp left behind")
    for reg in (reg1, reg2, reg3):
        reg.abandon()


def t_resolver_completeness(base, res):
    """0.1.4 finding 1: prefixes only if EVERY live epoch has a valid record."""
    root = mk_root(base, "rc")
    a, b = live_epoch(root), live_epoch(root)
    pref_a = os.path.join(root, "m_a_r0")
    pref_b = os.path.join(root, "m_b_r0")
    os.makedirs(pref_a)
    os.makedirs(pref_b)
    r = make_resolver(root)
    res.inj(accepted_bad=bool(r.prefixes()))
    res.check(r.prefixes() == (), f"live epochs without records: {r.prefixes()}")
    publish(root, a.id, pref_a, "a" * 64)
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"one of two live epochs has no record: {got}")
    publish(root, b.id, pref_b, "b" * 64)
    want = tuple(sorted((pref_a, pref_b)))
    res.check(r.prefixes() == want, f"both live records: {r.prefixes()}")
    # an invalid record of a live epoch counts as missing
    p_b = layout_path(root, b.id)
    raw_write(p_b, b"{not json")
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"invalid record of one live epoch: {got}")
    # a directory at the record path is not a regular record either
    os.unlink(p_b)
    os.mkdir(p_b)
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"record path is a directory: {got}")
    os.rmdir(p_b)
    publish(root, b.id, pref_b, "b" * 64)
    res.check(r.prefixes() == want, "repaired record not used")
    # a record of a dead epoch does not constrain the result
    c = live_epoch(root)
    publish(root, c.id, os.path.join(root, "m_c_r0"), "c" * 64)
    c.abandon()
    res.check(r.prefixes() == want, f"dead epoch record changed result: {r.prefixes()}")
    # a removed record of a live epoch suppresses every prefix again
    os.unlink(p_b)
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"removed record of a live epoch: {got}")
    # only one live epoch left: its valid record is complete
    b.abandon()
    res.check(r.prefixes() == (pref_a,), f"dead epoch without record suppressed: {r.prefixes()}")
    a.abandon()


def t_resolver_live_bad(base, res):
    """0.1.5 finding 1: a live .bad epoch is still a mandatory prefix."""
    root = mk_root(base, "rb")
    bad = live_epoch(root)
    pref = os.path.join(root, "m_bad_r0")
    os.makedirs(pref)
    bad.mark_self_bad()  # tainted but still holding the flock and serving loads
    ev = EpochView(os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR),
                   own=None, mark=False, scan_interval=0.0)
    res.check(bad.id in ev.locked, "live .bad epoch missing from EpochView.locked")
    res.check(bad.id not in ev.alive, "live .bad epoch changed the store/load trust view")
    r = make_resolver(root)
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"live .bad epoch without a record must give no prefix: {got}")
    publish(root, bad.id, pref)
    got = r.prefixes()
    res.inj(accepted_bad=(got != (pref,)))
    res.check(got == (pref,), f"valid record of a live .bad epoch must be required: {got}")
    bad.abandon()  # owner gone: the record no longer constrains
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"dead .bad epoch still constrains the resolver: {got}")
    os.unlink(layout_path(root, bad.id))


def t_resolver_unknown(base, res):
    """0.1.5 finding 1: unknown liveness (flock/listdir failure) -> no prefix."""
    root = mk_root(base, "ru")
    reg = live_epoch(root)
    pref = os.path.join(root, "m_u_r0")
    os.makedirs(pref)
    publish(root, reg.id, pref)
    r = make_resolver(root)
    res.check(r.prefixes() == (pref,), "baseline prefix")
    orig_test = EpochView._test_alive

    def no_liveness(self, eid, add_alive=True):
        return None
    EpochView._test_alive = no_liveness
    try:
        got = r.prefixes()
        res.inj(accepted_bad=bool(got))
        res.check(got == (), f"_test_alive=None must give no prefix: {got}")
        res.check(r.epoch_view.state_unknown, "unknown liveness not exposed")
    finally:
        EpochView._test_alive = orig_test
    res.check(r.prefixes() == (pref,), "resolver did not recover after _test_alive returned")

    # a failed listdir of the epoch dir is unknown as well
    real_listdir = os.listdir
    edir = os.path.abspath(r.epoch_view.dir)

    def failing_listdir(path):
        if os.path.abspath(path) == edir:
            raise OSError(errno.EIO, "injected listdir failure")
        return real_listdir(path)
    os.listdir = failing_listdir
    try:
        got = r.prefixes()
        res.inj(accepted_bad=bool(got))
        res.check(got == (), f"failed epoch listdir must give no prefix: {got}")
        res.check(not r.epoch_view.scan_ok, "failed listdir not marked as incomplete scan")
    finally:
        os.listdir = real_listdir
    res.check(r.prefixes() == (pref,), "resolver did not recover after listdir returned")
    reg.clean_shutdown()


def t_resolver_marker_gone(base, res):
    """0.1.6 finding 2: a vanished `.running` without proof is UNKNOWN.

    The owner still holds the lock on the unlinked inode, so treating the
    epoch as dead would trust/ignore a possibly live worker.  The resolver
    must return () (unknown) until `.clean` or a retired `.bad` proves death."""
    root = mk_root(base, "rmg")
    a, b = live_epoch(root), live_epoch(root)
    pref_a = os.path.join(root, "m_a_r0")
    os.makedirs(pref_a)
    publish(root, a.id, pref_a)
    r = make_resolver(root)
    res.inj(accepted_bad=bool(r.prefixes()))
    res.check(r.prefixes() == (), "live marker without a record must block")
    os.unlink(b.running)  # marker gone; b still holds the unlinked inode lock
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"vanished marker without proof must be unknown: {got}")
    res.check(r.epoch_view.state_unknown, "vanished marker not exposed as unknown")
    # the EpochRegistry/Janitor retirement proof (.bad, no .running) is death
    sb._touch_synced(os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR,
                                  f"{b.id:016x}.bad"))
    got = r.prefixes()
    res.inj(accepted_bad=(got != (pref_a,)))
    res.check(got == (pref_a,), f"retired .bad epoch still blocked: {got}")
    b.abandon()
    a.clean_shutdown()


def t_resolver_cache_signature(base, res):
    """0.1.5 finding 2: record deletion/invalidity is seen immediately."""
    root = mk_root(base, "rcs")
    reg = live_epoch(root)
    pref = os.path.join(root, "m_cs_r0")
    os.makedirs(pref)
    publish(root, reg.id, pref)
    # a huge recheck interval must not delay invalidation
    r = make_resolver(root, recheck_s=30.0)
    res.check(r.prefixes() == (pref,), "baseline prefix")
    p = layout_path(root, reg.id)
    raw_write(p, b"{not json")
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"invalid record cached beyond recheck_s: {got}")
    publish(root, reg.id, pref)
    res.check(r.prefixes() == (pref,), "repaired record not read")
    os.unlink(p)
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"deleted record cached beyond recheck_s: {got}")
    publish(root, reg.id, pref)
    res.check(r.prefixes() == (pref,), "record not re-read after deletion")
    reg.clean_shutdown()


def t_resolver_invalid_warning(base, res):
    """0.1.5 finding 5: one WARNING per epoch with the concrete reason."""
    root = mk_root(base, "riw")
    reg = live_epoch(root)
    p = layout_path(root, reg.id)
    raw_write(p, json.dumps({"v": 1, "epoch": f"{reg.id:016x}",
                             "pid": 1, "prefix": "relative/prefix",
                             "fields_sha": "x" * 64}).encode())
    lg = logging.getLogger(f"nvmekv.test.{id(object())}")
    lg.setLevel(logging.WARNING)
    lg.propagate = False
    msgs = []

    class H(logging.Handler):
        def emit(self, hrec):
            msgs.append(hrec.getMessage())

    h = H()
    lg.addHandler(h)
    try:
        ev = EpochView(os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR),
                       own=None, mark=False, scan_interval=0.0)
        r = LayoutResolver(root, ev, recheck_s=0.0, logger=lg,
                           scan_interval_s=0.0)
        res.inj(accepted_bad=bool(r.prefixes()))
        res.check(r.prefixes() == (), "invalid record must suppress all prefixes")
        warn = [m for m in msgs if "layout record" in m]
        res.check(len(warn) == 1, f"expected one invalid-record warning: {warn}")
        res.check(any("not absolute" in m for m in warn),
                  f"warning does not name the reason: {warn}")
        raw_write(p, json.dumps({"v": 2, "epoch": f"{reg.id:016x}",
                                 "prefix": os.path.join(root, "m_r0")}).encode())
        r.prefixes()
        warn = [m for m in msgs if "layout record" in m]
        res.check(len(warn) == 1, f"warning repeated for the same epoch: {warn}")
    finally:
        lg.removeHandler(h)
        reg.clean_shutdown()


def t_relative_root(base, res):
    """0.1.5 finding 5: a relative root_dir is refused, never published."""
    root = mk_root(base, "rr")
    cwd = os.getcwd()
    rel = os.path.relpath(root, base)
    try:
        os.chdir(base)
        st = sb.SafeBlockStore(rel, expect_volume_id=VOL, weights_fp=None,
                               image_id=None)
        res.inj(accepted_bad=st.enabled)
        res.check(not st.enabled, "relative root_dir enabled the store")
        res.check("absolute" in (st.disabled_reason or ""),
                  f"unclear relative-root error: {st.disabled_reason!r}")
        ver = sb.LookupVerifier(rel, expect_volume_id=VOL, weights_fp=None,
                                image_id=None)
        res.check(ver.disabled_reason is not None
                  and "absolute" in ver.disabled_reason,
                  f"verifier accepted a relative root: {ver.disabled_reason!r}")
        try:
            sb.write_layout(root, 1, os.getpid(), "relative/prefix", "x" * 64)
            res.inj()
            res.check(False, "write_layout accepted a relative prefix")
        except ValueError:
            pass
        res.check(not os.path.exists(layout_dir(root)),
                  "refused layout publication created the layout dir")
    finally:
        os.chdir(cwd)


def _load_janitor():
    path = os.path.join(ROOT, "tools", "janitor.py")
    spec = importlib.util.spec_from_file_location("nvmekv_janitor_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_janitor(mod, root, extra=()):
    old = sys.argv
    sys.argv = [os.path.join(ROOT, "tools", "janitor.py"), "--root", root,
                "--expect-volume-id", VOL, "--apply"] + list(extra)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return mod.main()
    finally:
        sys.argv = old


def t_janitor_unknown(base, res):
    """0.1.5 finding 6: layout records are only deleted for provably dead epochs."""
    root = mk_root(base, "ju")
    edir = os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR)
    reg = live_epoch(root)
    res.check(not sb.epoch_dead(edir, reg.id), "live epoch reported dead")
    real_flock = sb.fcntl.flock

    def broken_flock(*args, **kwargs):
        raise OSError(errno.EIO, "injected flock failure")
    sb.fcntl.flock = broken_flock
    try:
        res.check(not sb.epoch_dead(edir, reg.id),
                  "epoch with untestable lock reported dead")
    finally:
        sb.fcntl.flock = real_flock
    reg.abandon()
    res.check(sb.epoch_dead(edir, reg.id), "unlocked .running not reported dead")
    # missing .running: only .clean or a retired .bad is proof of death
    eid = 0x0123456789ABCDEF
    res.check(not sb.epoch_dead(edir, eid),
              "missing .running without .clean/.bad reported dead")
    raw_write(os.path.join(edir, f"{eid:016x}.bad"), b"")
    res.check(sb.epoch_dead(edir, eid),
              "retired .bad without .running not reported dead")
    raw_write(os.path.join(edir, f"{eid:016x}.clean"), b"")
    res.check(sb.epoch_dead(edir, eid), "clean epoch without .running reported alive")

    # janitor: an old layout record of a provably dead epoch is kept while the
    # liveness helper reports "unknown", and removed once the epoch is proven dead.
    dead = live_epoch(root)
    dead.clean_shutdown()
    p = publish(root, dead.id, os.path.join(root, "m_dead_r0"))
    old = time.time() - 7200
    os.utime(p, (old, old))
    mod = _load_janitor()
    mod.epoch_dead = lambda edir_, eid_: False
    rc = _run_janitor(mod, root)
    res.check(rc == 0 and os.path.exists(p),
              "janitor deleted a layout record with unknown liveness")
    mod2 = _load_janitor()
    rc = _run_janitor(mod2, root)
    res.check(rc == 0 and not os.path.exists(p),
              "janitor kept a provably dead old layout record")
    reg2 = live_epoch(root)
    p_live_bad = publish(root, reg2.id, os.path.join(root, "m_live_bad_r0"))
    reg2.mark_self_bad()
    os.utime(p_live_bad, (old, old))
    rc = _run_janitor(_load_janitor(), root)
    res.check(rc == 0 and os.path.exists(p_live_bad),
              "janitor deleted the record of a live .bad epoch")
    reg2.abandon()


def t_janitor_tmp_min_age(base, res):
    """0.1.5 finding 6: *.tmp is never deleted younger than 300 s."""
    root = mk_root(base, "jt")
    live = live_epoch(root)
    young = os.path.join(layout_dir(root), f"{live.id:016x}.json.young.tmp")
    older = os.path.join(layout_dir(root), f"{live.id:016x}.json.old.tmp")
    raw_write(young, b"x")
    raw_write(older, b"x")
    now = time.time()
    os.utime(young, (now - 100, now - 100))
    os.utime(older, (now - 400, now - 400))
    cmd = [sys.executable, os.path.join(ROOT, "tools", "janitor.py"),
           "--root", root, "--expect-volume-id", VOL, "--apply",
           "--tmp-age-s", "1"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    res.check(r.returncode == 0, f"janitor rc={r.returncode}: {r.stderr[-200:]}")
    res.check(os.path.exists(young), "janitor deleted a 100 s old tmp (hard min 300 s)")
    res.check(not os.path.exists(older), "janitor kept a 400 s old tmp")
    live.abandon()


def t_scan_snapshot(base, res):
    """0.1.6 finding 1: scan() returns an immutable snapshot and the resolver
    uses only that snapshot, never the mutable EpochView sets (a concurrent
    scan() from state() may reset them at any time)."""
    root = mk_root(base, "ss")
    reg = live_epoch(root)
    pref = os.path.join(root, "m_ss_r0")
    os.makedirs(pref)
    publish(root, reg.id, pref)
    edir = os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR)
    ev = EpochView(edir, own=None, mark=False, scan_interval=0.0)
    snap = ev.scan(force=True)
    res.check(isinstance(snap, ScanResult)
              and isinstance(snap.locked, frozenset)
              and isinstance(snap.alive, frozenset)
              and isinstance(snap.unknown, frozenset)
              and isinstance(snap.ok, bool),
              f"scan() is not a typed immutable snapshot: {snap!r}")
    res.check(reg.id in snap.locked and reg.id in snap.alive and not snap.unknown,
              f"baseline snapshot wrong: {snap}")
    try:
        snap.ok = False
        res.check(False, "ScanResult is mutable")
    except AttributeError:
        pass
    r = LayoutResolver(root, ev, recheck_s=0.0, scan_interval_s=0.0)
    res.check(r.prefixes() == (pref,), "baseline prefix")
    real_scan = ev.scan
    fake_id = 0x0BADF00D01234567

    def fake_scan_locked(*a, **k):
        # The live sets say "only reg", the snapshot says one more locked id
        # without a record.  The old resolver would have used the live sets.
        return ScanResult(frozenset(ev.locked | {fake_id}),
                          frozenset(ev.alive), frozenset(), True)
    ev.scan = fake_scan_locked
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"resolver ignored the returned snapshot.locked: {got}")

    def fake_scan_unknown(*a, **k):
        # ev.unknown is empty; only the snapshot says "unknown".
        return ScanResult(frozenset(ev.locked), frozenset(ev.alive),
                          frozenset({fake_id}), True)
    ev.scan = fake_scan_unknown
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"resolver ignored the returned snapshot.unknown: {got}")

    def fake_scan_not_ok(*a, **k):
        return ScanResult(frozenset(ev.locked), frozenset(ev.alive),
                          frozenset(), False)
    ev.scan = fake_scan_not_ok
    got = r.prefixes()
    res.inj(accepted_bad=bool(got))
    res.check(got == (), f"resolver ignored snapshot.ok=False: {got}")
    ev.scan = real_scan
    res.check(r.prefixes() == (pref,), "resolver did not recover after the snapshots")
    reg.clean_shutdown()


def t_scan_throttle(base, res):
    """0.1.6 finding 3: snapshot + layout signature at most every 0.25 s
    (configurable); proven dead epochs are not lock-tested again."""
    root = mk_root(base, "st")
    reg = live_epoch(root)
    pref = os.path.join(root, "m_st_r0")
    os.makedirs(pref)
    publish(root, reg.id, pref)
    edir = os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR)
    ev = EpochView(edir, own=None, mark=False, scan_interval=10.0)
    real_listdir = os.listdir
    scans = []

    def counting_listdir(path):
        if os.path.abspath(path) == os.path.abspath(edir):
            scans.append(1)
        return real_listdir(path)
    os.listdir = counting_listdir
    try:
        s1 = ev.scan()
        s2 = ev.scan()
        res.check(s1 is s2 and not scans,
                  "scan() rebuilt the snapshot inside the interval")
        s3 = ev.scan(force=True)
        res.check(s3 is not s1 and len(scans) == 1,
                  f"force=True did not rescan exactly once: {len(scans)}")
    finally:
        os.listdir = real_listdir

    r = LayoutResolver(root, ev, recheck_s=0.0, scan_interval_s=10.0)
    sig_calls = []
    real_sig = r._layout_signature

    def counting_sig(d):
        sig_calls.append(1)
        return real_sig(d)
    r._layout_signature = counting_sig
    res.check(r.prefixes() == (pref,), "throttled resolver baseline")
    after_read = len(sig_calls)  # one before _read, one racing-publication check
    res.check(after_read >= 1, "baseline did not build a signature")
    res.check(r.prefixes() == (pref,), "throttled resolver second call")
    res.check(len(sig_calls) == after_read,
              f"layout signature rebuilt inside scan_interval_s: {len(sig_calls)}")
    r._scan_interval_s = 0.0  # configurable: disable the throttle
    r.prefixes()
    res.check(len(sig_calls) > after_read,
              "scan_interval_s=0 did not rebuild the signature")

    # a proven dead epoch is not lock-tested again on every scan
    root2 = mk_root(base, "st2")
    dead = live_epoch(root2)
    dead.abandon()
    ev2 = EpochView(os.path.join(root2, sb.STATE_DIR, sb.EPOCH_SUBDIR),
                    own=None, mark=False, scan_interval=0.0)
    tested = []
    real_test = EpochView._test_alive

    def spy_test(self, eid, add_alive=True):
        tested.append(eid)
        return real_test(self, eid, add_alive)
    EpochView._test_alive = spy_test
    try:
        ev2.scan(force=True)
    finally:
        EpochView._test_alive = real_test
    res.inj(accepted_bad=dead.id in tested)
    res.check(dead.id not in tested,
              "proven dead epoch was lock-tested again")

    # configurable through the verifier config
    ver = sb.LookupVerifier.from_config(root, {"nvmekv_expect_volume_id": VOL,
                                               "nvmekv_scan_interval_s": "1.5"})
    res.check(ver._scan_interval_s == 1.5,
              f"nvmekv_scan_interval_s not applied: {ver._scan_interval_s}")
    reg.clean_shutdown()


def t_missing_running_unknown(base, res):
    """0.1.6 finding 2: a missing `.running` is only death with `.clean` or a
    retired `.bad`; otherwise the epoch stays UNKNOWN (MISS, no deletion)."""
    root = mk_root(base, "mru")
    b = live_epoch(root)
    edir = os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR)
    lg = logging.getLogger(f"nvmekv.test.{id(object())}")
    lg.setLevel(logging.ERROR)
    lg.propagate = False
    msgs = []

    class H(logging.Handler):
        def emit(self, hrec):
            msgs.append(hrec.getMessage())

    h = H()
    lg.addHandler(h)
    try:
        ev = EpochView(edir, own=None, mark=False, scan_interval=0.0, logger=lg)
        res.check(ev.state(b.id) == 1, "live peer must be trusted")
        os.unlink(b.running)  # owner still holds the unlinked inode lock
        snap = ev.scan(force=True)
        res.inj(accepted_bad=(b.id not in snap.unknown))
        res.check(b.id in snap.unknown and b.id not in snap.locked,
                  f"missing .running without proof is not unknown: {snap}")
        res.check(ev.state(b.id) == 0, "unknown epoch must not be trusted")
        errs = [m for m in msgs if "UNKNOWN" in m]
        res.check(len(errs) == 1 and f"{b.id:016x}" in errs[0]
                  and ".running" in errs[0],
                  f"expected one ERROR with epoch/path: {errs}")
        ev.scan(force=True)
        res.check(len([m for m in msgs if "UNKNOWN" in m]) == 1,
                  "unknown-epoch ERROR repeated")
        sb._touch_synced(os.path.join(edir, f"{b.id:016x}.bad"))
        snap = ev.scan(force=True)
        res.check(b.id in ev.bad and not snap.unknown and ev.state(b.id) == -1,
                  f"retired .bad is not proof of death: {snap}")
    finally:
        lg.removeHandler(h)
    b.abandon()
    # store side: the same missing marker is a MISS without deleting the file
    root2 = mk_root(base, "mru2")
    w = mk_store(root2)
    r = mk_store(root2)
    p = block_path(os.path.join(root2, "m_mru_r0"), "mru-file")
    res.check(put(w, p, pay(1, 1000)) is True, "baseline write")
    buf = bytearray(1000)
    r.read_file(p, [(0, 1000)], lambda i, v: buf.__setitem__(slice(None), v))
    os.unlink(w.epoch.running)  # still locked by w's process
    exc = None
    try:
        r.read_file(p, [(0, 1000)], lambda i, v: buf.__setitem__(slice(None), v))
    except sb.KVFileError as e:
        exc = e
    res.inj(accepted_bad=not isinstance(exc, sb.MissingFileError))
    res.check(isinstance(exc, sb.MissingFileError) and os.path.exists(p),
              f"missing .running must be a non-destructive MISS: {exc!r}")
    w.epoch.abandon()
    r.epoch.abandon()


def t_unknown_epoch_report(base, res):
    """0.1.6 finding 4: an unreadable .running is ERROR once (path+errno) and
    shows up in the janitor report as blocking all hits."""
    root = mk_root(base, "uer")
    edir = os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR)
    os.makedirs(edir, exist_ok=True)
    eid = 0x0123456789ABCDEF
    running = os.path.join(edir, f"{eid:016x}.running")
    os.symlink("missing-target", running)  # O_NOFOLLOW -> ELOOP
    lg = logging.getLogger(f"nvmekv.test.{id(object())}")
    lg.setLevel(logging.ERROR)
    lg.propagate = False
    msgs = []

    class H(logging.Handler):
        def emit(self, hrec):
            msgs.append(hrec.getMessage())

    h = H()
    lg.addHandler(h)
    try:
        ev = EpochView(edir, own=None, mark=False, scan_interval=0.0, logger=lg)
        res.inj(accepted_bad=(eid not in ev.unknown))
        res.check(eid in ev.unknown and ev.state(eid) == 0,
                  "unreadable .running is not unknown")
        errs = [m for m in msgs if "UNKNOWN" in m]
        res.check(len(errs) == 1 and f"{eid:016x}" in errs[0]
                  and running in errs[0] and "errno" in errs[0]
                  and ("ELOOP" in errs[0] or f"errno {errno.ELOOP}" in errs[0]),
                  f"ERROR must name path and errno: {errs}")
        ev.scan(force=True)
        res.check(len([m for m in msgs if "UNKNOWN" in m]) == 1,
                  "unreadable-epoch ERROR repeated")
    finally:
        lg.removeHandler(h)
    p = publish(root, eid, os.path.join(root, "m_unknown_r0"))
    old = time.time() - 7200
    os.utime(p, (old, old))
    cmd = [sys.executable, os.path.join(ROOT, "tools", "janitor.py"),
           "--root", root, "--expect-volume-id", VOL, "--apply"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    res.check(r.returncode == 0, f"janitor rc={r.returncode}: {r.stderr[-300:]}")
    res.check("BLOCKIERT ALLE TREFFER" in r.stdout and f"{eid:016x}" in r.stdout,
              f"janitor report does not flag the unknown epoch: {r.stdout[-400:]}")
    res.check(os.path.exists(p),
              "janitor deleted the layout record of an unknown epoch")


def t_janitor_retired_epochs(base, res):
    """0.1.6 finding 5: the janitor cleans layout records of retired epochs
    (.bad without .running) after 1 h, but prunes a .bad marker only when the
    lock is PROVABLY free."""
    root = mk_root(base, "jre")
    edir = os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR)
    reg = live_epoch(root)
    p = publish(root, reg.id, os.path.join(root, "m_retired_r0"))
    old = time.time() - 7200
    os.utime(p, (old, old))
    reg.abandon()
    os.unlink(reg.running)  # retired after lock takeover
    sb._touch_synced(os.path.join(edir, f"{reg.id:016x}.bad"))
    res.check(sb.epoch_dead(edir, reg.id), "retired .bad epoch is not proven dead")
    cmd = [sys.executable, os.path.join(ROOT, "tools", "janitor.py"),
           "--root", root, "--expect-volume-id", VOL, "--apply"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    res.check(r.returncode == 0, f"janitor rc={r.returncode}: {r.stderr[-300:]}")
    res.check(not os.path.exists(p),
              "janitor kept the layout record of a retired epoch")

    live = live_epoch(root)
    live.mark_self_bad()
    badp = os.path.join(edir, f"{live.id:016x}.bad")
    r = subprocess.run(cmd + ["--prune-epochs"], capture_output=True, text=True)
    res.check(r.returncode == 0, f"janitor prune rc={r.returncode}: {r.stderr[-300:]}")
    res.check(os.path.exists(badp),
              "janitor deleted .bad while the epoch lock was still held")
    res.check("lock not provably free" in r.stdout,
              f"janitor did not report the kept .bad marker: {r.stdout[-400:]}")
    live.abandon()
    r = subprocess.run(cmd + ["--prune-epochs"], capture_output=True, text=True)
    res.check(r.returncode == 0, f"janitor prune rc={r.returncode}: {r.stderr[-300:]}")
    res.check(not os.path.exists(badp),
              "janitor kept .bad after the lock became provably free")


def t_require_vllm_env(base, res):
    """0.1.6 finding 7: NVMEKV_REQUIRE_VLLM=1 turns a SKIPPED vLLM case into a
    FAILURE (container run); without it the host run may skip."""
    shadow = os.path.join(base, "shadow_vllm")
    os.makedirs(shadow)
    with open(os.path.join(shadow, "vllm.py"), "w") as f:
        f.write("raise ImportError('blocked by test')\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = shadow
    env.pop("NVMEKV_REQUIRE_VLLM", None)
    tmp = tempfile.mkdtemp(prefix="rv", dir=base)
    faults = os.path.join(ROOT, "tests", "test_faults.py")
    layout = os.path.join(ROOT, "tests", "test_layout.py")
    cmd = [sys.executable, faults, "--only", "backend_class",
           "--tmp", os.path.join(tmp, "f")]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    res.check(r.returncode == 0 and "SKIPPED" in r.stdout,
              f"host skip without the gate failed: rc={r.returncode} {r.stdout[-300:]}")
    env2 = dict(env, NVMEKV_REQUIRE_VLLM="1")
    r2 = subprocess.run(cmd, capture_output=True, text=True, env=env2)
    res.inj(accepted_bad=(r2.returncode == 0))
    res.check(r2.returncode != 0 and "vLLM required" in r2.stdout,
              f"required vLLM case did not fail: rc={r2.returncode} {r2.stdout[-300:]}")
    cmd2 = [sys.executable, layout, "--only", "backend_publish",
            "--tmp", os.path.join(tmp, "l")]
    r3 = subprocess.run(cmd2, capture_output=True, text=True, env=env2)
    res.inj(accepted_bad=(r3.returncode == 0))
    res.check(r3.returncode != 0 and "vLLM required" in r3.stdout,
              f"layout suite swallowed a required vLLM skip: rc={r3.returncode} "
              f"{r3.stdout[-300:]}")


def t_resolver_filters(base, res):
    """Invalid records are never prefixes; they make a live epoch incomplete."""
    root = mk_root(base, "lf")
    good = live_epoch(root)
    pref_good = os.path.join(root, "m_good_r0")
    os.makedirs(pref_good)
    publish(root, good.id, pref_good)
    r = make_resolver(root)
    res.check(r.prefixes() == (pref_good,), "baseline record not used")
    outside = tempfile.mkdtemp(prefix="outside", dir=base)

    def variant(name, mutate, valid=False):
        reg = live_epoch(root)  # a fresh LIVE epoch: the record decides
        rec = {"v": 1, "epoch": f"{reg.id:016x}", "pid": 1,
               "prefix": pref_good, "fields_sha": "d" * 64}
        p = layout_path(root, reg.id)
        mutate(reg, rec, p)
        got = r.prefixes()
        if valid:
            res.inj(accepted_bad=(got != (pref_good,)))
            res.check(got == (pref_good,), f"valid extra record not used: {name}: {got}")
        else:
            # 0.1.4: a live epoch without a VALID record suppresses all prefixes
            res.inj(accepted_bad=(got != ()))
            res.check(got == (), f"invalid record of a live epoch must give no prefix: {name}: {got}")
        try:
            os.unlink(p)
        except OSError:
            pass
        reg.abandon()
        res.check(r.prefixes() == (pref_good,), f"good record lost after {name}: {r.prefixes()}")

    def write_rec(p, rec, raw=None):
        raw_write(p, raw if raw is not None else json.dumps(rec).encode())

    variant("bad-json", lambda reg, rec, p: write_rec(p, None, raw=b"{not json"))
    variant("empty", lambda reg, rec, p: write_rec(p, None, raw=b""))
    variant("v2", lambda reg, rec, p: write_rec(p, dict(rec, v=2)))
    variant("v-bool", lambda reg, rec, p: write_rec(p, dict(rec, v=True)))
    variant("epoch-mismatch", lambda reg, rec, p: write_rec(
        p, dict(rec, epoch=f"{(reg.id ^ 1):016x}")))
    # pid/fields_sha are diagnostic only: the resolver must not need them
    variant("minimal-record", lambda reg, rec, p: write_rec(
        p, {"v": 1, "epoch": f"{reg.id:016x}", "prefix": rec["prefix"]}), valid=True)
    variant("prefix-empty", lambda reg, rec, p: write_rec(p, dict(rec, prefix="")))
    variant("prefix-not-str", lambda reg, rec, p: write_rec(p, dict(rec, prefix=7)))
    variant("prefix-relative", lambda reg, rec, p: write_rec(p, dict(rec, prefix="m_r0")))
    variant("prefix-outside", lambda reg, rec, p: write_rec(
        p, dict(rec, prefix=os.path.join(outside, "m_r0"))))
    variant("prefix-dotdot", lambda reg, rec, p: write_rec(
        p, dict(rec, prefix=os.path.join(root, "..", os.path.basename(outside), "m_r0"))))
    variant("prefix-root", lambda reg, rec, p: write_rec(p, dict(rec, prefix=root)))
    variant("prefix-sibling", lambda reg, rec, p: write_rec(
        p, dict(rec, prefix=root + "2/m_r0")))
    variant("too-big", lambda reg, rec, p: write_rec(
        p, rec, raw=(json.dumps(dict(rec, pad="x" * 5000))).encode()))
    # a symlink inside root that points outside the root
    link = os.path.join(root, "m_link_r0")
    os.symlink(os.path.join(outside, "m_outside_r0"), link)
    variant("prefix-symlink-out", lambda reg, rec, p: write_rec(p, dict(rec, prefix=link)))
    # names that do not match ^[0-9a-f]{16}\.json$
    for name in ("notalayout.json", "ABCDEF0123456789.json", "0123456789abcde.json",
                 "0123456789abcdef.json.tmp"):
        raw_write(os.path.join(layout_dir(root), name),
                  json.dumps({"v": 1, "epoch": "0" * 16, "pid": 1,
                              "prefix": pref_good, "fields_sha": "e" * 64}).encode())
    res.check(r.prefixes() == (pref_good,), f"bad file name accepted: {r.prefixes()}")

    # dead epochs: clean and unclean records are ignored
    for kind in ("clean", "bad", "abandon"):
        reg = live_epoch(root)
        p = publish(root, reg.id, os.path.join(root, f"m_{kind}_r0"))
        if kind == "clean":
            reg.clean_shutdown()
        elif kind == "bad":
            reg.mark_self_bad()
            reg.abandon()
        else:
            reg.abandon()
        got = r.prefixes()
        res.inj(accepted_bad=(got != (pref_good,)))
        res.check(got == (pref_good,), f"{kind} epoch record used: {got}")
        os.unlink(p)
    try:
        good.abandon()
    except Exception:
        pass


def t_resolver_multi_fields(base, res):
    """0.1.4 finding 4: one WARNING when live prefixes have >1 fields_sha."""
    def capture():
        lg = logging.getLogger(f"nvmekv.test.{id(object())}")
        lg.setLevel(logging.WARNING)
        lg.propagate = False
        msgs = []

        class H(logging.Handler):
            def emit(self, hrec):
                msgs.append(hrec.getMessage())

        h = H()
        lg.addHandler(h)
        return lg, h, msgs

    # two live workers with different fields_sha -> exactly one warning
    root = mk_root(base, "rw")
    a, b = live_epoch(root), live_epoch(root)
    pref_a = os.path.join(root, "m_a_r0")
    pref_b = os.path.join(root, "m_b_r0")
    os.makedirs(pref_a)
    os.makedirs(pref_b)
    publish(root, a.id, pref_a, "a" * 64)
    publish(root, b.id, pref_b, "b" * 64)
    lg, h, msgs = capture()
    try:
        ev = EpochView(os.path.join(root, sb.STATE_DIR, sb.EPOCH_SUBDIR),
                       own=None, mark=False, scan_interval=0.0)
        r = LayoutResolver(root, ev, recheck_s=0.0, logger=lg, scan_interval_s=0.0)
        want = tuple(sorted((pref_a, pref_b)))
        res.check(r.prefixes() == want, "baseline for warning")
        warn = [m for m in msgs if "fields_sha" in m]
        res.check(len(warn) == 1, f"expected one fields_sha warning: {warn}")
        r.prefixes()  # a refresh with the same condition must not log again
        warn = [m for m in msgs if "fields_sha" in m]
        res.check(len(warn) == 1, f"fields_sha warning not once-only: {warn}")
    finally:
        lg.removeHandler(h)
        a.abandon()
        b.abandon()

    # same fields_sha -> no warning
    root2 = mk_root(base, "rw2")
    c, d = live_epoch(root2), live_epoch(root2)
    pref_c = os.path.join(root2, "m_c_r0")
    pref_d = os.path.join(root2, "m_d_r0")
    os.makedirs(pref_c)
    os.makedirs(pref_d)
    publish(root2, c.id, pref_c, "e" * 64)
    publish(root2, d.id, pref_d, "e" * 64)
    lg2, h2, msgs2 = capture()
    try:
        ev = EpochView(os.path.join(root2, sb.STATE_DIR, sb.EPOCH_SUBDIR),
                       own=None, mark=False, scan_interval=0.0)
        r = LayoutResolver(root2, ev, recheck_s=0.0, logger=lg2, scan_interval_s=0.0)
        res.check(r.prefixes() == tuple(sorted((pref_c, pref_d))), "same-sha baseline")
        res.check(not [m for m in msgs2 if "fields_sha" in m],
                  f"warning for a single fields_sha: {msgs2}")
    finally:
        lg2.removeHandler(h2)
        c.abandon()
        d.abandon()


def t_literal_prefix_tombstone(base, res):
    """0.1.4 finding 2: literal worker prefix, realpath only for under-root.
    Covers '//' in the prefix and a symlinked root, each with a tombstone."""
    # (a) duplicate slashes: the worker's literal string contains '//'
    root = mk_root(base, "lp")
    st = mk_store(root, breaker_max=50)
    pref = root + "//m_worker_r0"
    p = block_path(pref, "slash")
    put(st, p, pay(11, 3000))
    ver = mk_verifier(root)
    publish(root, st.epoch.id, pref, "a" * 64)
    got = ver.layout_prefixes()
    res.check(got == (pref,), f"literal prefix not returned: {got}")
    if got:
        cand = got[0] + p[len(pref):]
        res.check(ver.check_paths([cand]) == [True],
                  "valid file under // prefix must be a hit")
        res.check(sb.write_tomb(root, p, os.stat(p)), "cannot write tombstone")
        got = ver.check_paths([cand])
        res.inj(accepted_bad=bool(got[0]))
        res.check(got == [False], f"tombstone under // prefix was missed: {got}")
    st.clean_shutdown()

    # (b) symlinked root: worker publishes/uses the link string, scheduler root
    # is the real directory
    real_root = mk_root(base, "lpr")
    link_root = os.path.join(base, "lpr-link")
    os.symlink(real_root, link_root)
    st = mk_store(real_root, breaker_max=50)
    pref = f"{link_root}/m_worker_r0"
    p = block_path(pref, "link")
    put(st, p, pay(12, 3000))
    ver = mk_verifier(real_root)
    publish(real_root, st.epoch.id, pref, "b" * 64)
    got = ver.layout_prefixes()
    res.check(got == (pref,), f"literal symlink prefix not returned: {got}")
    if got:
        cand = got[0] + p[len(pref):]
        res.check(ver.check_paths([cand]) == [True],
                  "valid file under a symlinked root must be a hit")
        res.check(sb.write_tomb(real_root, p, os.stat(p)), "cannot write tombstone")
        got = ver.check_paths([cand])
        res.inj(accepted_bad=bool(got[0]))
        res.check(got == [False], f"tombstone under a symlinked root was missed: {got}")
    st.clean_shutdown()


def t_verifier_wedged_layout(base, res):
    """0.1.4 finding 3: a hanging layout listdir can not block the caller;
    the verifier is wedged (all lookups MISS) until the listdir returns."""
    root = mk_root(base, "vw")
    st = mk_store(root, breaker_max=50)
    pref = os.path.join(root, "m_worker_r0")
    p = block_path(pref, "wedge")
    put(st, p, pay(13, 3000))
    publish(root, st.epoch.id, pref, "a" * 64)
    ver = mk_verifier(root, lookup_timeout=0.3, io_threads=1)
    res.check(ver.layout_prefixes() == (pref,), "baseline layout prefix")
    gate = threading.Event()
    real_listdir = os.listdir
    ldir = os.path.abspath(layout_dir(root))

    def slow_listdir(path):
        if os.path.abspath(path) == ldir:
            gate.wait(5.0)
        return real_listdir(path)
    os.listdir = slow_listdir
    try:
        t0 = time.monotonic()
        got = ver.layout_prefixes()
        dt = time.monotonic() - t0
        res.inj(accepted_bad=bool(got))
        res.check(got == (), f"wedged layout refresh must give no prefixes: {got}")
        res.check(dt < 1.0, f"layout refresh blocked {dt:.2f}s (deadline 0.3s)")
        res.check(ver._wedged(), "timed-out layout refresh not treated as wedged")
        t0 = time.monotonic()
        got2 = ver.check_paths([p])
        dt2 = time.monotonic() - t0
        res.inj(accepted_bad=bool(got2[0]))
        res.check(got2 == [False], "lookup while wedged must MISS")
        res.check(dt2 < 0.2, f"lookup while wedged took {dt2:.2f}s")
    finally:
        gate.set()
        os.listdir = real_listdir
    ok = False
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3:
        if ver.layout_prefixes() == (pref,) and ver.check_paths([p]) == [True]:
            ok = True
            break
        time.sleep(0.02)
    res.check(ok, "verifier did not recover after the layout listdir returned")
    st.clean_shutdown()


def t_janitor_layouts(base, res):
    """The janitor removes only old layout records of dead epochs."""
    root = mk_root(base, "jl")
    live = live_epoch(root)
    dead_old = live_epoch(root)
    dead_clean = live_epoch(root)
    dead_new = live_epoch(root)
    dead_old.clean_shutdown()
    dead_clean.mark_self_bad()
    dead_clean.abandon()
    dead_new.clean_shutdown()
    p_live = publish(root, live.id, os.path.join(root, "m_live_r0"))
    p_old = publish(root, dead_old.id, os.path.join(root, "m_old_r0"))
    p_bad = publish(root, dead_clean.id, os.path.join(root, "m_bad_r0"))
    p_new = publish(root, dead_new.id, os.path.join(root, "m_new_r0"))
    junk = os.path.join(layout_dir(root), "notalayout.json")
    raw_write(junk, b"x")
    tmp_old = os.path.join(layout_dir(root), f"{live.id:016x}.json.aaaa.tmp")
    tmp_new = os.path.join(layout_dir(root), f"{live.id:016x}.json.bbbb.tmp")
    raw_write(tmp_old, b"orphan")
    raw_write(tmp_new, b"orphan")
    old = time.time() - 7200
    for p in (p_live, p_old, p_bad, junk, tmp_old):
        os.utime(p, (old, old))
    cmd = [sys.executable, os.path.join(ROOT, "tools", "janitor.py"),
           "--root", root, "--expect-volume-id", VOL]
    r = subprocess.run(cmd, capture_output=True, text=True)
    res.check(r.returncode == 0, f"janitor dry-run rc={r.returncode}: {r.stderr[-200:]}")
    res.check(all(os.path.exists(p) for p in (p_live, p_old, p_bad, p_new, junk,
                                              tmp_old, tmp_new)),
              "dry-run deleted a layout record or tmp file")
    r = subprocess.run(cmd + ["--apply"], capture_output=True, text=True)
    res.check(r.returncode == 0, f"janitor apply rc={r.returncode}: {r.stderr[-200:]}")
    res.check(os.path.exists(p_live), "live epoch's old record was deleted")
    res.check(not os.path.exists(p_old), "dead clean epoch's old record was kept")
    res.check(not os.path.exists(p_bad), "dead unclean epoch's old record was kept")
    res.check(os.path.exists(p_new), "dead epoch's NEW record was deleted")
    res.check(os.path.exists(junk), "foreign file in layout/ was deleted")
    res.check(not os.path.exists(tmp_old), "old orphaned layout tmp was kept")
    res.check(os.path.exists(tmp_new), "NEW orphaned layout tmp was deleted")
    live.abandon()


def t_backend_publish(base, res):
    """SafeFSBackend publishes its FileMapper prefix (container only)."""
    try:
        import torch  # noqa
        import vllm.v1.kv_offload.fs.worker  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_backend as m

    class FM:
        def __init__(self, root, base_name="m_abc", rank=0, fields=None, bad=False):
            self.base_path = f"{root}/{base_name}"
            self.rank = rank
            self._fields = fields if fields is not None else {"model_name": base_name}
            self._bad = bad

        @property
        def fields(self):
            if self._bad:
                raise RuntimeError("no fields")
            return self._fields

    cfg = {"nvmekv_expect_volume_id": VOL, "nvmekv_io_threads": 2}
    root = mk_root(base, "bp")
    fields = {"model_name": "m_abc", "tp_size": 1, "replicated_layout": True}
    fm = FM(root, rank=3, fields=fields)
    be = m.SafeFSBackend(file_mapper=fm, blocks_per_file=1, device=torch.device("cpu"),
                         kv_caches=None, root_dir=root, extra_config=cfg)
    res.check(be._store.enabled and be._store.epoch is not None, "backend not enabled")
    if be._store.epoch is not None:
        p = layout_path(root, be._store.epoch.id)
        res.check(os.path.exists(p), "layout record not published")
        if os.path.exists(p):
            rec = json.loads(file_bytes(p))
            res.check(rec.get("v") == 1
                      and rec.get("epoch") == f"{be._store.epoch.id:016x}"
                      and rec.get("pid") == os.getpid()
                      and rec.get("prefix") == f"{fm.base_path}_r{fm.rank}"
                      and rec.get("fields_sha") == sha_fields(fields),
                      f"bad layout record: {rec}")
    res.check(not [f for f in os.listdir(layout_dir(root)) if f.endswith(".tmp")],
              "layout tmp left behind")
    be.shutdown()
    # publication failure must not disable the backend (only the scheduler misses)
    root2 = mk_root(base, "bp2")
    be2 = m.SafeFSBackend(file_mapper=FM(root2, bad=True), blocks_per_file=1,
                          device=torch.device("cpu"), kv_caches=None,
                          root_dir=root2, extra_config=cfg)
    res.check(be2._store.enabled, "failed publication disabled the backend")
    res.check(not [f for f in os.listdir(layout_dir(root2)) if f.endswith(".json")]
              if os.path.isdir(layout_dir(root2)) else True, "bad FM published a record")
    be2.shutdown()
    # a relative root_dir disables the backend with a clear message and never
    # publishes a (cwd-dependent) layout record
    root3 = mk_root(base, "bp3")
    cwd = os.getcwd()
    try:
        os.chdir(base)
        be3 = m.SafeFSBackend(file_mapper=FM(root3), blocks_per_file=1,
                              device=torch.device("cpu"), kv_caches=None,
                              root_dir=os.path.relpath(root3, base),
                              extra_config=cfg)
        res.inj(accepted_bad=be3._store.enabled)
        res.check(not be3._store.enabled, "relative root_dir enabled the backend")
        res.check("absolute" in (be3._store.disabled_reason or ""),
                  f"unclear relative-root error: {be3._store.disabled_reason!r}")
        res.check(not os.path.isdir(layout_dir(root3)),
                  "relative root_dir published a layout record")
        be3.shutdown()
    finally:
        os.chdir(cwd)
    # 0.1.6 finding 6: every silent _publish_layout return logs a WARNING
    msgs = []

    class H(logging.Handler):
        def emit(self, hrec):
            msgs.append(hrec.getMessage())

    h = H()
    # the suite silences the "nvmekv" root logger (CRITICAL); the backend logger
    # needs its own WARNING level or the records never reach this handler
    old_level = m.logger.level
    m.logger.setLevel(logging.WARNING)
    m.logger.addHandler(h)
    try:
        root4 = tempfile.mkdtemp(prefix="bp4", dir=base)  # no sentinel
        be4 = m.SafeFSBackend(file_mapper=FM(root4), blocks_per_file=1,
                              device=torch.device("cpu"), kv_caches=None,
                              root_dir=root4, extra_config=cfg)
        res.inj(accepted_bad=be4._store.enabled)
        res.check(any("no layout record published" in x for x in msgs),
                  f"disabled backend published silently: {msgs[-5:]}")
        be4.shutdown()
        msgs.clear()
        root5 = mk_root(base, "bp5")
        be5 = m.SafeFSBackend(file_mapper=FM(root5), blocks_per_file=1,
                              device=torch.device("cpu"), kv_caches=None,
                              root_dir=root5, extra_config=cfg)
        os.unlink(os.path.join(root5, sb.SENTINEL_NAME))
        be5._publish_layout(FM(root5), root5)
        res.check(any("no layout record published" in x and "mount guard" in x
                      for x in msgs),
                  f"mount-guard publication returned silently: {msgs[-5:]}")
        be5.shutdown()
    finally:
        m.logger.removeHandler(h)
        m.logger.setLevel(old_level)


def t_manager_no_fs_on_caller(base, res):
    """0.1.5 finding 3: no realpath/lstat/stat on the caller thread.

    A hung mount may keep the verifier's daemon threads busy, but
    batch_lookup and the prefix diagnostic must return within the deadline."""
    try:
        import vllm.v1.kv_offload.fs.manager  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_spec as sp
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key

    class FM:
        def __init__(self, root, base_name, rank=0):
            self.base_path = f"{root}/{base_name}"
            self.rank = rank
            self.fields = {"model_name": base_name}

        def get_file_name(self, key):
            h = key[:-4].hex()
            g = int.from_bytes(key[-4:], "big")
            return f"{self.base_path}_r{self.rank}/{h[:3]}/{h[3:5]}_g{g}/{h}.bin"

    def key(i):
        return make_offload_key(hashlib.blake2b(f"nofs{i}".encode(), digest_size=32).digest(), 0)

    root = mk_root(base, "nf")
    st = mk_store(root, breaker_max=50)
    wfm, sfm = FM(root, "m_worker"), FM(root, "m_sched")
    k = key(1)
    put(st, wfm.get_file_name(k), pay(1, 3000))
    publish(root, st.epoch.id, f"{wfm.base_path}_r{wfm.rank}")

    for name, owner, attr in (("realpath", os.path, "realpath"),
                              ("lstat", os, "lstat"),
                              ("stat", os, "stat")):
        ver = mk_verifier(root, lookup_timeout=0.3, io_threads=1)
        vm = sp.VerifyingLookupManager(sfm, ver)
        gate = threading.Event()
        real = getattr(owner, attr)

        def stuck(*a, **kw):
            gate.wait(5.0)
            return real(*a, **kw)
        setattr(owner, attr, stuck)
        try:
            # the diagnostic itself must not touch the file system
            t0 = time.monotonic()
            vm._note_prefixes((f"{wfm.base_path}_r{wfm.rank}",))
            dt_note = time.monotonic() - t0
            res.inj(accepted_bad=(dt_note > 0.1))
            res.check(dt_note < 0.1,
                      f"_note_prefixes blocked {dt_note:.2f}s on a hung {name}")
            t0 = time.monotonic()
            out = list(vm.batch_lookup([k], ReqContext(req_id=name)))
            dt = time.monotonic() - t0
            res.inj(accepted_bad=any(out))
            res.check(out == [False], f"hung {name}: batch_lookup must MISS: {out}")
            res.check(dt < 1.0,
                      f"hung {name}: caller blocked {dt:.2f}s (deadline 0.3s)")
        finally:
            setattr(owner, attr, real)
            gate.set()
    st.clean_shutdown()


def t_one_deadline(base, res):
    """0.1.5 finding 4: healthy/layout/probes share ONE absolute deadline."""
    try:
        import vllm.v1.kv_offload.fs.manager  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_spec as sp
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key

    class FM:
        base_path = "/tmp/nvmekv-deadline"
        rank = 0

        def get_file_name(self, key):
            return f"{self.base_path}_r0/{key[:-4].hex()}.bin"

    class Spy:
        lookup_timeout = 2.0
        prefix = FM.base_path + "_r0"

        def __init__(self):
            self.calls = []

        def healthy(self, deadline=None):
            self.calls.append(("healthy", deadline))
            return True

        def layout_prefixes(self, deadline=None):
            self.calls.append(("layout", deadline))
            return (self.prefix,)

        def check_paths(self, paths, deadline=None):
            self.calls.append(("probe", deadline))
            return [False] * len(paths)

    k = make_offload_key(hashlib.blake2b(b"dl", digest_size=32).digest(), 0)
    spy = Spy()
    vm = sp.VerifyingLookupManager(FM(), spy)
    t0 = time.monotonic()
    list(vm.batch_lookup([k], ReqContext(req_id="dl1")))
    batch_dl = {c[1] for c in spy.calls}
    res.check(len(batch_dl) == 1 and None not in batch_dl,
              f"batch_lookup did not pass one deadline: {spy.calls}")
    res.check(all(d <= t0 + spy.lookup_timeout + 0.01 for d in batch_dl),
              "batch_lookup deadline exceeds the lookup timeout")

    spy2 = Spy()
    mgr = sp.SafeFSOffloadingManager(FM(), 100, spy2, recheck_s=0.0)
    mgr._index[k] = None
    mgr._verified[k] = float("-inf")
    t0 = time.monotonic()
    r = mgr.lookup(k, ReqContext(req_id="dl2"))
    res.inj(accepted_bad=(r is not LookupResult.MISS))
    res.check(r is LookupResult.MISS, f"spy lookup must MISS: {r}")
    calls = {name: dl for name, dl in spy2.calls}
    res.check(set(calls) == {"healthy", "layout", "probe"},
              f"lookup did not call all steps: {spy2.calls}")
    res.check(len(set(calls.values())) == 1,
              f"lookup used stacked deadlines: {spy2.calls}")
    res.check(all(d <= t0 + spy2.lookup_timeout + 0.01 for d in calls.values()),
              "lookup deadline exceeds the lookup timeout")
    mgr.shutdown()


def t_real_file_mapper(base, res):
    """0.1.5 finding 7: real vLLM FileMapper, TP4 ranks, parallel-agnostic
    scheduler -> scheduler candidate == worker get_file_name() byte-identical."""
    try:
        from vllm.v1.kv_offload.file_mapper import FileMapper
        import vllm.v1.kv_offload.fs.manager  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import inspect
    import nvmekv.safe_fs_spec as sp
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key

    root = mk_root(base, "rfm")
    st = mk_store(root, breaker_max=50)
    params = inspect.signature(FileMapper.__init__).parameters
    common = dict(root_dir=root, model_name="meta-llama/Llama-3-8B",
                  tokens_per_hash=16, blocks_per_file=1, pp_size=1,
                  pcp_size=1, dcp_size=1, dtype="bfloat16",
                  inference_engine="vllm",
                  kv_cache_groups=[{"tokens_per_block": 16,
                                    "layer_names": ["model.layers.0.self_attn.attn"]}])
    common = {k: v for k, v in common.items() if k in params}
    workers = []
    for rank in range(4):
        kw = dict(common, tp_size=4, rank=rank)
        if "replicated_layout" in params:
            kw["replicated_layout"] = False
        workers.append(FileMapper(**kw))
    kw = dict(common, tp_size=1, rank=0)
    if "parallel_agnostic" in params:
        kw["parallel_agnostic"] = True
    if "replicated_layout" in params:
        kw["replicated_layout"] = False
    sfm = FileMapper(**kw)
    res.inj(accepted_bad=(sfm.base_path == workers[0].base_path))
    res.check(sfm.base_path != workers[0].base_path,
              "scheduler and worker FileMapper share the same base path (test too weak)")

    key = make_offload_key(hashlib.blake2b(b"real-fm", digest_size=32).digest(), 0)
    prefixes = {}
    epochs = [st.epoch] + [live_epoch(root) for _ in range(3)]
    for rank, (wfm, ep) in enumerate(zip(workers, epochs)):
        p = wfm.get_file_name(key)
        put(st, p, pay(20 + rank, 3000))
        pref = f"{wfm.base_path}_r{wfm.rank}"
        publish(root, ep.id, pref, sha_fields(wfm.fields))
        prefixes[pref] = wfm
    ver = mk_verifier(root)

    def look(mgr, k, ctx):
        for _ in range(100):
            r = mgr.lookup(k, ctx)
            mgr.on_schedule_end(None)
            if r is not LookupResult.RETRY:
                return r
            time.sleep(0.02)
        return LookupResult.RETRY

    mgr = sp.SafeFSOffloadingManager(sfm, 100, ver, recheck_s=0.0)
    r = look(mgr, key, ReqContext(req_id="rfm1"))
    res.inj(accepted_bad=(r is not LookupResult.HIT))
    res.check(r is LookupResult.HIT, f"TP4 worker files must hit: {r}")
    got = tuple(ver.layout_prefixes())
    res.check(set(got) == set(prefixes), f"published prefixes differ: {got}")
    cands = mgr._fs_lookup._key_paths(key, got)
    res.check(len(cands) == 4, f"expected 4 TP4 candidates, got {cands}")
    for cand in cands:
        match = [p for p in got if cand.startswith(p + "/")]
        res.check(len(match) == 1, f"candidate under no/ambiguous prefix: {cand}")
        if len(match) == 1 and match[0] in prefixes:
            want = prefixes[match[0]].get_file_name(key)
            res.inj(accepted_bad=(cand.encode() != want.encode()))
            res.check(cand.encode() == want.encode(),
                      f"candidate != worker get_file_name(): {cand!r} != {want!r}")
    os.unlink(workers[2].get_file_name(key))
    mgr2 = sp.SafeFSOffloadingManager(sfm, 100, mk_verifier(root), recheck_s=0.0)
    r2 = look(mgr2, key, ReqContext(req_id="rfm2"))
    res.inj(accepted_bad=(r2 is not LookupResult.MISS))
    res.check(r2 is LookupResult.MISS, f"one missing TP4 rank must MISS: {r2}")
    mgr.shutdown()
    mgr2.shutdown()
    st.clean_shutdown()
    for ep in epochs[1:]:
        ep.abandon()


def t_manager_layouts(base, res):
    """HIT only with a live worker prefix; all candidates must be valid
    (container only, needs the real vllm manager classes)."""
    try:
        import vllm.v1.kv_offload.fs.manager  # noqa
    except Exception as e:
        res.notes.append(f"SKIPPED: vllm not importable here ({type(e).__name__})")
        res.skipped = True
        return
    import nvmekv.safe_fs_spec as sp
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key

    class FM:
        def __init__(self, root, base_name, rank=0):
            self.base_path = f"{root}/{base_name}"
            self.rank = rank
            self.fields = {"model_name": base_name, "tp_size": 1}

        def get_file_name(self, key):
            h = key[:-4].hex()
            g = int.from_bytes(key[-4:], "big")
            return (f"{self.base_path}_r{self.rank}/{h[:3]}/{h[3:5]}_g{g}/{h}.bin")

    def key(i):
        return make_offload_key(hashlib.blake2b(f"lay{i}".encode(), digest_size=32).digest(), 0)

    def publish_layout(root, st, fm):
        sb.write_layout(root, st.epoch.id, os.getpid(),
                        f"{fm.base_path}_r{fm.rank}", sha_fields(fm.fields))

    def new_mgr(root, fm):
        return sp.SafeFSOffloadingManager(fm, 100, mk_verifier(root), recheck_s=0.0)

    def look(mgr, k, ctx):
        for _ in range(100):
            r = mgr.lookup(k, ctx)
            mgr.on_schedule_end(None)
            if r is not LookupResult.RETRY:
                return r
            time.sleep(0.02)
        return LookupResult.RETRY

    # 1) no layout -> MISS, even though a valid worker file exists
    root = mk_root(base, "ml")
    st = mk_store(root, breaker_max=50)
    wfm = FM(root, "m_worker_053e8d91b48b")
    sfm = FM(root, "m_sched_af6f85e1c127")
    k1 = key(1)
    put(st, wfm.get_file_name(k1), pay(1, 3000))
    res.check(not os.path.exists(sfm.get_file_name(k1)), "scheduler prefix must differ")
    mgr = new_mgr(root, sfm)
    res.inj(accepted_bad=look(mgr, k1, ReqContext(req_id="a")) is not LookupResult.MISS)
    mgr.shutdown()

    # 2) live worker publishes its prefix -> HIT under the foreign prefix
    publish_layout(root, st, wfm)
    mgr = new_mgr(root, sfm)
    res.check(look(mgr, k1, ReqContext(req_id="b")) is LookupResult.HIT,
              "valid file under the live worker prefix must hit")
    mgr.shutdown()
    st.clean_shutdown()

    # 3) two different prefixes: HIT only while BOTH candidates are valid
    root = mk_root(base, "ml2")
    st1, st2 = mk_store(root, breaker_max=50), mk_store(root, breaker_max=50)
    f1, f2 = FM(root, "m_worker_a"), FM(root, "m_worker_b", rank=1)
    k2 = key(2)
    put(st1, f1.get_file_name(k2), pay(2, 3000))
    put(st2, f2.get_file_name(k2), pay(2, 3000))
    publish_layout(root, st1, f1)
    publish_layout(root, st2, f2)
    mgr = new_mgr(root, sfm)
    res.check(look(mgr, k2, ReqContext(req_id="c")) is LookupResult.HIT,
              "valid under both prefixes must hit")
    # 3b) an additional LIVE epoch without a layout record -> no prefixes -> MISS
    extra = live_epoch(root)
    mgr_inc = new_mgr(root, sfm)
    res.inj(accepted_bad=look(mgr_inc, k2, ReqContext(req_id="c2")) is not LookupResult.MISS)
    mgr_inc.shutdown()
    extra.abandon()
    bad = bytearray(file_bytes(f2.get_file_name(k2)))
    bad[20] ^= 1
    raw_write(f2.get_file_name(k2), bytes(bad))
    mgr2 = new_mgr(root, sfm)
    res.inj(accepted_bad=look(mgr2, k2, ReqContext(req_id="d")) is not LookupResult.MISS)
    mgr.shutdown()
    mgr2.shutdown()
    st1.clean_shutdown()
    st2.clean_shutdown()

    # 4) the timed recheck in SafeFSOffloadingManager.lookup uses all prefixes
    root = mk_root(base, "ml3")
    st3, st4 = mk_store(root, breaker_max=50), mk_store(root, breaker_max=50)
    f3, f4 = FM(root, "m_worker_c"), FM(root, "m_worker_d", rank=1)
    k3 = key(3)
    put(st3, f3.get_file_name(k3), pay(3, 3000))
    put(st4, f4.get_file_name(k3), pay(3, 3000))
    publish_layout(root, st3, f3)
    publish_layout(root, st4, f4)
    mgr = new_mgr(root, sfm)
    ctx = ReqContext(req_id="e")
    res.check(look(mgr, k3, ctx) is LookupResult.HIT, "recheck baseline hit")
    mgr.complete_store([k3], ctx, trigger=None, success=True)
    res.check(k3 in mgr._index, "stored key not in the index")
    bad = bytearray(file_bytes(f4.get_file_name(k3)))
    bad[20] ^= 1
    raw_write(f4.get_file_name(k3), bytes(bad))
    r = look(mgr, k3, ReqContext(req_id="f"))
    res.inj(accepted_bad=r is not LookupResult.MISS)
    res.check(k3 not in mgr._index, "failed recheck kept the key in the index")
    mgr.shutdown()
    st3.clean_shutdown()
    st4.clean_shutdown()

    # 5) dead epochs (clean and unclean) publish no usable prefix
    for mode in ("clean", "unclean"):
        root = mk_root(base, "ml4")
        st5 = mk_store(root, breaker_max=50)
        f5 = FM(root, "m_worker_e")
        k4 = key(4)
        put(st5, f5.get_file_name(k4), pay(4, 3000))
        publish_layout(root, st5, f5)
        if mode == "clean":
            st5.clean_shutdown()
        else:
            st5.epoch.abandon()
        mgr = new_mgr(root, sfm)
        res.inj(accepted_bad=look(mgr, k4, ReqContext(req_id="g")) is not LookupResult.MISS)
        mgr.shutdown()

    # 6) a hanging layout listdir must not block batch_lookup beyond the deadline
    root = mk_root(base, "ml5")
    st6 = mk_store(root, breaker_max=50)
    f6 = FM(root, "m_worker_g")
    k5 = key(5)
    put(st6, f6.get_file_name(k5), pay(5, 3000))
    publish_layout(root, st6, f6)
    ver = mk_verifier(root, lookup_timeout=0.3, io_threads=1)
    mgr = sp.SafeFSOffloadingManager(sfm, 100, ver, recheck_s=0.0)
    gate = threading.Event()
    real_listdir = os.listdir
    ldir = os.path.abspath(layout_dir(root))

    def slow_listdir(path):
        if os.path.abspath(path) == ldir:
            gate.wait(5.0)
        return real_listdir(path)
    os.listdir = slow_listdir
    try:
        t0 = time.monotonic()
        out = list(mgr._fs_lookup.batch_lookup([k5], ReqContext(req_id="h")))
        dt = time.monotonic() - t0
        res.inj(accepted_bad=any(out))
        res.check(out == [False], f"wedged batch_lookup must MISS: {out}")
        res.check(dt < 1.0, f"batch_lookup blocked {dt:.2f}s (deadline 0.3s)")
    finally:
        gate.set()
        os.listdir = real_listdir
    mgr.shutdown()
    st6.clean_shutdown()


TESTS = [t_resolver_empty, t_resolver_live, t_resolver_completeness,
         t_resolver_live_bad, t_resolver_unknown, t_resolver_marker_gone,
         t_resolver_cache_signature, t_resolver_invalid_warning,
         t_relative_root, t_resolver_filters, t_resolver_multi_fields, t_literal_prefix_tombstone,
         t_verifier_wedged_layout,
         t_janitor_layouts, t_janitor_unknown, t_janitor_tmp_min_age,
         t_scan_snapshot, t_scan_throttle, t_missing_running_unknown,
         t_unknown_epoch_report, t_janitor_retired_epochs, t_require_vllm_env,
         t_backend_publish, t_manager_no_fs_on_caller, t_one_deadline,
         t_real_file_mapper, t_manager_layouts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=os.path.join(ROOT, "tmp"))
    ap.add_argument("--json")
    ap.add_argument("--only")
    a = ap.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    base = tempfile.mkdtemp(prefix="layout", dir=a.tmp)
    out = []
    try:
        for fn in TESTS:
            if a.only and a.only not in fn.__name__:
                continue
            r = Res(fn.__name__[2:])
            t0 = time.time()
            try:
                fn(base, r)
            except Exception:
                r.ok = False
                r.notes.append("EXCEPTION " + traceback.format_exc()[-700:])
            r.ok = r.ok and r.bad == 0
            if os.environ.get("NVMEKV_REQUIRE_VLLM") == "1" and r.skipped:
                # Container runs must never be vacuous: a vLLM case that
                # skipped there means the suite did not test what it claims.
                r.ok = False
                r.notes.append("FAIL: vLLM required (NVMEKV_REQUIRE_VLLM=1) "
                               "but the case was SKIPPED")
            print(f"{'PASS' if r.ok else 'FAIL'} {r.name:18s} injected={r.injected:4d} "
                  f"accepted_bad={r.bad} ({time.time() - t0:.1f}s)"
                  f"{' SKIPPED' if r.skipped else ''}", flush=True)
            for n in r.notes:
                print("     ", n[:400])
            out.append(dict(name=r.name, injected=r.injected, accepted_bad=r.bad,
                            passed=r.ok, notes="; ".join(r.notes)[:600]))
    finally:
        shutil.rmtree(base, ignore_errors=True)
    bad = sum(o["accepted_bad"] for o in out)
    print(f"TOTAL injected={sum(o['injected'] for o in out)} accepted_bad={bad} "
          f"all_passed={all(o['passed'] for o in out)}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return 0 if bad == 0 and all(o["passed"] for o in out) else 1


if __name__ == "__main__":
    sys.exit(main())
