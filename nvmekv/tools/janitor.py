#!/usr/bin/env python3
"""nvmekv janitor.  DRY-RUN by default; pass --apply to delete.

Removes: stale *.tmp (older than max(300 s, --tmp-age-s); including orphans in
.nvmekv/layout/), block files with bad header / foreign namespace fingerprint /
unclean or unknown epoch, then oldest files until total size <= --max-bytes *
--target-fraction.  Prunes unreferenced epoch markers with --prune-epochs and
always removes layout publications only when the epoch is PROVABLY dead (the
running lock could be acquired, a clean marker proves a clean shutdown, or a
retired `.bad` without `.running` proves the lock takeover) and older than
1 h.  Unknown liveness never deletes anything and is reported as blocking all
hits.  Refuses to run
without a matching sentinel.  Other files in root (e.g. FileMapper config
files) are untouched.  Safe against a running engine (atomic unlinks; stale
lookups just miss on load), but epoch quarantine is most meaningful with the
engine stopped.
"""
import argparse
import json
import os
import sys
import time

# Prefer the source checkout next to this script (repo tests must use the
# checked-out code); otherwise fall back to the installed package.
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir(os.path.join(_SRC, "nvmekv")):
    sys.path.insert(0, _SRC)
from nvmekv.safe_blockfile import (BAD_SUBDIR, EPOCH_SUBDIR, HDR_SIZE, LAYOUT_RE,  # noqa: E402
                            LAYOUT_SUBDIR, STATE_DIR, CorruptFileError,
                            epoch_dead, namespace_fingerprint, parse_header,
                            read_sentinel, scan_epochs_report)

TMP_AGE_MIN_S = 300.0  # hard lower bound for deleting any *.tmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--expect-volume-id", required=True)
    ap.add_argument("--weights-fp")
    ap.add_argument("--image-id")
    ap.add_argument("--extra-ns", default="")
    ap.add_argument("--max-bytes", type=int, default=0, help="0 = no capacity limit")
    ap.add_argument("--target-fraction", type=float, default=0.9)
    ap.add_argument("--tmp-age-s", type=float, default=3600,
                    help="minimum age of *.tmp before deletion (hard minimum 300 s)")
    ap.add_argument("--prune-epochs", action="store_true")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    # Never delete a tmp file that a live writer could still be filling, even
    # if the operator configured a smaller age.
    tmp_age = max(TMP_AGE_MIN_S, float(a.tmp_age_s))

    try:
        sent = read_sentinel(a.root)
    except Exception as e:
        print(f"REFUSED: sentinel missing/invalid: {e}")
        return 2
    if sent.get("volume_id") != a.expect_volume_id:
        print("REFUSED: volume id mismatch")
        return 2
    ns = sent.get("ns") or {}
    wfp = a.weights_fp or ns.get("weights_fp") or ""
    img = a.image_id or ns.get("image_id") or ""
    ns_fp = namespace_fingerprint(a.expect_volume_id, wfp, img, a.extra_ns)
    edir = os.path.join(a.root, STATE_DIR, EPOCH_SUBDIR)
    good, bad, unknown = scan_epochs_report(edir, mark=False)
    now = time.time()
    # Unknown liveness (unreadable .running, missing marker without proof)
    # makes the scheduler return NO prefixes: every lookup MISS.  Never let
    # this be a silent condition.
    if unknown:
        print(f"BLOCKIERT ALLE TREFFER: {len(unknown)} Epoche(n) mit unbekannter "
              f"Lebendigkeit; der Scheduler liefert keine Praefixe, bis sie lesbar "
              f"oder nachweislich tot sind")
        for eid, why in sorted(unknown.items()):
            print(f"  {eid:016x}: {why}")
    keep, rm = [], {"tmp": [], "foreign_or_bad": [], "capacity": []}
    referenced = set()
    for dp, dn, fn in os.walk(a.root):
        if os.path.basename(dp) == STATE_DIR and os.path.dirname(dp) == a.root.rstrip("/"):
            dn[:] = []
            continue
        for n in fn:
            p = os.path.join(dp, n)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if n.endswith(".tmp"):
                if now - st.st_mtime > tmp_age:
                    rm["tmp"].append((p, st.st_size))
                continue
            if not n.endswith(".bin"):
                continue
            try:
                with open(p, "rb") as f:
                    h = parse_header(f.read(HDR_SIZE))
                if h["ns"] != ns_fp:
                    raise CorruptFileError("foreign ns")
                referenced.add(h["epoch"])
                if h["epoch"] in bad or h["epoch"] not in good:
                    raise CorruptFileError("epoch")
                if st.st_size != HDR_SIZE + h["plen"]:
                    raise CorruptFileError("size")
            except (CorruptFileError, OSError):
                rm["foreign_or_bad"].append((p, st.st_size))
                continue
            keep.append((st.st_mtime, p, st.st_size))
    total = sum(s for _, _, s in keep)
    if a.max_bytes and total > a.max_bytes:
        target = a.max_bytes * a.target_fraction
        for _, p, s in sorted(keep):
            if total <= target:
                break
            rm["capacity"].append((p, s))
            total -= s
    prune = []
    # Worker-prefix publications are only useful while their epoch is alive.
    # Delete a record only when the epoch is PROVEN dead (the running flock is
    # free and acquirable, a clean marker proves a clean shutdown, or a
    # retired `.bad` without `.running` proves the lock takeover).  If the
    # liveness test cannot tell, keep the record: deleting it would be
    # irreversible while a live worker may still serve files.
    ldir = os.path.join(a.root, STATE_DIR, LAYOUT_SUBDIR)
    if os.path.isdir(ldir):
        try:
            lnames = os.listdir(ldir)
        except OSError:
            lnames = []
        for n in lnames:
            p = os.path.join(ldir, n)
            if n.endswith(".tmp"):
                # write_layout publishes atomically; a *.tmp here is an orphan
                # of a crashed/failed publication, never a valid record
                try:
                    st = os.stat(p)
                    if now - st.st_mtime > tmp_age:
                        rm["tmp"].append((p, st.st_size))
                except OSError:
                    continue
                continue
            m = LAYOUT_RE.fullmatch(n)
            if m is None:
                continue
            if not epoch_dead(edir, int(m.group(1), 16)):
                continue  # live or liveness unknown: never delete
            try:
                if now - os.stat(p).st_mtime > 3600:
                    prune.append(p)
            except OSError:
                continue
    kept_markers = []
    if a.prune_epochs and os.path.isdir(edir):
        for n in os.listdir(edir):
            if n.endswith(".bad"):
                try:
                    eid = int(n.split(".")[0], 16)
                except ValueError:
                    continue
                if eid in referenced:
                    continue
                # Never remove the only tombstone of an epoch whose lock is
                # not PROVABLY free: that could upgrade a live tainted epoch.
                if not epoch_dead(edir, eid):
                    kept_markers.append(n)
                    continue
                prune.append(os.path.join(edir, n))
            elif n.endswith(".clean"):
                try:
                    eid = int(n.split(".")[0], 16)
                except ValueError:
                    continue
                if eid not in referenced:
                    prune.append(os.path.join(edir, n))
            elif n.endswith(".starting") and now - os.stat(os.path.join(edir, n)).st_mtime > 3600:
                prune.append(os.path.join(edir, n))
    bdir = os.path.join(a.root, STATE_DIR, BAD_SUBDIR)  # tombstones of files that could not be unlinked
    if a.prune_epochs and os.path.isdir(bdir):
        for n in os.listdir(bdir):
            tp = os.path.join(bdir, n)
            try:
                with open(tp) as f:
                    t = json.load(f)
                cur = os.lstat(t["path"])
                same = (cur.st_dev, cur.st_ino, cur.st_size, cur.st_mtime_ns) == (
                    t["dev"], t["ino"], t["size"], t["mtime_ns"])
            except FileNotFoundError:
                same = False  # the file is gone (or tombstone vanished)
            except (OSError, ValueError, KeyError):
                continue
            if not same:
                prune.append(tp)
    for k, lst in rm.items():
        print(f"{k}: {len(lst)} files, {sum(s for _, s in lst)} bytes")
    if kept_markers:
        print(f"epoch .bad markers kept (lock not provably free): "
              f"{len(kept_markers)}: {sorted(kept_markers)}")
    print(f"kept: {len(keep) - len(rm['capacity'])} files; epoch markers to prune: {len(prune)}")
    if not a.apply:
        print("dry-run: nothing deleted (use --apply)")
        return 0
    n_del = 0
    for lst in rm.values():
        for p, _ in lst:
            try:
                os.unlink(p)
                n_del += 1
            except FileNotFoundError:
                pass
    for p in prune:
        try:
            os.unlink(p)
        except OSError:
            pass
    print(f"deleted {n_del} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
