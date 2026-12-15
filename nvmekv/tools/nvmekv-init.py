#!/usr/bin/env python3
"""nvmekv-init: sentinel, weights fingerprint, image id.

  nvmekv-init.py init --root DIR [--volume-id ID] [--weights-dir D] [--image-id X | --image-from-docker NAME]
  nvmekv-init.py fingerprint --weights-dir D [--cache FILE] [--all]
  nvmekv-init.py show --root DIR

`init` never creates DIR (the mount must exist); pass --create-root only
deliberately.  The sentinel proves "this is the right filesystem".
"""
import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time

try:
    import nvmekv  # noqa: F401  (installed package)
except ImportError:  # source checkout: tools/ sits next to nvmekv/
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nvmekv.safe_blockfile import (SENTINEL_NAME, get_fs_uuid, read_sentinel,  # noqa: E402
                            write_sentinel)

PATTERNS = (".safetensors", ".bin", ".gguf", ".pt", ".pth", ".json", ".model")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def weights_fingerprint(wdir, cache_path=None, all_files=False):
    """sha256 over sorted 'relpath size sha256' lines.  File hashes are cached
    keyed by (relpath, size, mtime_ns); any change recomputes that file."""
    cache = {}
    if cache_path and os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path))
        except Exception:
            cache = {}
    files = []
    for dp, dn, fn in os.walk(wdir):
        dn[:] = sorted(d for d in dn if not d.startswith("."))
        for n in sorted(fn):
            if n.startswith("."):
                continue
            if all_files or n.endswith(PATTERNS):
                files.append(os.path.join(dp, n))
    if not files:
        raise SystemExit(f"no weight files found in {wdir}")
    lines, new_cache, hashed = [], {}, 0
    for p in files:
        rel = os.path.relpath(p, wdir).replace(os.sep, "/")
        st = os.stat(p)
        key = f"{rel}|{st.st_size}|{st.st_mtime_ns}"
        h = cache.get(key)
        if h is None:
            h = file_sha256(p)
            hashed += 1
        new_cache[key] = h
        lines.append(f"{rel} {st.st_size} {h}")
    if cache_path:
        tmp = cache_path + ".new"
        json.dump(new_cache, open(tmp, "w"))
        os.replace(tmp, cache_path)
    fp = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return fp, len(files), hashed


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init")
    a.add_argument("--root", required=True)
    a.add_argument("--volume-id")
    a.add_argument("--weights-dir")
    a.add_argument("--weights-cache")
    a.add_argument("--image-id")
    a.add_argument("--image-from-docker")
    a.add_argument("--create-root", action="store_true")
    a.add_argument("--force", action="store_true", help="replace existing sentinel")
    f = sub.add_parser("fingerprint")
    f.add_argument("--weights-dir", required=True)
    f.add_argument("--cache")
    f.add_argument("--all", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("--root", required=True)
    args = ap.parse_args()

    if args.cmd == "fingerprint":
        fp, n, hashed = weights_fingerprint(args.weights_dir, args.cache, args.all)
        print(fp)
        print(f"files={n} newly_hashed={hashed}", file=sys.stderr)
        return 0
    if args.cmd == "show":
        try:
            d = read_sentinel(args.root)
        except (OSError, ValueError) as e:
            raise SystemExit(f"no valid nvmekv sentinel in {args.root}: {e}")
        d["fs_uuid_actual"] = get_fs_uuid(args.root)
        print(json.dumps(d, indent=1, sort_keys=True))
        return 0
    # init
    root = args.root
    if not os.path.isdir(root):
        if not args.create_root:
            raise SystemExit(f"{root} does not exist; refusing to create it (use --create-root deliberately)")
        os.makedirs(root)
    if os.path.exists(os.path.join(root, SENTINEL_NAME)) and not args.force:
        raise SystemExit("sentinel exists; use --force to replace (this invalidates nothing, but changes volume id if given)")
    old = {}
    try:
        old = read_sentinel(root)
    except Exception:
        pass
    ns = dict(old.get("ns") or {})
    if args.weights_dir:
        cache = args.weights_cache or os.path.join(root, ".nvmekv-weights-cache.json")
        fp, n, hashed = weights_fingerprint(args.weights_dir, cache)
        ns["weights_fp"] = fp
        ns["weights_files"] = n
        print(f"weights fingerprint {fp} ({n} files, {hashed} hashed)")
    image = args.image_id
    if args.image_from_docker:
        image = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", args.image_from_docker],
            text=True, timeout=60).strip()
    if image:
        ns["image_id"] = image
    vol = args.volume_id or old.get("volume_id") or secrets.token_hex(8)
    d = {"volume_id": vol, "fs_uuid": get_fs_uuid(root), "created": time.time(), "ns": ns}
    write_sentinel(root, d)
    print(f"sentinel written; volume_id={vol} fs_uuid={d['fs_uuid']}")
    print(f"use nvmekv_expect_volume_id={vol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
