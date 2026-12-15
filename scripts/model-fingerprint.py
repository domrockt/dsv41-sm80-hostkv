#!/usr/bin/env python3
"""model-fingerprint.py MODEL_DIR [--full] - print a short id of the weights for the NVMe tier (WEIGHTS_FP).

Default: hash of config.json, the safetensors index, and the name, size and modification time of every weight file. Takes
milliseconds. A copy of the same model can get another id, which only costs a cold cache. Changed weights keep the old id
only when size and modification time were both preserved; use --full if that can happen.
--full: hash of all file contents (reads the whole checkpoint).
"""
import argparse
import hashlib
import pathlib
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=pathlib.Path)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    weights = sorted(a.model_dir.glob("*.safetensors"))
    if not weights or not (a.model_dir / "config.json").is_file():
        print(f"{a.model_dir}: no config.json or no *.safetensors", file=sys.stderr)
        return 1
    h = hashlib.sha256()
    for name in ("config.json", "model.safetensors.index.json"):
        p = a.model_dir / name
        h.update(f"{name}\0".encode() + (p.read_bytes() if p.is_file() else b""))
    for p in weights:
        st = p.stat()
        h.update(f"{p.name}\0{st.st_size}\0".encode())
        if a.full:
            with open(p, "rb") as f:
                while chunk := f.read(8 << 20):
                    h.update(chunk)
        else:
            h.update(str(st.st_mtime_ns).encode())
    print(("full-" if a.full else "stat-") + h.hexdigest()[:24])
    return 0


if __name__ == "__main__":
    sys.exit(main())
