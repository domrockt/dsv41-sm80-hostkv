#!/usr/bin/env python3
"""Synthetic Engram shard files in the exact prepare-engram-shm.py format (manifest.json + layer_<L>_s<k>_{w,s}.bin,
dense rows from byte 0, each file padded to 4 KiB). No GPU, numpy only.

usage: make_synth_shards.py <out_dir> [--layers 1,14] [--heads 8] [--shards 4] [--seed 0]
As a module: make(out_dir, ...) -> manifest dict; write_layer(...) for custom head splits."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

PAGE = 4096
DIM = 256
BLOCK = 32


def _align_up(n: int) -> int:
    return (n + PAGE - 1) // PAGE * PAGE


def _write_padded(path: Path, data: np.ndarray) -> None:
    raw = data.tobytes()
    with open(path, "wb") as f:
        f.write(raw)
        f.write(b"\0" * (_align_up(len(raw)) - len(raw)))
        f.flush()
        os.fsync(f.fileno())


def head_sizes_for(layer: int, heads: int) -> list[int]:
    # prime-ish, distinct per layer (1009, 1013, ...) like the real per-head prime table sizes
    base = 1009 + 61 * (layer % 7)
    return [base + 6 * h + (h % 3) for h in range(heads)]


def write_layer(root: Path, layer: int, head_sizes: list[int], shard_heads: list[int], rng: np.random.Generator,
                dim: int = DIM, block: int = BLOCK) -> dict:
    """shard_heads[k] = number of hash heads in shard k (sum == len(head_sizes))."""
    assert sum(shard_heads) == len(head_sizes)
    sdim = dim // block
    total = sum(head_sizes)
    w_all = rng.integers(0, 256, size=(total, dim), dtype=np.uint8)
    s_all = rng.integers(100, 141, size=(total, sdim), dtype=np.uint8)
    shards = []
    h0 = 0
    for sid, nh in enumerate(shard_heads):
        v0, v1 = sum(head_sizes[:h0]), sum(head_sizes[:h0 + nh])
        wf, sf = f"layer_{layer}_s{sid}_w.bin", f"layer_{layer}_s{sid}_s.bin"
        _write_padded(root / wf, w_all[v0:v1])
        _write_padded(root / sf, s_all[v0:v1])
        rows = v1 - v0
        shards.append({
            "shard_id": sid, "vocab_start": v0, "vocab_end": v1, "weight_file": wf, "scale_file": sf,
            "weight_exact_bytes": rows * dim, "scale_exact_bytes": rows * sdim,
            "weight_file_bytes": _align_up(rows * dim), "scale_file_bytes": _align_up(rows * sdim),
        })
        h0 += nh
    return {
        "dim": dim, "block_size": block, "packed_fp4": False, "total_rows": total,
        "source_file": "synthetic", "source_size": 0, "source_mtime_ns": 0, "shards": shards,
        "head_sizes": head_sizes,  # extra (not in upstream schema): lets tests derive rank ranges
    }


def make(out_dir, layers=(1, 14), heads: int = 8, num_shards: int = 4, seed: int = 0) -> dict:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    assert heads % num_shards == 0
    manifest = {"version": 1, "model_dir": "synthetic", "num_shards": num_shards, "layers": {}}
    for lid in layers:
        hs = head_sizes_for(lid, heads)
        manifest["layers"][str(lid)] = write_layer(root, lid, hs, [heads // num_shards] * num_shards, rng)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--layers", default="1,14")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = make(a.out_dir, tuple(int(x) for x in a.layers.split(",")), a.heads, a.shards, a.seed)
    for lid, lm in m["layers"].items():
        print(f"layer {lid}: rows={lm['total_rows']} shards={[(s['vocab_start'], s['vocab_end']) for s in lm['shards']]}")


if __name__ == "__main__":
    main()
