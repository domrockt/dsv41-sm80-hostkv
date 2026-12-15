#!/usr/bin/env python3
"""CPU-only Engram mappings get madvise(MADV_RANDOM) by default.

Engram rows are 256-byte random hash rows. With the kernel default, readahead (up to 128 KB per fault) reads mostly useless
neighbours and evicts useful rows from the page cache (measured before the change, with the tables on NVMe: 1.57 GB/s and
26k reads/s of device traffic). The GNmac-lab recipe uses FADV_RANDOM for the same reason.
Switch: VLLM_DSV41_ENGRAM_MADV=random (default) | normal.

Usage: 03_madvise_random.py <site-packages/vllm>
"""
import sys, pathlib

p = pathlib.Path(sys.argv[1]) / "models/deepseek_v41/common/engram.py"
s = p.read_text()
old = """                    offset=map_off,
                )
            arr_full = np.frombuffer(mm, dtype=np.uint8)
            self._shm_keepalive.append((mm, arr_full))
            return arr_full[head_pad : head_pad + exact_bytes]"""
new = """                    offset=map_off,
                )
            # rig :3 - random hash rows: no readahead (VLLM_DSV41_ENGRAM_MADV=normal restores kernel default)
            if os.environ.get("VLLM_DSV41_ENGRAM_MADV", "random") == "random":
                mm.madvise(mmap.MADV_RANDOM)
            arr_full = np.frombuffer(mm, dtype=np.uint8)
            self._shm_keepalive.append((mm, arr_full))
            return arr_full[head_pad : head_pad + exact_bytes]"""
n = s.count(old)
if n != 1:
    sys.exit(f"anchor found {n}x (expected 1)")
p.write_text(s.replace(old, new))
print("patched", p)
