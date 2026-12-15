"""test_hit_rule.py <uni_resident.py> - prefix-hit block count of UniAllocator.on_add for block sizes 128/256/512 (replay window 128)."""
import sys, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("ur", sys.argv[1]); ur = importlib.util.module_from_spec(spec); spec.loader.exec_module(ur)
W = 128
for T in (128, 256, 512):
    for H_blocks in (1, 2, 3, 7):
        for mode in ("replay", "loaded", "legacy"):
            A = ur.UniAllocator(4000, 600, 41, T, replay_window=W)
            blocks = list(range(10, 10 + H_blocks + 2))             # hit blocks + 2 new ones
            nct0 = np.zeros(8, dtype=np.int64)
            A.on_add(0, blocks[:H_blocks], 0); nct0[0] = H_blocks * T; A.commit(nct0, [0]); A.on_remove(0); A.commit(nct0, [])
            st0 = dict(A.stat); H = H_blocks * T
            if H <= W and mode != "loaded":
                continue                                             # the scheduler drops hits that the replay would recompute in full
            if mode == "replay":
                A.on_add(1, blocks, H - W, H - W)
            elif mode == "loaded":
                A.on_add(1, blocks, H, 0)
            else:
                if T <= W: continue                                  # the rule without replay_start needs window < block
                A.on_add(1, blocks, H - W)
            hits = A.stat["hit_res"] + A.stat["promoted"] + A.stat["hit_host"] - (st0["hit_res"] + st0["promoted"] + st0["hit_host"])
            new = A.stat["new"] - st0["new"]
            assert hits == H_blocks and new == 2, (T, H_blocks, mode, hits, new)
            last = blocks[H_blocks - 1]
            want_dirty = mode != "loaded"                            # the replayed block may be rewritten -> flushed again
            assert bool(A.dirty[last]) == want_dirty, (T, H_blocks, mode, bool(A.dirty[last]))
            if H_blocks >= 3 and T > W:
                assert not A.dirty[blocks[0]], (T, H_blocks, mode)   # untouched hit blocks stay clean
print("HIT RULE OK")
