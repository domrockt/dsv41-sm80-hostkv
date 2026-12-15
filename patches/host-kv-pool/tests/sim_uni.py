"""Offline simulation of UniAllocator against a model of slab + host contents."""
import importlib.util, random, sys
import numpy as np
spec = importlib.util.spec_from_file_location("uni_resident", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def run(seed, num_blocks, num_slots, T, steps, max_reqs, ctx_pages, verbose=False):
    rnd = random.Random(seed)
    base = 41
    import os
    clock = os.environ.get("SIM_CLOCK", "0") == "1"   # scheduler clock + promotion idle rule
    A = m.UniAllocator(num_blocks, num_slots, base, T, margin_tokens=4, promote_idle_s=15.0 if clock else 0.0)
    gpu = {}            # slab block -> (owner block, version)
    host = {}           # host block -> version
    host_at = {}        # host block -> commit index of the last copy
    truth = {}          # block -> version (uid, page, rows)
    res_tbl = np.zeros(num_blocks, np.int32)
    rows_gpu = np.zeros((max_reqs, 4096), np.int32)
    # scheduler model
    free_blocks = list(range(1, num_blocks))      # never-used or reusable, LRU order
    cached = {}         # block -> (chain key) for complete blocks of finished/live requests
    chains = []         # list of lists of complete blocks (possible prefixes)
    live = {}           # s -> dict(uid, blocks, nct, target, written)
    free_s = list(range(max_reqs))
    block_ref = {}
    uid = 0
    stats = dict(reads=0, host_reads=0, adds=0, hits=0, cow_adds=0)
    cow = os.environ.get("SIM_COW", "0") == "1"       # sub-block hits with a private copy of the last page
    cow_pending = {}    # slab block -> (dst block, src block, rows) of copies issued in this step
    def sched_alloc():
        # prefer blocks that are not cached; else evict oldest cached, unreferenced
        for i, b in enumerate(free_blocks):
            if block_ref.get(b, 0) == 0:
                free_blocks.pop(i)
                cached.pop(b, None)
                return b
        return None
    for step in range(steps):
        if clock:
            A.tick(step * 0.4)
        # finish some
        for s in list(live):
            r = live[s]
            if r["nct"] >= r["target"] or rnd.random() < 0.002:
                A.on_remove(s)
                nfull = r["nct"] // T
                full = r["blocks"][:nfull]
                if full: chains.append(list(full))
                for i, b in enumerate(r["blocks"]):
                    block_ref[b] -= 1
                    if i < nfull: cached[b] = True
                    free_blocks.append(b)       # reusable (LRU: appended last)
                del live[s]; free_s.append(s)
        # add
        while free_s and rnd.random() < 0.5:
            s = free_s.pop()
            uid += 1
            blocks = []; nct = 0
            if chains and rnd.random() < 0.7:
                ch = rnd.choice(chains)
                k = rnd.randint(1, len(ch))
                pref = ch[:k]
                if all(cached.get(b) and truth.get(b, (None,))[0] is not None for b in pref):
                    blocks = list(pref); nct = k * T
                    if cow and rnd.random() < 0.5 and truth[pref[-1]][2] >= T:
                        # the hit ends inside the last page: private copy dst of src
                        src = pref[-1]; h = rnd.choice([T // 4, T // 2, 3 * T // 4])
                        for b in pref: block_ref[b] = block_ref.get(b, 0) + 1   # the scheduler holds the hit pages (src until the copy ran)
                        dst = sched_alloc()
                        for b in pref: block_ref[b] -= 1
                        if dst is not None:
                            blocks[-1] = dst; nct = (k - 1) * T + h
                            truth[dst] = (truth[src][0], truth[src][1], h)
                            A.set_copies([(src, dst)])
                            cow_pending[int(A.slot_of[dst])] = (dst, src, h)
                            stats["cow_adds"] += 1
                    elif rnd.random() < 0.2: nct -= 1          # full hit: last token recomputed
            for b in blocks:
                block_ref[b] = block_ref.get(b, 0) + 1
                if b in free_blocks: free_blocks.remove(b)
            target = max(nct + 1, rnd.randint(1, ctx_pages) * T + rnd.randint(0, T - 1))
            prompt = max(nct + 1, target - rnd.randint(0, 3 * T))
            r = dict(uid=uid, blocks=blocks, nct=nct, target=target, hitpages=len(blocks), prompt=prompt)
            live[s] = r
            A.on_add(s, list(blocks), nct)
            stats["adds"] += 1; stats["hits"] += len(blocks)
        # schedule tokens: prefill chunk or decode
        budget = 8 * T
        for s, r in live.items():
            if r["nct"] >= r.get("prompt", 0):
                chunk = min(r["target"] - r["nct"], rnd.randint(1, 6))      # decode with drafts
            else:
                chunk = min(r["prompt"] - r["nct"], budget, rnd.choice([T // 2, 2 * T, 8 * T]))
                budget -= chunk
            r["sched"] = chunk
            need = -(-(r["nct"] + chunk) // T)
            nb = []
            while len(r["blocks"]) + len(nb) < need:
                b = sched_alloc()
                assert b is not None, "scheduler out of blocks"
                block_ref[b] = block_ref.get(b, 0) + 1
                nb.append(b)
            if nb:
                A.on_append(s, nb)
                r["blocks"].extend(nb)
        nct_np = np.zeros(max_reqs, np.int64)
        for s, r in live.items():
            nct_np[s] = r["nct"] + rnd.randint(0, 4)       # optimistic upper bound (<= margin)
        batch = list(live)
        k = A.step
        ops, tbl, rows, fast = A.commit(nct_np, batch)
        # apply the copies in the allocator's order
        for kind, x, y in ops:
            if kind == "F":
                a, b = x, y
                assert a in gpu and gpu[a][0] == b, ("flush of a slot that does not hold the block", a, b, gpu.get(a))
                host[b] = gpu[a][1]; host_at[b] = k
            elif kind == "C":
                a, a2 = x, y
                dst, src, h = cow_pending.pop(a2)
                assert a in gpu and gpu[a][0] == src and gpu[a][1][2] >= h, ("copy from a slot that does not hold the source", a, src, gpu.get(a))
                gpu[a2] = (dst, (gpu[a][1][0], gpu[a][1][1], h))
            elif kind == "H":
                b, a2 = x, y
                dst, src, h = cow_pending.pop(a2)
                assert b == src and b in host and host[b][2] >= h, ("copy from a missing host page", b)
                assert host_at[b] < k or A.stat["same_step"] > 0, ("copy of a host page issued in this commit", b)
                gpu[a2] = (dst, (host[b][0], host[b][1], h))
            else:
                b, a = x, y
                assert b in host, ("promote without host copy", b)
                assert host_at[b] < k or A.stat["same_step"] > 0, ("promote of a copy issued in this commit", b)
                gpu[a] = (b, host[b])
        assert not cow_pending, ("copy-on-write page without a copy", cow_pending)
        for b, v in tbl.items(): res_tbl[b] = v
        for s, start, row in rows: rows_gpu[s, start:start + len(row)] = row
        assert (res_tbl == A.slot_of).all()
        # invariants
        used = A.slot_of[A.slot_of > 0]
        assert len(set(used.tolist())) == len(used), "two blocks share a slot"
        for s, r in live.items():
            rq = A.reqs[s]
            assert rq.blocks == r["blocks"]
            want = A.slot_of[np.array(r["blocks"], dtype=np.int64)] if r["blocks"] else np.zeros(0, np.int32)
            assert (rows_gpu[s, :len(want)] == want).all(), "row mismatch"
            assert rq.nres == int((want > 0).sum()), "nres mismatch"
        if fast:
            for s in batch:
                r = live[s]
                assert all(A.slot_of[b] > 0 for b in r["blocks"])
        # forward: reads of everything below nct, then writes of the scheduled tokens
        for s, r in live.items():
            npages_valid = -(-r["nct"] // T)
            for p in range(npages_valid):
                b = r["blocks"][p]
                stats["reads"] += 1
                if A.slot_of[b]:
                    got = gpu.get(int(A.slot_of[b]))
                    assert got is not None and got[0] == b, ("resident slot holds another block", p, b, got)
                    v = got[1]
                else:
                    stats["host_reads"] += 1
                    assert b in host, ("page on neither side", s, p, b)
                    assert host_at[b] < k or A.stat["same_step"] > 0, ("host read of a copy issued in this commit", b)
                    v = host[b]
                t = truth[b]
                rows_needed = min(T, r["nct"] - p * T)
                assert v[0] == t[0] and v[1] == t[1] and v[2] >= rows_needed, ("stale read", s, p, b, v, t, rows_needed)
        for s, r in live.items():
            lo, hi = r["nct"], r["nct"] + r["sched"]
            for p in range(lo // T, -(-hi // T)):
                b = r["blocks"][p]
                a = int(A.slot_of[b])
                rewrite = p < r["hitpages"] and truth.get(b) is not None and truth[b][2] >= min(T, hi - p * T)
                if a == 0:
                    # only the rewrite of an already cached row may hit a host-only page
                    assert rewrite and b in host, ("write to a non-resident page", s, p, b)
                    stats["skipped_rewrites"] = stats.get("skipped_rewrites", 0) + 1
                    continue
                if rewrite:
                    ver = truth[b]         # rewrite of a cached row: same content
                else:
                    ver = (r["uid"], p, min(T, hi - p * T))
                truth[b] = ver
                gpu[a] = (b, ver)
            r["nct"] = hi
    return stats, dict(A.stat)

if __name__ == "__main__":
    tot = {}
    for seed in range(int(sys.argv[2]) if len(sys.argv) > 2 else 20):
        for (nb, ns, ctxp) in [(400, 300, 6), (400, 72, 8), (1200, 64, 30), (300, 290, 3), (2000, 1900, 40)]:
            st, a = run(seed, nb, ns, 16, 600, 12, ctxp)
            for k2, v in {**st, **a}.items(): tot[k2] = tot.get(k2, 0) + v
    print("OK", tot)
