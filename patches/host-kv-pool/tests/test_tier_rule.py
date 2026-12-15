"""test_tier_rule.py <uni_resident.py> - allocator rules for KV tier loads. No torch."""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("ur", sys.argv[1]); ur = importlib.util.module_from_spec(spec); spec.loader.exec_module(ur)
T = 512

def mk(slots=8):
    return ur.UniAllocator(64, slots, 100, T, margin_tokens=64, replay_window=128)

def step(u, batch=()):
    return u.commit(None, batch)

# 1) request A computes blocks 1..3, ends (flushed), block 2 is reused by a tier load, request B hits 1,2,3
u = mk()
u.on_add(0, [1, 2, 3], 0); ops, tbl, rows, fast = step(u, [0])
assert all(u.slot_of[b] for b in (1, 2, 3)) and all(u.dirty[b] for b in (1, 2, 3))
u.on_remove(0); ops, *_ = step(u)
assert sorted(o[2] for o in ops if o[0] == "F") == [1, 2, 3], ops
old_slot = int(u.slot_of[2]); free_before = len(u.free)
u.on_load([2]); ops, tbl, *_ = step(u)
assert u.slot_of[2] == 0 and len(u.free) == free_before + 1 and 2 not in u.lru and not ops, (ops, u.slot_of[2])
u.on_add(1, [1, 2, 3], 3 * T); ops, tbl, rows, fast = step(u, [1])
P = [o for o in ops if o[0] == "P"]
assert [o[1] for o in P] == [2], ops            # the loaded block comes from the host pool, 1 and 3 are resident hits
assert u.stat["hit_res"] == 2 and u.stat["promoted"] == 1 and fast

# 2) same step: A ends (flush queued) and one of its blocks is loaded -> the queued flush of the old rows must not run
for order in ("remove_first", "load_first"):
    u = mk()
    u.on_add(0, [1, 2], 0); step(u, [0])
    if order == "remove_first":
        u.on_remove(0); u.on_load([2])
    else:
        u.on_load([2]); u.on_remove(0)
    ops, *_ = step(u)
    assert [o for o in ops if o[0] == "F" and o[2] == 2] == [], (order, ops)
    assert [o[2] for o in ops if o[0] == "F"] == [1], (order, ops)
    assert u.slot_of[2] == 0 and u.ref[2] == 0 and not u.dirty[2]
    assert not u.reqs, order

# 3) a loaded block that was never resident; region full of live clean blocks -> the hit stays host-only (mixed), no crash
u = mk(slots=2)
u.on_add(0, [5, 6], 2 * T); step(u, [0])          # hits promoted (free slots), clean
u.on_load([7])
u.on_add(1, [7], T); ops, tbl, rows, fast = step(u, [0, 1])
assert u.slot_of[7] == 0 and u.stat["hit_host"] == 1 and not fast

# 4) stale link: A still listed (its removal arrives later) while its block is loaded and hit by B
u = mk()
u.on_add(0, [1, 2], 0); step(u, [0])
u.on_load([2])                                     # scheduler reused block 2 before the worker saw A's end
u.on_add(1, [2], T); ops, *_ = step(u, [1])
assert [o[1] for o in ops if o[0] == "P"] == [2] and u.ref[2] == 1
u.on_remove(0); ops, *_ = step(u, [1])             # A's removal must not touch block 2 (B owns it now)
assert u.ref[2] == 1 and u.slot_of[2] and [o for o in ops if o[0] == "F" and o[2] == 2] == [], ops

# 5) resident load: the block gets a slot at load time, the flush to the host pool is queued, the hit is resident
u = mk()
u.on_add(0, [1, 2, 3], 0); step(u, [0]); u.on_remove(0); step(u)
slots = u.on_load([2, 9], resident=True)
assert slots[0] and slots[1] and u.slot_of[2] == slots[0] and u.slot_of[9] == slots[1] and 2 in u.lru and 9 in u.lru
ops, tbl, *_ = step(u)
assert sorted((o[0], o[2]) for o in ops) == [("F", 2), ("F", 9)] and tbl[2] == slots[0], ops
u.on_add(1, [1, 2, 3, 9], 4 * T); ops, tbl, rows, fast = step(u, [1])
assert not [o for o in ops if o[0] == "P"] and fast and u.ref[2] == 1 and 2 not in u.lru, ops

# 6) resident load with a full region of live blocks: no slot -> 0 (worker writes the host pool), nothing evicted
u = mk(slots=2)
u.on_add(0, [5, 6], 0); step(u, [0])
assert u.on_load([7], resident=True) == [0] and u.slot_of[5] and u.slot_of[6]

# 7) idle rule: with a clock, a load does not take the slot of a block that became idle a moment ago
u = ur.UniAllocator(64, 2, 100, T, margin_tokens=64, replay_window=128, promote_idle_s=15.0)
u.tick(100.0); u.on_add(0, [5, 6], 0); step(u, [0]); u.on_remove(0); step(u)
u.tick(101.0); assert u.on_load([7], resident=True) == [0]
u.tick(120.0); s7 = u.on_load([7], resident=True); assert s7[0] and (u.slot_of[5] == 0 or u.slot_of[6] == 0)

# 8) store plan: slab pointers, host copies only when their flush is ordered, otherwise skip
import numpy as np
class _Slab:
    def __init__(self, base, stride): self._b, self._s = base, stride
    def data_ptr(self): return self._b
    def stride(self, i): assert i == 0; return self._s
class _St:
    def __init__(self, base, stride): self.gpu_slab = _Slab(base, stride)
class _M:
    uni_tier_store_plan = ur.UniResidentMixin.uni_tier_store_plan
def mkm(slots=8, rank=0):
    m = _M(); m.uni = mk(slots); m.layers = {2: _St(1 << 40, 73728), 20: _St(1 << 41, 147456)}
    m._uni_acc = {"tier_st": 0, "tier_skip": 0, "tier_st_host": 0}; m.tp_rank, m.tp_size = rank, 4
    return m
m = mkm(); u = m.uni
u.on_add(0, [1, 2, 3], 0)
assert m.uni_tier_store_plan(0, [1, 2])[0] == "skip" and m._uni_acc["tier_skip"] == 2      # new blocks, slots not committed
step(u, [0])
mode, p0 = m.uni_tier_store_plan(0, [1, 2, 3]); mode1, p1 = m.uni_tier_store_plan(1, [1, 2, 3])
assert mode == mode1 == "slab" and p0.dtype == np.uint64
assert list(p0) == [(1 << 40) + int(u.slot_of[b]) * 73728 for b in (1, 2, 3)]
assert list(p1) == [(1 << 41) + int(u.slot_of[b]) * 147456 for b in (1, 2, 3)] and m._uni_acc["tier_st"] == 3
assert m.uni_tier_store_plan(0, [3, 7])[0] == "skip"                                      # block 7 unknown: no host copy
# a flushed block that was demoted one step later: its flush is ordered for every rank
for rank in (0, 1):
    m = mkm(slots=4, rank=rank); u = m.uni
    u.on_add(0, [4, 5, 6, 7], 0); step(u, [0])                    # 4 new blocks fill the region
    nct = {0: 4 * T}
    u.commit(nct, [0])                                            # write-behind: blocks 4, 5, 6 flushed in this commit
    assert [bool(u.hostok[b]) for b in (4, 5, 6, 7)] == [True, True, True, False] and u.slot_of[4]
    u.on_append(0, [8]); u.commit(nct, [0])                       # block 8 needs a slot: the oldest clean page goes
    assert u.slot_of[4] == 0 and u.stat["demoted"] == 1 and u.hold[4] == u.step - 2
    assert u.host_visible(4, rank, 4) and m.uni_tier_store_plan(0, [4, 5])[0] == "mixed"
    assert m.uni_tier_store_plan(0, [5, 6])[0] == "slab"
# a block flushed and evicted in the same step: readable at once only on the rank that ran the flush
for rank in (0, 1):
    m = mkm(slots=4, rank=rank); u = m.uni
    u.on_add(0, [4, 5, 6, 7], 0); step(u, [0])
    u.on_remove(0); u.on_add(1, [8], 0)                           # the request ends, a new one needs a slot at once
    ops, *_ = step(u, [1])
    assert u.stat["same_step"] == 1 and u.slot_of[4] == 0 and ("F", ops[0][1], 4) in ops and u.hold[4] == u.step - 1
    assert u.host_visible(4, rank, 4) == (rank == 0)
    assert m.uni_tier_store_plan(0, [4])[0] == ("mixed" if rank == 0 else "skip")
    step(u, [1])                                                  # one step later it is visible on every rank
    assert u.host_visible(4, rank, 4) and m.uni_tier_store_plan(0, [4])[0] == "mixed"
# a block loaded into the resident region: its flush is queued, the host copy is not there yet
m = mkm(); u = m.uni
u.on_add(0, [1, 2, 3], 0); step(u, [0]); u.on_remove(0); step(u)
u.on_load([2], resident=True)
assert not u.host_visible(2, 2, 4) and m.uni_tier_store_plan(0, [1, 2])[0] == "skip" and m.uni_tier_store_plan(0, [1, 3])[0] == "slab"
step(u)
assert m.uni_tier_store_plan(0, [1, 2])[0] == "slab"
# a new block that reuses the id of a flushed block: the old host copy does not count
m = mkm(); u = m.uni
u.on_add(0, [1], 0); step(u, [0]); u.on_remove(0); step(u); step(u)
assert u.hostok[1] and u.slot_of[1]
u.on_add(1, [1], 0)
assert not u.hostok[1]
# 9) verify mode: a tier row is compared with the host rows only when the block's rows are unchanged and its flush is three commits old;
#    a mismatch is reported only when it is still there three commits later
import ctypes, types
class _HC:
    def __init__(self, a): self.a = a
    def __getitem__(self, k): return _HC(self.a[k])
    def numpy(self): return self.a
def mkv(rank=0):
    m = mkm(rank=rank)
    for st, spb in zip(m.layers.values(), (4, 8)):
        st.spec = types.SimpleNamespace(states_per_block=spb)
        st.host_cache = _HC((np.arange(64 * spb * 6) % 251).astype(np.uint8).reshape(64 * spb, 6))
    m._uni_acc.update(vfy_ok=0, vfy_part=0, vfy_xrank=0, vfy_bad=0, vfy_drop=0, vfy_rows=0); m._uni_vq = []; m._uni_vlog = 80
    m.uni_verify_note = types.MethodType(ur.UniResidentMixin.uni_verify_note, m)
    m._uni_verify_run = types.MethodType(ur.UniResidentMixin._uni_verify_run, m)
    return m, m.uni
def tier_of(m, li, b):   # a tier row that holds the host rows of block b
    st = list(m.layers.values())[li]; spb = st.spec.states_per_block
    buf = (ctypes.c_uint8 * (spb * 6)).from_buffer_copy(st.host_cache.a[b * spb:(b + 1) * spb].tobytes())
    return buf, ctypes.addressof(buf)
def acc(m): a = m._uni_acc; return (a["vfy_ok"], a["vfy_part"], a["vfy_xrank"], a["vfy_bad"], a["vfy_drop"], a["vfy_rows"])
m, u = mkv()
u.on_add(0, [1, 2, 3, 4], 0); step(u, [0])
bufs = {(li, b): tier_of(m, li, b) for li in (0, 1) for b in (1, 2, 3, 4)}
bufs[(1, 2)][0][5] ^= 1                                         # one byte differs: layer 1, block 2 (flushed by rank 2)
bufs[(1, 4)][0][7] ^= 1                                         # one byte differs: layer 1, block 4 (flushed by this rank)
for i in range(len(bufs[(0, 3)][0])): bufs[(0, 3)][0][i] ^= 255  # the rows of another block: layer 0, block 3
for li in (0, 1):
    m.uni_verify_note(li, [1, 2, 3, 4], [bufs[(li, b)][1] for b in (1, 2, 3, 4)])
m._uni_verify_run(); assert len(m._uni_vq) == 8 and acc(m)[0] == 0                # rows not flushed yet
u.on_remove(0); step(u); m._uni_verify_run(); assert len(m._uni_vq) == 8          # flush issued at this commit
step(u); m._uni_verify_run(); assert len(m._uni_vq) == 8                          # one commit later: the GPUs may still be behind
u.on_add(1, [1], 0)                                                               # block 1 gets new content: nothing to compare any more
step(u, [1]); m._uni_verify_run()
assert acc(m) == (3, 0, 0, 0, 2, 0) and len(m._uni_vq) == 3, (acc(m), len(m._uni_vq))   # 3 equal, 2 dropped, 3 mismatches wait for a second look
bufs[(1, 4)][0][7] ^= 1                                         # ... this one was a copy still in flight: equal at the second look
step(u, [1]); step(u, [1]); m._uni_verify_run(); assert len(m._uni_vq) == 3
step(u, [1]); m._uni_verify_run()
assert acc(m) == (4, 0, 1, 1, 2, 5) and not m._uni_vq, acc(m)
print("TIER RULE OK")
