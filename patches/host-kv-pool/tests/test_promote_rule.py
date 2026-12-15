"""test_promote_rule.py <uni_resident.py> - promotion idle rule of UniAllocator (scheduler clock via tick())."""
import sys, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("ur", sys.argv[1]); ur = importlib.util.module_from_spec(spec); spec.loader.exec_module(ur)
T = 256
nct = np.zeros(8, dtype=np.int64)

def run(idle_s, use_clock, t_back):
    A = ur.UniAllocator(4000, 8, 41, T, promote_idle_s=idle_s)
    a = list(range(10, 16)); b = list(range(20, 26))
    if use_clock: A.tick(10.0)
    A.on_add(0, a, 0); nct[0] = 6 * T + 100; A.commit(nct, [0])       # A: 6 new blocks, complete pages flushed
    A.on_remove(0); A.commit(nct, [])
    if use_clock: A.tick(11.0)
    A.on_add(1, b, 0); nct[1] = 6 * T + 100; A.commit(nct, [1])       # B: 6 new blocks, takes 2 free + 4 of A
    assert A.stat["evicted"] == 4, A.stat
    A.on_remove(1); A.commit(nct, [])
    if use_clock: A.tick(t_back)
    s0 = dict(A.stat)
    A.on_add(2, a, 6 * T - 128, 6 * T - 128)                           # A comes back: 6 hit blocks, 4 of them host-only
    d = {k: A.stat[k] - s0[k] for k in A.stat}
    ops, tbl, rows, fast = A.commit(nct, [2])
    return d, fast, A

# no clock (tests, legacy): promotion is not limited
d, fast, A = run(15.0, False, 0)
assert d["promoted"] == 4 and d["hit_host"] == 0 and d["young"] == 0 and fast, d
# clock, the other context idle for 1 s only: hits stay on the host, nothing is moved
d, fast, A = run(15.0, True, 12.0)
assert d["promoted"] == 0 and d["hit_host"] == 4 and d["young"] == 4 and d["evicted"] == 0 and not fast, d
assert not A.all_full()
# a new block of that request still gets a slot (must), whatever the age of the victim
s0 = dict(A.stat); A.on_append(2, [30]); A.commit(nct, [2])
assert A.stat["new"] - s0["new"] == 1 and A.slot_of[30] > 0
# clock, idle long enough: promoted
d, fast, A = run(15.0, True, 40.0)
assert d["promoted"] == 4 and d["hit_host"] == 0 and fast, d
# idle rule switched off
d, fast, A = run(0.0, True, 12.0)
assert d["promoted"] == 4 and fast, d
# the clock never runs backwards
A.tick(5.0); assert A.now == 12.0
print("PROMOTE RULE OK")
