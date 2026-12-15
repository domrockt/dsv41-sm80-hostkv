#!/usr/bin/env python3
"""Fix wrong host-KV rows in tensor-parallel prefill.

resolve_and_fetch_prefill(distributed=True) assumes that every TP rank builds a bit-identical unique_rows list from its own
prefill top-k. The per-rank top-k is not bit-identical (ties, floating-point nondeterminism; measured: about 4 % of the calls
diverge), so the 1/4 UVA shard + all_gather produces a misaligned staging slab -> wrong KV rows in attention -> garbage output.
The rank-local gate (num_unique >= 768) and shard size can additionally make the collective asymmetric (hang).
Fix: the distributed arm is off by default; every rank gathers exactly its own unique rows from host RAM (no collectives in
this function). The old behaviour can be restored for comparison with VLLM_DSV41_PREFILL_ALLGATHER_UNSAFE=1.
The `distributed` argument stays for caller compatibility.

Usage: 01_prefill_local_gather.py <.../specialized_decode/ampere/host_kv_offload.py>
"""
import sys
p = sys.argv[1]; s = open(p).read()
a = "PREFILL_ALLGATHER_MIN_ROWS = 768\n"
assert s.count(a) == 1, "anchor A"
s = s.replace(a, a + '# rig fix 2026-12-08: cross-rank all-gather of prefill rows is unsafe (rank-local top-k diverges); off by default\n'
                     '_DSV41_PREFILL_ALLGATHER_UNSAFE = os.environ.get("VLLM_DSV41_PREFILL_ALLGATHER_UNSAFE", "0") == "1"\n')
b = ("        if (\n"
     "            distributed\n"
     "            and self.tp_size > 1\n"
     "            and self.tp_group is not None\n"
     "            and num_unique >= PREFILL_ALLGATHER_MIN_ROWS\n"
     "        ):\n")
assert s.count(b) == 1, "anchor B"
s = s.replace(b, b.replace("            distributed\n", "            _DSV41_PREFILL_ALLGATHER_UNSAFE  # rig fix 2026-12-08\n            and distributed\n"))
assert "\nimport os\n" in s or "\nimport os," in s, "os import"
open(p, "w").write(s)
print("patched", p)
