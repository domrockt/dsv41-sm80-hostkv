#!/usr/bin/env python3
"""Make the single-writer switch reach the tiering workers.

TieringOffloadingSpec.create_worker() builds the CPUOffloadingWorker without prefault_shard, so the switch of
01_single_writer.py would never apply under tiering. This passes the same (rank, world) pair the CPU spec passes. The worker
uses prefault_shard only for deferred setup (which tiering never requests) and for the writer switch, so with the variable
unset the behaviour is unchanged.

Usage: 02_tiering_writer.py <vllm/v1/kv_offload/tiering/spec.py>
"""
import sys
p = sys.argv[1]; s = open(p).read()
old = ("                mmap_region=worker_mmap,\n"
       "                canonical_layout=self.config.canonical_layout,\n"
       "            )\n")
new = ("                mmap_region=worker_mmap,\n"
       "                canonical_layout=self.config.canonical_layout,\n"
       "                prefault_shard=self._replicated_prefault_shard,  # hkv16: single-writer switch under tiering\n"
       "            )\n")
assert s.count(old) == 1, "anchor not found exactly once"
s = s.replace(old, new); open(p, "w").write(s); print("patched", p)
