#!/usr/bin/env python3
"""Opt-in block size of the sliding-window KV cache when the host KV offload is on.

VLLM_DSV41_SWA_BLOCK_SIZE=<tokens> (default 32 = unchanged). With the offload the pool block is one Indexer-K block
(170 B/token). At 128-token Indexer blocks that is 21.7 KB, and a 32-token SWA block of one layer is 16.9 KB, so every SWA
layer becomes its own KV group. 8-token SWA blocks (4.2 KB) let 5 layers share a group again.
Experimental; not used by the default configuration.

Usage: 03_swa_block_size.py <vllm/models/deepseek_v41/attention.py>
"""
import sys
p = sys.argv[1]; s = open(p).read()
old = "            block_size=32,\n            packed_bytes_per_token=self.swa_bytes_per_token,\n"
new = ('            block_size=(int(__import__("os").environ.get("VLLM_DSV41_SWA_BLOCK_SIZE", "32") or 32)\n'
       "                        if self._host_kv_offload else 32),  # hkv16 experiment\n"
       "            packed_bytes_per_token=self.swa_bytes_per_token,\n")
assert s.count(old) == 1, "anchor"
open(p, "w").write(s.replace(old, new)); print("patched", p)
