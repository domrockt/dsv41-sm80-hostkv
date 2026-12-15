#!/usr/bin/env python3
"""One writer rank for shared rows of the CPU-RAM KV tier.

VLLM_KV_OFFLOAD_REPLICATED_WRITER_RANK=<rank> (unset = unchanged): with the replicated layout there is ONE CPU row per block,
shared by all TP ranks. By default every rank copies its own GPU page into that row at the same time: 4x the PCIe traffic, and
the row can end up as a mix of ranks whose NVFP4 rounding differs. With the variable set only that rank stores; all ranks load
its version. Applies only when the row really is shared (prefault_shard set).

Usage: 01_single_writer.py <vllm/v1/kv_offload/cpu/gpu_worker.py>
"""
import sys
p = sys.argv[1]; s = open(p).read()
def once(old, new):
    global s
    assert s.count(old) == 1, f"anchor not found exactly once: {old[:70]!r}"
    s = s.replace(old, new)
once("import ctypes\n", "import ctypes\nimport os\n")
once("logger = init_logger(__name__)\n",
     "logger = init_logger(__name__)\n\n\n"
     "def _hkv_store_off(prefault_shard, mmap_region) -> bool:\n"
     '    """hkv16: True on the ranks that must NOT copy GPU->CPU (replicated shared row, one writer rank)."""\n'
     '    w = os.environ.get("VLLM_KV_OFFLOAD_REPLICATED_WRITER_RANK", "").strip()\n'
     "    if w == \"\" or prefault_shard is None or mmap_region is None:\n"
     "        return False  # private rows: every rank has to store its own copy\n"
     "    rank, world = prefault_shard\n"
     "    off = rank != int(w) % world\n"
     "    logger.info(\n"
     '        "hkv16: replicated CPU offload rows, writer rank %s of %d; rank %d %s",\n'
     '        w, world, rank, "does not store" if off else "stores",\n'
     "    )\n"
     "    return off\n", )
once("        self._store_handler = make_handler(gpu_to_cpu=True)\n",
     "        self._store_handler = make_handler(gpu_to_cpu=True)\n"
     "        self._store_handler._hkv_store_off = _hkv_store_off(prefault_shard, mmap_region)\n")
once("        assert op_idx <= num_copy_ops\n",
     "        assert op_idx <= num_copy_ops\n"
     '        if getattr(self, "_hkv_store_off", False):\n'
     "            op_idx = 0  # hkv16: another rank writes this shared row\n"
     "            num_transfer_bytes = 0\n")
open(p, "w").write(s); print("patched", p)
