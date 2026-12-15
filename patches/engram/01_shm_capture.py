#!/usr/bin/env python3
"""Keep CPU-only Engram tables off the GPU lookup path while a CUDA graph is captured.

In the CPU-only shared-memory mode (VLLM_DSV41_ENGRAM_SHM_DIR + VLLM_DSV41_ENGRAM_SHM_REGISTER=0) the base image falls
back to the GPU UVA lookup during graph capture (should_use_cpu_prefetch() returns False under
_is_graph_capture_active()). The table is a plain, unregistered MAP_SHARED mapping, so that lookup reads host memory the
device cannot see and invalidates the capture (cudaErrorStreamCaptureInvalidated, surfacing later at random ops).
_start_prefetch is @eager_break_during_capture, so the CPU gather may also run during capture.

Usage: 01_shm_capture.py <vllm/models/deepseek_v41/common/engram.py>
"""
import sys

path = sys.argv[1]
src = open(path).read()
old = """        if getattr(self, "_shm_cpu_only", False):
            return (
                self.cpu_offload
                and not self.packed_fp4
                and self.dp_size == 1
                and not self.peer_rows
                and self._shared_memory is None
                and not _is_graph_capture_active()
            )"""
new = """        if getattr(self, "_shm_cpu_only", False):
            # rig patch: CPU-only tables are not device-visible -> never fall back to the GPU lookup,
            # not even during graph capture (_start_prefetch runs as an eager break there).
            return (
                self.cpu_offload
                and not self.packed_fp4
                and self.dp_size == 1
                and not self.peer_rows
                and self._shared_memory is None
            )"""
if src.count(old) != 1:
    sys.exit(f"anchor found {src.count(old)}x (expected 1)")
open(path, "w").write(src.replace(old, new))
print("patched", path)
