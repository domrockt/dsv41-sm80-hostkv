#!/usr/bin/env python3
"""Make breakable CUDA graph capture safe with the CPU-only Engram path.

During breakable-graph capture, _start_prefetch (an eager break) hands the CPU gather to the "dsv41-engram-cpu-prefetch"
thread and returns. That thread issues CUDA calls (event sync, H2D, dequant) while the main thread has already re-opened a
GLOBAL-mode capture for the next segment -> cudaErrorStreamCaptureInvalidated on a random rank and op.
(a) engram.py: while a breakable capture is active, wait for the worker job inside the eager break (serving keeps the
    asynchronous overlap).
(b) engram.py: CPU-only tables inside a FULL graph capture -> clear error instead of silent stale rows.
(c) breakable_cudagraph.py: name the invalidated segment; no secondary markCaptureEnd assert.

Usage: 02_capture_worker_sync.py <site-packages/vllm>
"""
import sys, pathlib

root = pathlib.Path(sys.argv[1])


def sub(path, old, new):
    p = root / path
    s = p.read_text()
    n = s.count(old)
    if n != 1:
        sys.exit(f"{path}: anchor found {n}x (expected 1):\n{old[:300]}")
    p.write_text(s.replace(old, new))
    print("patched", path)


eg = "models/deepseek_v41/common/engram.py"
sub(eg,
    """            self._pending_cpu_task = self.embed_tokens.submit_cpu_prefetch(
                hash_ids,
                rows,
                self._prefetch_stream,
                self._prefetch_start,
                self._prefetch_done,
            )
            return""",
    """            self._pending_cpu_task = self.embed_tokens.submit_cpu_prefetch(
                hash_ids,
                rows,
                self._prefetch_stream,
                self._prefetch_start,
                self._prefetch_done,
            )
            # rig v2: the worker's CUDA calls must not overlap the next (global-mode) capture segment.
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
            if BreakableCUDAGraphCapture.current() is not None:
                self._pending_cpu_task.wait()
                self._pending_cpu_task = None
            return""")
sub(eg,
    """        if getattr(self, "_shm_cpu_only", False):
""",
    """        if getattr(self, "_shm_cpu_only", False):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("CPU-only SHM Engram (REGISTER=0) cannot run inside a FULL "
                                   "CUDA graph; use cudagraph_mode=PIECEWISE and adaptive verification off")
""")

bc = "compilation/breakable_cudagraph.py"
sub(bc,
    """        assert self._current_graph is not None
        self._current_graph.capture_end()
""",
    """        assert self._current_graph is not None
        try:
            self._current_graph.capture_end()
        except Exception:
            import logging as _rig_logging
            _rig_logging.getLogger(__name__).error(
                "rig: breakable capture segment %d (after %d eager breaks) invalidated",
                self._num_graphs + 1, self._num_eager_breaks)
            self._current_graph = None
            self._capturing = False
            raise
""")
