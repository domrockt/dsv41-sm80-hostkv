#!/usr/bin/env python3
"""Engram row reads as a CUDA host node for CPU-only tables (VLLM_DSV41_ENGRAM_SHM_DIR + SHM_REGISTER=0).

With it, decode can run FULL CUDA graphs with DSpark adaptive verification although the tables are files on NVMe.
Opt-in via VLLM_DSV41_ENGRAM_HOSTFUNC=1; without it only the shard file list is recorded and E6 is a no-op.

Edits models/deepseek_v41/common/engram.py (after patches 01-03; the marker of patch 02 is required):
  E1 ParallelEngramEmbedding.__init__: _shm_segments / _hostfunc_lookup attributes
  E2 _allocate_from_shm_dir, CPU-only branch: record (w_path, s_path, start, end, file_row_off) per shard
  E3 Engram._init_staging: create engram_hostfunc.HostFuncLookup when enabled (collective over the TP group)
  E4 ParallelEngramEmbedding.lookup: route bf16 lookups through the host-function chain
  E5 Engram._start_prefetch: host-function branch before the CPU worker branch
and v1/worker/gpu/model_runner.py:
  E6 profile_adaptive_verification: profile with real Engram row reads (engram_hostfunc.profile_real_reads,
     random dummy ids), so the verify cost curve contains the host-node I/O. Looked up via sys.modules only:
     no DeepSeek import for other models, no-op unless HostFuncLookup instances exist.
engram_hostfunc.py must already sit next to engram.py.
All anchors of both files are checked before anything is written (all or nothing); a file that already
carries its marker is skipped, a second run prints "already patched".

Usage: 04_hostfunc.py <site-packages/vllm>
"""
import pathlib
import py_compile
import sys

if len(sys.argv) != 2:
    sys.exit(__doc__)
root = pathlib.Path(sys.argv[1])
eg_path = root / "models/deepseek_v41/common/engram.py"
hf_path = root / "models/deepseek_v41/common/engram_hostfunc.py"
mr_path = root / "v1/worker/gpu/model_runner.py"
for p in (eg_path, mr_path):
    if not p.is_file():
        sys.exit(f"{p}: not found")


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return f.read()


src = {eg_path: read(eg_path), mr_path: read(mr_path)}
done = {eg_path: "engram_hostfunc" in src[eg_path], mr_path: "engram_hostfunc" in src[mr_path]}
if all(done.values()):
    print("already patched", eg_path, mr_path)
    sys.exit(0)
if not done[eg_path]:
    if "rig v2: the worker's CUDA calls" not in src[eg_path]:
        sys.exit(f"{eg_path}: marker of 02_capture_worker_sync.py missing - apply patches 01-03 first")
    if "rig :3 - random hash rows" not in src[eg_path]:
        print("note: 03_madvise_random.py is not applied")
if not hf_path.is_file():
    sys.exit(f"{hf_path}: missing - copy engram_hostfunc.py next to engram.py first")

edits = []


def sub(path, name, old, new):
    edits.append((path, name, old, new))


sub(eg_path, "E1", """        self._shm_row_ends: object = None
""", """        self._shm_row_ends: object = None
        # rig hostfunc: (w_path, s_path, global_start, global_end, file_row_off) per mapped shard
        self._shm_segments: list[tuple[str, str, int, int, int]] | None = None
        self._hostfunc_lookup = None
""")

sub(eg_path, "E2", """        # CPU-only MAP_SHARED PROT_READ path (zero CUDA registration conflict).
""", """        # CPU-only MAP_SHARED PROT_READ path (zero CUDA registration conflict).
        # rig hostfunc: the shard files this rank reads, for the host-function row reader.
        self._shm_segments = [
            (str(root / sh["weight_file"]), str(root / sh["scale_file"]), int(a), int(b), int(off))
            for sh, a, b, off in overlaps
        ]

""")

sub(eg_path, "E3", """        self._pending_cpu_task: _AsyncPrefetchTask | None = None
""", """        self._pending_cpu_task: _AsyncPrefetchTask | None = None
        # rig hostfunc: row reads as a CUDA host node (VLLM_DSV41_ENGRAM_HOSTFUNC=1).
        # create() is collective over the TP group: all ranks use the host node for this layer, or none.
        self._hostfunc = None
        if getattr(self.embed_tokens, "_shm_cpu_only", False):
            from vllm.models.deepseek_v41.common import engram_hostfunc as _ehf

            if _ehf.enabled():
                self._hostfunc = _ehf.HostFuncLookup.create(
                    self.embed_tokens, self.staged_rows.shape[0], self.staged_rows.device
                )
                if self._hostfunc is not None and _ehf.stream_per_layer():
                    self._prefetch_stream = torch.cuda.Stream(device=self.staged_rows.device)
""")

sub(eg_path, "E4", """        if out.dtype == torch.bfloat16 and self.should_use_cpu_prefetch(indices.shape[0]):
""", """        if out.dtype == torch.bfloat16 and self._hostfunc_lookup is not None:
            # rig hostfunc
            self._hostfunc_lookup.lookup_inline(indices, out)
            return
        if out.dtype == torch.bfloat16 and self.should_use_cpu_prefetch(indices.shape[0]):
""")

sub(eg_path, "E5", """        if self.embed_tokens.should_use_cpu_prefetch(hash_ids.shape[0]):
""", """        if getattr(self, "_hostfunc", None) is not None:
            # rig hostfunc: graph-capturable chain on the prefetch stream; _finish_prefetch waits on
            # _prefetch_done exactly as for the GPU lookup (no Python worker task).
            assert self._prefetch_stream is not None and self._prefetch_start is not None
            assert self._prefetch_done is not None
            self._hostfunc.launch(
                hash_ids,
                rows,
                current,
                self._prefetch_stream,
                self._prefetch_start,
                self._prefetch_done,
                self._hostfunc.padding_mask(hash_ids.shape[0]),
            )
            return
        if self.embed_tokens.should_use_cpu_prefetch(hash_ids.shape[0]):
""")

sub(mr_path, "E6", """        with self.step_timing.collect() as timings:
            for batch in self.adaptive_verification.batches_to_profile(
                self.cudagraph_manager.captured_token_counts()
            ):
                self._dummy_run(**batch, skip_eplb=True)
""", """        # rig hostfunc (engram_hostfunc): profile with real Engram row reads, so the verify cost curve
        # contains the host-node I/O (the dummy tokens are all padding, which would skip every row).
        import contextlib as _rig_cl
        import sys as _rig_sys

        _ehf = _rig_sys.modules.get("vllm.models.deepseek_v41.common.engram_hostfunc")
        _ehf_ctx = _ehf.profile_real_reads() if _ehf is not None else _rig_cl.nullcontext(False)
        with self.step_timing.collect() as timings, _ehf_ctx as _ehf_real:
            for batch in self.adaptive_verification.batches_to_profile(
                self.cudagraph_manager.captured_token_counts()
            ):
                self._dummy_run(**batch, skip_eplb=True, randomize_inputs=bool(_ehf_real))
""")

out = dict(src)
for path, name, old, new in edits:
    if done[path]:
        continue
    n = out[path].count(old)
    if n != 1:
        sys.exit(f"{path}: anchor {name} found {n}x (expected 1), nothing written:\n{old[:300]}")
    out[path] = out[path].replace(old, new, 1)
for path in (eg_path, mr_path):
    if done[path]:
        print("already patched", path)
        continue
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(out[path])
for p in (eg_path, hf_path, mr_path):
    py_compile.compile(str(p), doraise=True)
print("patched", ", ".join(f"{p} ({'E6' if p == mr_path else 'E1-E5'})" for p in (eg_path, mr_path) if not done[p]))
