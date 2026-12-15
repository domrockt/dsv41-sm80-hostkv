# Engram tables from NVMe

| File | Purpose |
|---|---|
| `01_shm_capture.py` | keeps CPU-only tables off the GPU lookup path while a CUDA graph is captured |
| `02_capture_worker_sync.py` | waits for the lookup thread during capture, and reports which graph segment failed |
| `03_madvise_random.py` | `MADV_RANDOM` for the table files, because read-ahead of neighbouring rows is useless |
| `04_hostfunc.py` | connects the host-function lookup to the model and to the profiling of speculative decoding |
| `05_lookahead_hooks.py` | reports scheduled prefill chunks to the lookahead |
| `src/engram_rowstore.cpp` | row reader: thread pool, page-cache hits first, then overlapped reads of the misses |
| `src/engram_hostfunc.py` | the lookup as a CUDA host function |
| `src/engram_lookahead.py` | asks the kernel to read the rows of the next prefill chunks |

Enable with `VLLM_DSV41_ENGRAM_SHM_DIR`, `VLLM_DSV41_ENGRAM_SHM_REGISTER=0`, `VLLM_DSV41_ENGRAM_HOSTFUNC=1` and
`VLLM_DSV41_ENGRAM_LOOKAHEAD=1`. The launcher does this.

**Effect.** The lookahead made cold prefill 18 % faster in an A/B test on one machine.

**Tests.** `test_rowstore.py`, `test_hostfunc_cpu.py`, `test_engram_lookahead.py` and `test_patch_static.py` run during the build.
`test_real_shards.py --root DIR` checks prepared tables and is started by hand.

**Origin.** The row reader and the host-function design are adapted from zebgop-ops/dsv41reap-pp, 0xSero and GNmac-lab. See
[NOTICE](../../NOTICE).
