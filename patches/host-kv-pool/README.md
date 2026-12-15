# Host KV pool

The design is explained in [docs/architecture.md](../../docs/architecture.md#host-kv-pool-with-a-resident-region).

| File | Purpose | Used by the launcher |
|---|---|---|
| `01_prefill_local_gather.py` | fix: every rank reads its own rows from host RAM. The original code could mix rows between ranks. | always active |
| `02_stats_gather_rows.py` | statistics, timers, optional wider gather | statistics only |
| `03_swa_block_size.py` | optional block size of the sliding-window cache | no |
| `04_prefill_shard_gather.py` | optional sharded gather with one common row list | no |
| `05_resident_region.py` | the resident region: allocator hooks, kernels, graph variants, 128-token hits, tier support | yes |
| `src/uni_resident.py` | the allocator | yes |
| `src/quantize_uni_add.py` | kernel that stores records into the region (derived from the base image's `CompressedRecord`) | yes |

`03` and `04` are included because the published image contains them.

Enable with `VLLM_DSV41_HOST_KV_OFFLOAD=1`, `VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE=512` and
`VLLM_DSV41_UNI_RESIDENT_TOKENS=<tokens>`. With a RAM tier, `VLLM_DSV41_UNI_TIER_ROW_BYTES=368640` is needed as well. The launcher
does this.

## Tests

| File | What it checks |
|---|---|
| `sim_uni.py` | random workloads against a model of the memory: no block is read that is not valid where it is read |
| `test_hit_rule.py`, `test_promote_rule.py`, `test_tier_rule.py` | single rules of the allocator |
| `selftest_uni1.py` | kernels and switches of the installed package |
| `e2e_uni_cpu.py` | store, evict, copy back and read through the real classes, with CPU stand-ins for the GPU kernels |

None of them needs a GPU. They cannot show timing problems between GPU streams; those were covered by running the engine with
`VLLM_DSV41_UNI_VERIFY`.
