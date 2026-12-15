# Tuning

Only the values marked "tested" were run on GPUs in this project, always with four GPUs of 80 GB. Everything else on this page
follows from the code and from the measured sizes, and is marked as such.

## GPU memory

With the defaults the GPUs are almost full: the highest use seen was 80,899 MiB. Three settings compete for the same memory:

| Setting | Cost per GPU |
|---|---|
| `KV_CACHE_BYTES` | its value |
| `RESIDENT_TOKENS` | 720 bytes per token (1.8M tokens = 1236 MiB) |
| `MAX_NUM_SEQS` | hot buffers, staging memory and CUDA graphs, not measured separately |

Tested combinations:

| | `HOST_KV` | `KV_CACHE_BYTES` | `RESIDENT_TOKENS` | Live tokens |
|---|---|---|---|---|
| Default | 1 | 2,854,400,000 | 1,800,000 | 3.78M-7.90M |
| Small region, for over-capacity tests | 1 | 2,042,240,000 | 672,000 | not used for production |
| Without the pool | 0 | 3,000,000,000 | - | 2.61M-3.26M |

If the engine runs out of GPU memory, lower `RESIDENT_TOKENS` first. It only costs speed when more tokens than that are in use.
Lower `KV_CACHE_BYTES` next. That reduces the number of live tokens.

**Fewer than 80 GB per GPU** is untested. The weights alone take about 72.5 GiB per GPU, so there is no room on smaller cards
with four GPUs.

## Host memory

| Consumer | Default |
|---|---|
| Host pool (`/dev/shm`) | 5.4 GiB, follows from `KV_CACHE_BYTES` |
| RAM tier (`/dev/shm`) | `RAM_TIER_GIB`, 48 GiB |
| Engine processes | about 36 GiB |
| Page cache for the Engram tables | whatever is left; more is better |

The RAM tier and the page cache compete. If cold prompts get slower after you raised `RAM_TIER_GIB`, the Engram tables no longer
find enough page cache. On a machine with 64 GiB, start with `RAM_TIER_GIB=0` or a small value (not tested).

`/dev/shm` is often limited to half of the RAM. To raise it: `mount -o remount,size=80G /dev/shm`.

## The NVMe tier

The tier works in a plain directory or on its own disk. Its own disk is better, because the tier has no size limit of its own.

```bash
scripts/init-kv-store.sh /path/to/kv-store
# every 30 minutes, for example with cron:
scripts/prune-kv-store.sh /path/to/kv-store                  # own disk: at 80 % full, down to 70 %
scripts/prune-kv-store.sh --max-gib 500 /path/to/kv-store    # shared disk: fixed limit
```

Pruning deletes the oldest files and is safe while the engine runs. A missing block is a cache miss.

**Privacy.** KV blocks are derived from prompts, and parts of a prompt may be recoverable from them. Protect the directory like
the prompts themselves. An encrypted disk (for example LUKS) does this well; a random key that is thrown away at shutdown also
makes sure that nothing survives a reboot. Encryption is optional and the launcher does not set it up.

**Write volume.** During the load test the tier wrote 46 GB in about 104 minutes. Check the endurance of your drive.

**Changing the image or the weights** starts a new namespace. Old files are not used any more and disappear by pruning.

## Speed

| Setting | Effect |
|---|---|
| `PREFILL_SCHEDULE_INTERVAL` | 4 (tested) protects decode speed while others prefill. 1 gives the shortest prefill. |
| `ENGRAM_LOOKAHEAD` | 1 (tested) made cold prefill 18 % faster in an A/B test. 0 turns it off. |
| `MAX_NUM_BATCHED_TOKENS` | 4096 (tested). The prefill patch expects chunks of this size. |
| `MAX_NUM_SEQS` | 20 (tested). CUDA graph sizes are derived from it. |

## Advanced environment switches

Pass these with `EXTRA_ENV="NAME=value NAME2=value2"`. The defaults are what was tested unless noted.

<details>
<summary>Host KV pool</summary>

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_DSV41_UNI_PROMOTE_IDLE_S` | 15 | seconds a resident block must be idle before another one may replace it by promotion |
| `VLLM_DSV41_UNI_MARGIN_TOKENS` | 64 | spare tokens that are made resident ahead of decoding |
| `VLLM_DSV41_UNI_TIER_LOAD_RESIDENT` | 1 | put reloaded blocks directly into the resident region |
| `VLLM_DSV41_UNI_VERIFY` | 0 | compare tier rows with the source; for tests, slow |
| `VLLM_DSV41_HOST_KV_STATS` | 60 (launcher) | seconds between statistics lines |
| `VLLM_DSV41_HOST_KV_PROFILE` | 0 | timers around the host gather; for tests |
| `VLLM_DSV41_HOST_KV_PREFILL_GATHER_ROWS` | off | wider prefill gather; not used in the defaults |
| `VLLM_DSV41_HOST_KV_PREFILL_SHARD` | 0 | sharded prefill gather; not used in the defaults |
| `VLLM_DSV41_SWA_BLOCK_SIZE` | 32 | block size of the sliding-window cache; experimental |

</details>

<details>
<summary>Engram</summary>

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_DSV41_ENGRAM_MADV` | random | `normal` turns kernel read-ahead on again |
| `VLLM_DSV41_ENGRAM_HOSTFUNC_STATS` | 60 (launcher) | seconds between statistics lines |
| `VLLM_DSV41_ENGRAM_HOSTFUNC_IO_RETRIES` | 4 | retries of a failed read |

</details>

<details>
<summary>Prefill communication</summary>

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_DSV41_PREFILL_MOE_PIPE` | 2 (launcher) | 0 off, 1 half-batch reduce-scatter, 2 also splits the input all-gather |
| `VLLM_DSV41_PREFILL_MOE_PIPE_MIN_TOKENS` | 4096 | smallest step that uses it |
| `VLLM_DSV41_PREFILL_2MB_OPROJ_ANY` | 1 (launcher) | two-part output projection for every row count |
| `VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS` | 1024 | smallest row-sharded step |
| `VLLM_DSV41_PREFILL_COMM_TRACE` | 0 | log the path that each batch shape takes |

</details>

Do not set `VLLM_DSV41_PREFILL_ALLGATHER_UNSAFE`. It restores an old code path that produced wrong KV rows and exists only for
comparison.
