# Architecture

This document describes what the patches add to the base image and why. File names refer to the installed `vllm` package unless
they start with `patches/` or `nvmekv/`.

## The KV data of the model

For every token the engine keeps three kinds of data:

| Data | Size | Where it lives with the pool |
|---|---|---|
| Compressed KV records of the four source layers (2, 8, 14, 20) | 720 B per token | host RAM, plus the resident region on the GPUs |
| Indexer keys, used to select the rows a query attends to | about 170 B per token | every GPU |
| Sliding-window KV of all 43 layers, last 128 tokens | constant per request | every GPU |

The records make up about four fifths of the data that grows with the context, and they are identical on all ranks. Attention
reads only the rows that the Indexer selects. That is what makes it possible to keep them outside the GPU.

The base image can already place the records in host RAM ("host KV offload"). It reads every missing row over PCIe during
prefill and decode. On a machine where all four GPUs share one PCIe uplink this costs speed under load.

## Host KV pool with a resident region

`patches/host-kv-pool/05_resident_region.py` and `uni_resident.py` turn the offload into two levels:

- **Host pool.** One pinned file in `/dev/shm`, shared by all ranks. It holds the records of every live block, 5.4 GiB for about
  8.1M token slots.
- **Resident region.** `RESIDENT_TOKENS` tokens (default 1.8M, 1236 MiB per GPU) of the same records on every GPU.

A small allocator on the CPU maps blocks of 512 tokens to the region. It runs on every rank and makes the same decisions
everywhere, because every rank sees the same scheduler output. Its rules:

1. A block that a request appends to is resident before the step that writes it. Writing is therefore a pure GPU operation.
2. A block is copied to the host pool once, when it is complete or when its request ends. Rank `block % ranks` does the copy.
3. Only blocks with a finished host copy can be evicted. A block is always valid on the GPU or in the host pool.
4. A cached prefix that is no longer resident is copied back when its request is admitted.
5. A block that is read from the host again and again is promoted back into the region when there is room or when another block
   has been idle long enough (`VLLM_DSV41_UNI_PROMOTE_IDLE_S`).

When all blocks of a batch are resident, prefill and decode read GPU memory only and need one extra table lookup. Decode has two
sets of CUDA graphs for this: one for fully resident batches and one that can also read from the host
(`VLLM_DSV41_UNI_VARIANT_GRAPHS`).

**Prefix-cache granularity.** The pool works with blocks of 512 tokens, because smaller blocks need more GPU memory for
bookkeeping. `VLLM_DSV41_UNI_SUBBLOCK_HITS=128` still lets the prefix cache hit in steps of 128 tokens inside a block, so an
agent turn recomputes about as few tokens as without the pool (about 680 to 690 in the 16-user load).

### Capacity

With the defaults the engine reports at start-up:

```
GPU KV cache size: 3,775,779 tokens
dynamic range: 3,775,779-7,898,241 tokens
```

The lower value holds for every workload. The upper value needs long contexts with few active sliding windows. Without the pool,
and with 3.0e9 bytes of KV cache per GPU, the engine reports 2,610,271 to 3,256,425 tokens.

The pool does not get bigger with more RAM. Its size follows from the number of Indexer blocks that fit into `KV_CACHE_BYTES`
on the GPU. More RAM helps the RAM tier.

## RAM and NVMe tiers

Blocks of finished or preempted sessions leave the live context at some point. vLLM's offloading connector moves them through
two tiers:

- **RAM tier.** Pinned shared memory of `RAM_TIER_GIB`, managed by vLLM with LRU eviction. One chunk holds 512 tokens and has
  458,752 bytes: 368,640 bytes of compressed records plus 90,112 bytes of Indexer data, 896 bytes per token in total. 48 GiB
  hold 57.5M tokens.
- **NVMe tier.** The `NvmekvTier` class of [nvmekv](../nvmekv/README.md). The scheduler process writes blocks behind the RAM
  tier, one file per block.

`patches/tier/` makes rank 0 the only writer of a shared RAM row. Without it all ranks write the same row at the same time, which
costs four times the PCIe traffic and can mix rows whose 4-bit rounding differs between ranks.

The pool patch teaches the connector about the two parts of a block. When a block is resident, its records are stored straight
from the GPU; otherwise they come from the host pool. A reloaded block goes into the resident region directly
(`VLLM_DSV41_UNI_TIER_LOAD_RESIDENT`).

### Why a wrong block cannot be served from NVMe

- The store directory needs a sentinel file with a volume id that matches the launcher's. If a disk is not mounted, the tier stays
  off and the root file system is not filled.
- Every block file belongs to a namespace made of the volume id, a fingerprint of the weights, the image id and the block
  format. The launcher adds `-uni512` to the fingerprint when the pool is on, because the two formats must never be mixed.
- Every file has a header with its own checksum, the block hash, the size and the epoch of the process that wrote it, and a
  checksum over the payload. All of them are checked before the data is used.
- Files of a run that did not end cleanly are never trusted again.
- Any failure is a cache miss, and the tokens are recomputed.

These checks protect against damaged, foreign and half-written files. They do not protect against someone who can write to the
directory on purpose.

## Engram tables from NVMe

The model looks up rows of 256 bytes in hash tables of 189 GiB. The tables are split into page-aligned shard files once
(`scripts/prepare-engram.sh`) and mapped read-only. The page cache keeps what fits.

- `engram_rowstore.cpp` reads rows with a thread pool: rows that are in the page cache first, then read-ahead for all misses at
  once, then the misses.
- `engram_hostfunc.py` puts the whole lookup into the CUDA stream as a host function. No Python code runs during the step, so
  decode can use full CUDA graphs although the tables are files.
- `engram_lookahead.py` uses the fact that the row numbers depend only on the prompt's token ids. While one prefill chunk
  computes, a background thread asks the kernel to read the rows of the next chunk. This is only advice to the page cache: a
  wrong or late prediction costs time, never correctness.

## Prefill communication

The base image splits prefill rows across the GPUs and moves data over a PCIe ring. `patches/prefill-comm/` removes work that is
not hidden behind computation: the MoE layer runs in two half batches that each need a reduce-scatter instead of an all-reduce,
and the two-part output projection also applies when a prefill chunk shares its step with decode rows. Every path is off unless
its environment variable is set. The launcher sets `VLLM_DSV41_PREFILL_MOE_PIPE=2` and `VLLM_DSV41_PREFILL_2MB_OPROJ_ANY=1`.

## Scheduling

`--prefill-schedule-interval 4` runs prefill work only in every fourth step while other requests decode. With 12 users decoding
during a 114k-token prefill, the decode speed per user rose from 24 to 65 tok/s, and the prefill took 17.0 s instead of 11.2 s.
