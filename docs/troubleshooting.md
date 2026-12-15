# Troubleshooting

Start with `scripts/launch.sh dry-run`. It checks the settings and prints every failed check. The engine log is shown by
`scripts/launch.sh logs`; `stop` saves it in `logs/`.

## Build

**`FAILED` at "base check".** The base image is not the pinned one. The patches fit only that version. Do not override
`BASE_IMAGE`.

**`FAILED` at "compile and compare".** A patch or source file was changed. While working on patches, use `SKIP_EXPECTED=1`, see
[CONTRIBUTING](../CONTRIBUTING.md).

**A self-test fails.** Run the tests again in the image to see the whole output:
`docker run --rm --entrypoint bash dsv41-sm80-hostkv /opt/dsv41-sm80-hostkv/patches/selftest.sh`. The tests need about 8 GB of RAM.

## Start

**"/dev/shm has N GiB free".** Files of a killed engine may still be there: `scripts/shm-clean.sh --dry-run` lists them, without
the option it removes them. Files in use are kept. Otherwise enlarge the tmpfs: `mount -o remount,size=80G /dev/shm`.

**"no valid sentinel".** The disk for the NVMe tier is not mounted, or the directory was never prepared with
`scripts/init-kv-store.sh`. `KV_STORE_OPTIONAL=1` starts without the tier.

**Out of GPU memory.** Check that nothing else uses the GPUs. Then lower `RESIDENT_TOKENS`, see [tuning](tuning.md#gpu-memory).

**The first start takes very long.** Kernels are compiled and CUDA graphs are recorded. Keep `CACHE_DIR`; later starts are much
faster.

**The engine hangs or fails at the first multi-GPU operation.** GPU peer-to-peer has to work. Check `nvidia-smi topo -p2p r`.

## Operation

**Cold prompts are slower than expected.** The Engram rows come from the disk. Look at the line `engram hostfunc stats`: `w_hit` is
the share of rows found in the page cache. If it is low, use a faster disk for `ENGRAM_DIR` or give the page cache more room
(smaller `RAM_TIER_GIB`).

**Sessions are recomputed although they should be cached.** The response field `usage.prompt_tokens_details.cached_tokens` shows
how much was reused. Look in the log for `nvmekv`:

| Message | Meaning |
|---|---|
| `enabled=False (...)` | the tier is off; the reason is in brackets |
| `a lookup probe / layout refresh is wedged` | the disk did not answer within 2 s, see [limitations](limitations.md#known-problems) |
| no hits after a crash | intended: files of a run that did not end cleanly are not trusted |
| no hits after a new image or new weights | intended: new namespace |

**The NVMe disk is full.** The engine goes on without storing. Run `scripts/prune-kv-store.sh`, regularly from then on.

**One user's long prompt slows the others down.** Raise `PREFILL_SCHEDULE_INTERVAL`.

**Is a problem caused by the pool or by the tiers?** Turn them off one at a time: `KV_STORE_DIR=`, then `RAM_TIER_GIB=0`, then
`HOST_KV=0`. Exported variables win over `.env`, for example `HOST_KV=0 scripts/launch.sh restart`.

## Reporting a problem

Please include the output of `scripts/launch.sh dry-run`, the GPU model and memory size, and the engine log from the start to the
first error. Remove private data first: the output contains your paths, and logs can contain parts of prompts.
