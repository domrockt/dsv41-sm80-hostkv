# Known limitations

## Not tested

- **The launcher has not started a GPU engine.** The published numbers come from the same code and the same engine arguments,
  started with a different script. The output of `scripts/launch.sh dry-run` was compared with that command: all environment
  variables and engine arguments are the same, except for the two identifiers of the NVMe tier described below.
- **The image built from this repository has not run on a GPU.** Its installed `vllm` and `nvmekv` Python files were compared with
  the image that was measured: they are identical except for line endings in two files. The compiled row-store library has the
  same machine code and different debug information.
- Only four GPUs with 80 GB, `MAX_NUM_SEQS=20`, `RAM_TIER_GIB=48` and `--privileged` were used. The launcher warns about other
  GPU counts and sizes.
- The NVMe tier was used in a plain directory on a local drive (load test) and on its own encrypted disk (production). Network file
  systems and power loss were not tested.
- The launcher passes the image id to nvmekv directly and derives the weights fingerprint. In the measured setup the image id came
  from the sentinel file and the fingerprint was set by hand.
- The load test took 104 minutes, and the production use is recent. There is no experience with weeks of uptime.

## Known problems

- **Reload bursts after a restart.** When many long sessions return in the same moment after a restart, a part of them may be
  recomputed (one of four tests). No request failed, but that burst took 317 s instead of 15 s. The lookup in nvmekv gives
  up after 2 seconds. A longer limit (`nvmekv_lookup_timeout_s`) was not tested.
- **Host memory grows during the first hour** (91 to 96 GB in the load test). It is not known whether this levels off.
- **Cold prefill is about 1 % slower** with the pool.
- **The GPUs are nearly full** with the defaults. Other programs on the same GPUs can cause out-of-memory errors.
- **A killed engine leaves files in `/dev/shm`** and loses its NVMe blocks. `scripts/launch.sh stop` and
  `scripts/shm-clean.sh` deal with the first part. The second is intended, see
  [architecture](architecture.md#why-a-wrong-block-cannot-be-served-from-nvme).

## Limits of the design

- The maximum of 7.9M live tokens is a best case that the engine calculates. Only 3.78M tokens are guaranteed.
- More RAM makes the RAM tier larger, not the live context.
- The patches only fit the base image that the Dockerfile pins. `patches/apply.sh` stops with every other version.
- The build depends on that image staying available in its registry.
- Everything is specific to DeepSeek-V4.1-Flash on SM80 GPUs.

## Security

- The API has no authentication unless `API_KEY_FILE` is set. Keep `API_HOST=127.0.0.1` without a key.
- The container runs privileged, with host network, host IPC and host PID namespace. Run it only on a machine you trust it with.
- Users share one prefix cache. Someone who can send requests and measure times can find out whether a text was sent before.
- KV blocks on NVMe are derived from prompts, see [tuning](tuning.md#the-nvme-tier).
