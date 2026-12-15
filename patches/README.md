# vLLM patches

Four groups of patches for the vLLM package in the pinned base image.

| Group | What it does | Switch |
|---|---|---|
| [engram](engram/README.md) | reads the Engram tables from NVMe inside CUDA graphs, with read-ahead | `VLLM_DSV41_ENGRAM_*` |
| [prefill-comm](prefill-comm/README.md) | less waiting for PCIe during prefill | `VLLM_DSV41_PREFILL_*` |
| [host-kv-pool](host-kv-pool/README.md) | KV records in host RAM with a resident region on the GPUs | `VLLM_DSV41_UNI_*`, `VLLM_DSV41_HOST_KV_*` |
| [tier](tier/README.md) | one writer per shared row of the RAM tier | `VLLM_KV_OFFLOAD_REPLICATED_WRITER_RANK` |

Almost everything is off without its environment variable. Two changes are always active: `engram/03` sets `MADV_RANDOM` on the
tables, and `host-kv-pool/01` fixes wrong KV rows in the base image's host-KV prefill.

## How they are applied

`apply.sh` runs during the image build:

1. `base.sha256`: every file that will be changed must be the expected one.
2. The patch scripts replace exact text. If a passage is missing or occurs too often, the script stops.
3. `expected.sha256`: the result must match the tree the published numbers were measured with, apart from line endings.

`selftest.sh` then runs all CPU tests. They can be repeated in the finished image, or with `scripts/verify-image.sh`.

The patches depend on each other: `host-kv-pool/05` needs `host-kv-pool/01-04` and both `tier` patches. `apply.sh` knows the order.

Comments in the inserted code contain short names such as "uni1", "comm15" or "hkv16". These are working names of development
stages. They were kept so that the installed files stay identical to the measured ones.
