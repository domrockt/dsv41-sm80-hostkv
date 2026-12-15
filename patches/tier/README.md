# Tier integration

With tensor parallelism all ranks share one copy of a block in the RAM tier.

| File | Purpose |
|---|---|
| `01_single_writer.py` | only the rank in `VLLM_KV_OFFLOAD_REPLICATED_WRITER_RANK` writes the shared copy, all ranks read it |
| `02_tiering_writer.py` | makes the switch work with `TieringOffloadingSpec` (RAM plus NVMe) as well |

Without the variable the behaviour is unchanged: every rank writes the same copy at the same time. That is four times the PCIe
traffic, and the copy can become a mix of ranks whose 4-bit rounding differs.

The rest of the tier support (records of the host pool in tier blocks) is part of
[host-kv-pool/05_resident_region.py](../host-kv-pool/05_resident_region.py). The NVMe tier itself is the separate package
[nvmekv](../../nvmekv/README.md).

**Test.** `tests/selftest_tier.py` checks the switch in the installed package without a GPU.
