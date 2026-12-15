# nvmekv

A file-system KV cache for vLLM that checks every block before it is used. A damaged, foreign or half-written file becomes a cache
miss, never wrong data and never an engine crash.

Version 0.1.6+fast1. No dependencies of its own; PyTorch and vLLM come from the engine image. `import nvmekv` has no side effects.

## Two ways to use it

| Class | Place | Status |
|---|---|---|
| `nvmekv.tier.NvmekvTier` | behind vLLM's RAM tier (`TieringOffloadingSpec`); only the scheduler process writes | **used by the launcher**, tested on GPUs |
| `nvmekv.safe_fs_backend.SafeFSBackend` with `nvmekv.safe_fs_spec` | directly between GPU and files (`FSOffloadingSpec`) | not used here |

The header of `tier.py` still calls it a prototype that was only tested on CPUs. That comment is older than the GPU tests. The file
is unchanged so that it stays identical to the tested one.

## What is guaranteed

1. Data is only used if the header and the payload checksum are correct and namespace, block hash, group, size and epoch match.
2. Every error (damaged file, timeout, I/O error, full disk) ends as a miss, and vLLM recomputes the tokens.
3. Files are written under a temporary name and renamed. A partly written file is never a hit.
4. Without a sentinel with the right volume id, or without a weights fingerprint and an image id, the tier stays off. It never
   creates its root directory.
5. After a crash or `kill -9`, all files of that run are ignored.

The tests inject faults to check these points. That shows that the injected faults were caught, not that no other fault exists.
Power loss was not tested. The launcher turns `fsync` off, because a lost cache block only costs time.

## Configuration

`scripts/launch.sh` writes the configuration. By hand it looks like this:

```json
{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_load_failure_policy": "recompute",
  "kv_connector_extra_config": {
    "spec_name": "TieringOffloadingSpec",
    "cpu_bytes_to_use": 51539607552,
    "eviction_policy": "lru",
    "secondary_tiers": [{
      "type": "NvmekvTier",
      "module_path": "nvmekv.tier",
      "root_dir": "/nvmekv",
      "subdir": "cpu-tier",
      "io_threads": 8,
      "negative_index": true,
      "nvmekv_expect_volume_id": "<from the sentinel>",
      "nvmekv_weights_fp": "<fingerprint of the weights and the block format>",
      "nvmekv_image_id": "<docker image id>",
      "nvmekv_checksum": "blake3",
      "nvmekv_file_fsync": false,
      "nvmekv_dir_fsync": "none",
      "nvmekv_single_read": true,
      "nvmekv_enospc": "skip"
    }]
  }
}
```

`kv_load_failure_policy` must be `recompute`; with another policy the engine does not start.

**Change the fingerprint whenever the meaning of a block changes**, for example with new weights or another block format. nvmekv
cannot notice that on its own.

## Tools

| Tool | Purpose |
|---|---|
| `tools/nvmekv-init.py` | writes and shows the sentinel; `scripts/init-kv-store.sh` is the simple way to use it |
| `tools/janitor.py` | checks and deletes files of unclean runs, foreign namespaces and leftovers; only reports without `--apply` |

`scripts/prune-kv-store.sh` limits the size of the store.

## Tests

```bash
python3 tests/test_fast.py
python3 tests/test_layout.py
python3 tests/test_faults.py
```

Without vLLM the cases that need it are skipped. In the image, `NVMEKV_REQUIRE_VLLM=1` turns a skipped case into an error;
`scripts/verify-image.sh` runs them this way.
