# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `docs/hardware.md`: the test machine, clocks under load, undervolting, and the decode speed at 200 W.
- Note in `docs/benchmarks.md` on which results were measured with an undervolt.

## [0.1.0] - 2026-12-15

First public version, based on `ghcr.io/canoziia/vllm-sm80` (digest in the [Dockerfile](Dockerfile)).

### Added

- Host KV pool with a resident region on the GPUs, 128-token prefix hits inside 512-token blocks, and two sets of decode graphs.
- RAM tier and NVMe tier that include the records of the host pool, with a single writer per shared block.
- nvmekv 0.1.6+fast1, the verified NVMe tier.
- Engram tables from NVMe: host-function lookup inside CUDA graphs, and read-ahead for prefill.
- Prefill communication with less waiting for PCIe.
- Fixed prompt text (`bench/make-corpus.sh`), a benchmark with one command (`bench/run_suite.py`) and a guide to the method
  (`docs/reproducing.md`).
- Decode speed by kind of text (`bench/text_kinds.py`).
- Decode speed with more context than fits on the GPUs (`bench/long_decode.py`), raw data (`docs/data/`) and charts (`docs/img/`).
- First check of the launcher and of the image built from this repository on GPUs, see `docs/benchmarks.md`.
- Guide for AI assistants (`AGENTS.md`, `llms.txt`): purpose of each part, applicability check and ideas for other systems.
- Launcher, setup and cleanup scripts, benchmark scripts, CPU tests and documentation.

### Fixed

- Wrong KV rows in the base image's tensor-parallel prefill with host-KV offload (`patches/host-kv-pool/01_prefill_local_gather.py`).
- CUDA graph capture with CPU-only Engram tables (`patches/engram/01_shm_capture.py`, `02_capture_worker_sync.py`).
