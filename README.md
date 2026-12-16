# dsv41-sm80-hostkv

**Serve DeepSeek-V4.1-Flash on four 80 GB SM80 GPUs, with long contexts for many users at once.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-257de0)](LICENSE)
[![CI](https://github.com/domrockt/dsv41-sm80-hostkv/actions/workflows/ci.yml/badge.svg)](https://github.com/domrockt/dsv41-sm80-hostkv/actions/workflows/ci.yml)

[Results](#results) · [Test machine](#the-test-machine) · [Quick start](#quick-start) · [How it works](#how-the-tiers-work) · [Test it yourself](#test-it-yourself) ·
[For AI assistants](AGENTS.md) · [Limitations](docs/limitations.md)

This repository adds a host-RAM KV pool and verified RAM and NVMe cache tiers to
[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80), a vLLM fork for GPUs of the Ampere (SM80) generation. It contains
the patches with their tests, a reproducible Dockerfile, a launcher, and the scripts behind every published number.

**What it changes compared with the base image**

- The engine can hold 3.8M to 7.9M tokens of live context on 4x 80 GB, instead of 2.6M to 3.3M.
- The most recent 1.8M tokens stay completely on the GPUs, so normal load runs at the same speed as without the pool.
- Sessions that were moved out come back from RAM or NVMe in about half a second per 115k tokens instead of 9 seconds.
- Engram tables are read from NVMe inside the CUDA graph, with read-ahead for prefill, so 189 GiB of tables need no RAM of
  their own.

> **Status.** The build has passed a 104-minute load test and has been in production use since 2026-12-15. That is a short time.
> Read [known limitations](docs/limitations.md) before you depend on it.

## Results

Four NVIDIA CMP 170HX (SM80, 80 GB), one desktop CPU, 123 GiB of RAM. All numbers come from the [same machine](#the-test-machine)
and the default settings, at 300 W per GPU.

| 2402 tok/s | 1501 tok/s | 5.74M tokens | 0.5 s instead of 9 s |
|:---:|:---:|:---:|:---:|
| best total, 20 streams of structured output | 20 streams with 287k tokens **each**, 3.2 times what fits on the GPUs | live context in one test, no failed request | to bring back a 115k-token session from RAM |

### Speed depends on the text

Speculative decoding guesses code and JSON well (about 70 % of the draft tokens are accepted) and prose badly (32 %). One number
would hide that, so here are all three:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/decode-by-kind-dark.svg">
  <img alt="Line chart: total decode speed for code, structured output and prose with 1 to 20 streams" src="docs/img/decode-by-kind-light.svg">
</picture>

### It keeps going when the GPUs are full

Every stream carries its own long document. From 7 streams on, the context is larger than the resident region and part of the KV
data is read from host RAM while decoding. It gets slower, but nothing is thrown out, recomputed or refused:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/decode-spill-dark.svg">
  <img alt="Line chart: total decode speed with short prompts and with about 287k tokens of context per stream" src="docs/img/decode-spill-light.svg">
</picture>

### Sessions come back instead of being recomputed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/reload-dark.svg">
  <img alt="Bar chart: time to first token of a 115k-token session from RAM, from NVMe and recomputed" src="docs/img/reload-light.svg">
</picture>

<details><summary><b>More numbers</b></summary>

| Measurement | Result |
|---|---|
| Decode, 1 stream: code / structured output / prose | 512 / 537 / 252 tok/s (mean of four prompts each) |
| Decode, 1 stream, best case of one Python prompt | 598 tok/s |
| Cold prefill, 115k-123k token prompt | 12.8k-13.1k tok/s |
| 16 agent-like users sharing one code base | 9200-9400 turns/h, time to first token p50 0.6 s |
| 20 users with 270k tokens each, nothing shared | 7200-7600 turns/h, time to first token p50 1.1-1.2 s, no errors |
| Live context: guaranteed / maximum | 3.78M / 7.90M tokens |

The maximum is the engine's own calculation for the best case. The largest load that was actually tested is 5.74M tokens.

</details>

Measured with DeepSeek-V4.1-Flash-1214, 80 GB and 300 W per GPU, PCIe 4.0 x16, reasoning off, temperature 0.
**[All results, conditions and the less flattering numbers](docs/benchmarks.md)** ·
[raw data](docs/data/) · [how to repeat them](docs/reproducing.md)

## The test machine

| | |
|---|---|
| GPUs | 4x NVIDIA CMP 170HX (GA100, Ampere, SM80), 80 GB HBM each visible to the driver |
| GPU connection | PCIe 4.0 x16 per GPU behind a Broadcom PEX880xx switch, one shared PCIe 4.0 x16 uplink, no NVLink |
| CPU, mainboard | Intel Core i5-14600K, MSI MPG Z690 FORCE WIFI |
| RAM, storage | 128 GB DDR5 at 4000 MT/s, 7.68 TB Kioxia NVMe drive |
| Software | Ubuntu 26.04.1, kernel 7.0, NVIDIA driver 615.71.09 |

**Undervolting: not at the moment.** The GPUs now run at stock voltage and 200 W each. From 2026-12-09 to 2026-12-15 production ran
at 300 W with +100 MHz on the core clock curve. Do not copy that as a safe value, every card is different.

**Clocks under load** at 200 W and stock voltage. The power limit sets the core clock; the memory clock is always 1728 MHz.

| Load | Core clock, medians of the four GPUs |
|---|---|
| Cold prefill | 1140-1230 MHz |
| Decode, 1 stream | 1230-1305 MHz |
| Decode, 16 streams | 990-1125 MHz |

**Speed by power setting.** Short single runs, not a controlled A/B test:

| Decode, coding prompts | 300 W, +100 MHz | 300 W, stock | 200 W, stock (now) |
|---|---|---|---|
| 1 stream | 598 tok/s | 579 tok/s | 531 tok/s |
| 16 streams, total | 1904 tok/s | 1816 tok/s | 1501 tok/s |

Temperatures, power draw and how this was measured: [docs/hardware.md](docs/hardware.md).

## Requirements

| | |
|---|---|
| GPUs | 4x SM80 (Ampere), 80 GB per GPU visible to the driver, GPU peer-to-peer working |
| Host RAM | about 90 GiB available with the defaults (48 GiB of it for the RAM tier); tested with 123 GiB |
| `/dev/shm` | at least 54 GiB free with the defaults |
| Disk | model (476 GB) and Engram tables (190 GiB, NVMe recommended); optionally space for the NVMe tier |
| Software | Linux, Docker with the NVIDIA Container Toolkit, Python 3, curl; root or password-less sudo for `/dev/shm` cleanup |
| Model | the DeepSeek-V4.1-Flash checkpoint, downloaded separately under its own license |

Other GPU counts or sizes are not tested. The launcher accepts them with a warning.

## Quick start

```bash
git clone https://github.com/domrockt/dsv41-sm80-hostkv.git
cd dsv41-sm80-hostkv

# 1. Build the image. This pulls the pinned base image, applies the patches and runs all CPU tests.
docker build --build-arg SOURCE_URL=https://github.com/domrockt/dsv41-sm80-hostkv -t dsv41-sm80-hostkv:latest .

# 2. Settings: set MODEL_PATH, ENGRAM_DIR and CACHE_DIR.
cp .env.example .env
$EDITOR .env

# 3. Once: write the Engram tables as shard files (about 190 GiB).
scripts/prepare-engram.sh

# 4. Optional, once: prepare a directory or a mounted disk for the NVMe tier and set KV_STORE_DIR to it.
scripts/init-kv-store.sh /path/to/kv-store

# 5. Look at the command first, then start. The first start compiles kernels (4 minutes here, later 3).
scripts/launch.sh dry-run
scripts/launch.sh start
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Write a haiku about page tables."}]
}'
```

Stop with `scripts/launch.sh stop`. Use it instead of `docker kill`: after a hard kill the NVMe tier discards everything that
run had written.

## Configuration

All settings are in [.env.example](.env.example), with the values that were tested. The most important ones:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH`, `ENGRAM_DIR`, `CACHE_DIR` | - | checkpoint, prepared Engram tables, compiled kernels |
| `GPU_DEVICES` | `0,1,2,3` | GPUs to use |
| `API_HOST`, `API_PORT`, `API_KEY_FILE` | `127.0.0.1`, `8000`, none | API endpoint and authentication |
| `MAX_NUM_SEQS` | `20` | requests that run at the same time |
| `MAX_MODEL_LEN` | `1048576` | longest context of one request |
| `HOST_KV` | `1` | host KV pool on or off |
| `RESIDENT_TOKENS` | `1800000` | tokens that are kept on the GPUs as well |
| `KV_CACHE_BYTES` | `2854400000` | GPU bytes per rank for the engine's own KV cache |
| `RAM_TIER_GIB` | `48` | RAM tier, `0` = off |
| `KV_STORE_DIR` | none | NVMe tier, empty = off |

The quick start was followed on real GPUs once, from a fresh clone to a restart, on the machine described in the results. Only
step 3 was skipped, because the Engram tables existed already. See [limitations](docs/limitations.md). How to size the values for
other machines is described in [docs/tuning.md](docs/tuning.md).

## How the tiers work

```mermaid
flowchart LR
    R[New request] --> L{Prefix known?}
    L -- "no" --> P[Prefill on the GPUs]
    L -- "yes" --> G

    subgraph live["Live context: 3.8M to 7.9M tokens"]
        G["GPU: resident region<br/>most recent 1.8M tokens"]
        H["Host KV pool in RAM<br/>5.4 GiB, shared by all GPUs"]
        G -- "copied once when a block is complete" --> H
        H -- "copied back at admission" --> G
    end

    P --> G
    G -- "finished blocks" --> T["RAM tier, 48 GiB<br/>57.5M tokens, LRU"]
    T -- "written behind, checksummed" --> N["NVMe tier<br/>limited by disk space"]
    N -- "verified on every read" --> T
    T -- "0.5 s per 115k tokens" --> G
```

DeepSeek-V4.1-Flash stores most of its KV data in compressed records of only four source layers (720 bytes per token). The
pool keeps these records once in host RAM for all GPUs. Only the index and the sliding windows have to stay on every GPU. The
resident region then puts the records of the most recent 1.8M tokens back on the GPUs, so that decode and prefill normally
never wait for PCIe. Behind that are a RAM tier and an NVMe tier for sessions that are not live any more. Every NVMe block
carries a checksum, and a block that fails any check is recomputed, never used.

[docs/architecture.md](docs/architecture.md) explains the details.

## Test it yourself

```bash
bench/make-corpus.sh /path/to/corpus                    # the same prompt text for everyone
export BENCH_TEXT_DIR=/path/to/corpus
python3 bench/run_suite.py run results/a --container dsv41-vllm
```

This writes a report with your results, hardware and settings. [docs/reproducing.md](docs/reproducing.md) explains how we measure,
what makes two results comparable, how to test for wrong output, and which limits a new version has to meet. Reference
values with this fixed text exist for decode and prefill; the published session loads used other text.

## Using this repository with an AI assistant

Most people will not have exactly this machine. [AGENTS.md](AGENTS.md) is written for language models and coding agents: it explains
what was built and why, how to check which parts fit another system, and which ideas are worth testing elsewhere. Give your
assistant the repository and ask, for example:

> Read AGENTS.md. Look at my system without changing anything. Which parts of this project are relevant for me, which are not, and
> what should I measure first?

[llms.txt](llms.txt) is a short index of the documentation for tools that look for one.

## Repository layout

| Path | Contents |
|---|---|
| [`Dockerfile`](Dockerfile) | pinned base image, patches, nvmekv, CPU tests |
| [`patches/`](patches/README.md) | vLLM patches in four groups, with checksums before and after |
| [`nvmekv/`](nvmekv/README.md) | Python package for the verified NVMe tier, with its tests |
| `scripts/` | launcher, Engram preparation, NVMe store setup and pruning, `/dev/shm` cleanup, image check |
| [`bench/`](bench/README.md) | load generator, probes, fixed prompt text and a script that runs everything |
| [`docs/`](docs/) | [architecture](docs/architecture.md), [hardware, clocks and power](docs/hardware.md), [tuning](docs/tuning.md), [benchmarks](docs/benchmarks.md), [reproducing the measurements](docs/reproducing.md), [troubleshooting](docs/troubleshooting.md), [limitations](docs/limitations.md) |
| [`AGENTS.md`](AGENTS.md), [`llms.txt`](llms.txt) | guide and index for AI assistants |
| `tests/` | tests that run without a GPU and without the image; used by the CI |

## Credits

This project stands on the work of others:

- [vLLM](https://github.com/vllm-project/vllm), the inference engine.
- [canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80), the SM80 integration of DeepSeek-V4.1-Flash and the base image.
  The host-KV offload that the pool extends comes from there as well.
- [zebgop-ops/dsv41reap-pp](https://github.com/zebgop-ops/dsv41reap-pp), the design for reading Engram rows in a CUDA host
  function.
- [0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000](https://github.com/0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000), the original Engram row store that zebgop's version builds on.
- [GNmac-lab/deepseek-v41-flash-1017-cmp170hx](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx), the overlapped row reads and the random-access hints for the weight files.
- DeepSeek, the model.

[NOTICE](NOTICE) lists which files contain adapted code.

## License

Apache License 2.0, see [LICENSE](LICENSE). Two adapted sources are under the MIT License, see
[third_party/LICENSE.MIT](third_party/LICENSE.MIT). Model weights are not included. This project is not affiliated with
DeepSeek, NVIDIA or the vLLM project.
