# Benchmarks

All numbers on this page were measured in this project. Scripts to repeat them are in [bench/](../bench/README.md), and
[reproducing.md](reproducing.md) explains the method step by step.

## Conditions

- 4x SM80 GPUs with 80 GB, 300 W limit, behind one PCIe 4.0 x16 uplink (24 GB/s for one GPU, 6.2 GB/s each for four).
- Intel Core i5-14600K (20 threads), 123 GiB RAM, local NVMe drives.
- DeepSeek-V4.1-Flash-1214 with DSpark speculative decoding (5 tokens), reasoning off, temperature 0, fixed output lengths.
- Prompts are Python source code. Speculative decoding and the Engram cache behave differently with other text.
- The load generator ran on the same machine.
- "Without the pool" means the previous build of this project: the same Engram, prefill and tier patches, but no host KV pool,
  3.0e9 bytes of KV cache per GPU, RAM and NVMe tiers on.
- The speed, 16-user, 20-user and burst results and the load test come from the final build. The 12-user, cold-prefill comparison
  and quality results come from development builds of the pool made in the hours before it. They were not all repeated.
- The engine was started with the production command line, not with the launcher of this repository.

## Speed

| Measurement | Result |
|---|---|
| Decode, 1 stream, 512 tokens, median of 3 | 597.5 tok/s |
| Decode, 16 streams, 256 tokens, 4 rounds | 1904 tok/s in total |
| The same on the engine of the load test | 579 and 1816 tok/s (without the pool, 1 stream: 578-580 on the same test setup) |
| Cold prefill, three prompts of 115k-123k tokens | 12,765 / 13,143 / 13,009 tok/s (8.9-9.5 s) |
| The same prompt again, from the GPU cache | 0.22 s |

Cold prefill is about **1 % slower than without the pool**: six prompts in the same session were 1.45 % slower with pool, RAM and
NVMe tier (range 1.0 to 1.9 %), and 1.0 % slower with the pool alone. If the Engram pages are not in the page cache, single runs
are 5 to 15 % slower in every configuration.

## Load

`bench/sessions.py` plays sessions that append code and receive answers in a closed loop, with a pause of 0.3 s between turns.

| Load | Turns per hour | Time to first token p50 / p95 | Remark |
|---|---|---|---|
| 16 users, one shared code base, contexts of 40k-150k tokens | 9208, 9318, 9311, 9382, 9263 | 0.59-0.62 s | within 2 % of the configuration without the pool |
| 12 users, 168k unshared tokens each, region reduced to 672k tokens | 6421 | 0.69 / 1.67 s | 98.5 % of the speed without overflow (6521) |
| The same 12 users without the pool, GPU cache reduced to overflow about as much, RAM tier on | 4709 | 5.70 s | about 70 % of the speed without overflow (6745) |
| 20 users, 270k unshared tokens each, 5.4M tokens in total | 7350, 7270, 7611, 7339, 7177 | 1.09-1.20 / 1.95-2.26 s | three times the resident region; no errors, no preemptions |

Two things to keep in mind:

- The often quoted 0.7 s belongs to the 12-user test with a reduced region. With 20 users and 5.4M tokens it is 1.1 to 1.2 s.
- There is no comparison without the pool for the 20-user load. That much context does not fit into the engine without it.

Before the 20-user load, the first fill of 5.4M tokens took 446 to 490 s.

## Capacity

| | Tokens | Source |
|---|---|---|
| Guaranteed for every workload | 3,775,779 | engine start-up log |
| Largest load tested | 5.4M | 20-user load above |
| Maximum | 7,898,241 | engine start-up log, best case; never loaded to this point |
| Without the pool, guaranteed / maximum | 2,610,271 / 3,256,425 | engine start-up log |
| RAM tier with 48 GiB | 57.5M | 112,347 chunks of 512 tokens |

## Reload instead of recompute

Time to first token for a 115k-token session that is no longer on the GPU:

| Source | Time |
|---|---|
| RAM tier | 0.45-0.52 s |
| NVMe tier | 0.56-0.60 s |
| NVMe tier after an engine restart | 0.86-0.92 s |
| Recomputed | about 9 s |

**Bursts after a restart are not always served from NVMe.** In four tests, 20 sessions (5.4M tokens) were requested at the same
time right after a restart. Three bursts were reloaded completely in 14 to 15 s. In the fourth, 12 of 20 sessions were
recomputed, and it took 317 s. No request failed. The cause was the 2-second limit for a lookup in nvmekv.

## Quality

The pool stores the same records in a different place, so the output should not change. It was checked with:

| Check | With the pool | Without the pool |
|---|---|---|
| KL divergence of the top-20 distribution, 89,843 positions | 0.0075 | 0.0076-0.0078 between two runs without the pool |
| Same top-1 token | 96.7 % | |
| MATH-500, level 5 | 105 / 134 | 107 / 134 |
| GSM8K, 100 questions | 97 | 96 |
| 200 questions on contexts of 227k-709k tokens, two runs | 143, 149 | 148, 149 |
| - find one fact (120) | 120, 120 | 120, 120 |
| - add two facts (32) | 23, 27 | 27, 29 |
| - combine two facts in a row (48) | 0, 2 | 1, 0 |
| Parallel tool calls | 5 / 5 | |

The model almost never solves the combined questions without reasoning, with or without the pool, so they say nothing about it.

In the load test, the next-token distributions of a 115k-token prompt were compared between the cold run and later reloads. The
mean KL divergence was 0.004 to 0.020 (limit set beforehand: 0.03).

Also in the load test, 188,940 rows from the tiers were compared with their source. None was wrong; 1,224 differed by one step
of the 4-bit quantizer, which also happens between two ranks.

The differences are within the noise of repeated runs. These are small samples. They show that nothing is badly broken, not that
the configurations are exactly equal.

## Load test

104 minutes, about 92 of them under load: 33 of 33 checks passed, no engine error, no preemption. The highest GPU memory use was
80,899 MiB. RAM use rose from 91 to 96 GB within 40 to 50 minutes. Whether it levels off was not tested.

## What is not here

- MATH-500, GSM8K and the KL test set are third-party data and are not shipped. `bench/logprobs.py` does a similar KL check with
  your own text.
- No comparison with other engines or GPUs.
- No results for other GPU counts, other model revisions, or for the image built from this repository. That image contains the
  same code as the measured one (see [limitations](limitations.md)).
