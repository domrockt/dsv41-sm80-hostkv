# Benchmarks

All numbers on this page were measured in this project. Scripts to repeat them are in [bench/](../bench/README.md), and
[reproducing.md](reproducing.md) explains the method step by step.

## Conditions

- 4x NVIDIA CMP 170HX (SM80) with 80 GB, 300 W limit, behind one PCIe 4.0 x16 uplink (24 GB/s for one GPU, 6.2 GB/s each for four).
- Intel Core i5-14600K (20 threads), 123 GiB RAM, local NVMe storage. More in [hardware.md](hardware.md).
- GPU voltage: the load test and the test windows before it ran at stock voltage. The production engine ran with an undervolt of
  +100 MHz on the core clock curve on that day. The 597.5 and 1904 tok/s below were measured there.
- DeepSeek-V4.1-Flash-1214 with DSpark speculative decoding (5 tokens), reasoning off, temperature 0, fixed output lengths.
- Prompts are Python source code. Speculative decoding and the Engram cache behave differently with other text.
- The load generator ran on the same machine.
- "Without the pool" means the previous build of this project: the same Engram, prefill and tier patches, but no host KV pool,
  3.0e9 bytes of KV cache per GPU, RAM and NVMe tiers on.
- The speed, 16-user, 20-user and burst results and the load test come from the final build. The 12-user, cold-prefill comparison
  and quality results come from development builds of the pool made in the hours before it. They were not all repeated.
- The engine was started with the production command line. A short check with the launcher and the image of this repository is in
  [its own section](#check-with-the-launcher-of-this-repository).

## Speed

| Measurement | Result |
|---|---|
| Decode, 1 stream, one Python prompt, 512 tokens, median of 3 | 597.5 tok/s |
| Decode, 16 streams, four coding prompts, 256 tokens, 4 rounds | 1904 tok/s in total |
| The same on the engine of the load test | 579 and 1816 tok/s (without the pool, 1 stream: 578-580 on the same test setup) |
| Cold prefill, three prompts of 115k-123k tokens | 12,765 / 13,143 / 13,009 tok/s (8.9-9.5 s) |
| The same prompt again, from the GPU cache | 0.22 s |

**The decode speed depends on the text.** Speculative decoding guesses code well and prose badly. `bench/text_kinds.py`, one stream,
512 tokens, four prompts per kind, three rounds:

| Kind | Mean | Mean per prompt | Accepted draft tokens |
|---|---|---|---|
| Code | 512 tok/s | 493-538 | 70 % |
| Structured output (JSON, YAML, CSV) | 537 tok/s | 417-642 | 71 % |
| Prose | 252 tok/s | 239-260 | 32 % |
| Mean of the three | 434 tok/s | | |

The 597.5 tok/s above come from a single Python prompt that suits speculative decoding. Use that number only to compare versions.

### 1 to 20 streams, short prompts

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/decode-by-kind-dark.svg">
  <img alt="Line chart: total decode speed for code, structured output and prose with 1 to 20 streams" src="img/decode-by-kind-light.svg">
</picture>

Total / per stream in tok/s, 512 tokens, two rounds (four with one stream).

<details><summary>All values</summary>

| Streams | Code | Structured | Prose | Mean of the three |
|---|---|---|---|---|
| 1 | 526 / 526 | 546 / 546 | 250 / 250 | 441 / 441 |
| 2 | 769 / 384 | 866 / 433 | 409 / 205 | 681 / 341 |
| 3 | 902 / 301 | 946 / 315 | 479 / 160 | 776 / 259 |
| 4 | 1045 / 261 | 1132 / 283 | 604 / 151 | 927 / 232 |
| 5 | 1075 / 215 | 1176 / 235 | 646 / 129 | 966 / 193 |
| 6 | 1243 / 207 | 1340 / 223 | 758 / 126 | 1114 / 186 |
| 7 | 1384 / 198 | 1456 / 208 | 832 / 119 | 1224 / 175 |
| 8 | 1502 / 188 | 1600 / 200 | 911 / 114 | 1338 / 167 |
| 9 | 1390 / 154 | 1483 / 165 | 844 / 94 | 1239 / 138 |
| 10 | 1518 / 152 | 1597 / 160 | 928 / 93 | 1348 / 135 |
| 11 | 1604 / 146 | 1709 / 155 | 998 / 91 | 1437 / 131 |
| 12 | 1686 / 140 | 1796 / 150 | 1052 / 88 | 1511 / 126 |
| 13 | 1793 / 138 | 1890 / 145 | 1120 / 86 | 1601 / 123 |
| 14 | 1910 / 136 | 2035 / 145 | 1196 / 85 | 1714 / 122 |
| 15 | 2008 / 134 | 2088 / 139 | 1255 / 84 | 1784 / 119 |
| 16 | 2129 / 133 | 2240 / 140 | 1318 / 82 | 1896 / 118 |
| 17 | 2047 / 120 | 2163 / 127 | 1291 / 76 | 1834 / 108 |
| 18 | 2144 / 119 | 2269 / 126 | 1353 / 75 | 1922 / 107 |
| 19 | 2167 / 114 | 2291 / 121 | 1401 / 74 | 1953 / 103 |
| 20 | 2268 / 113 | 2402 / 120 | 1458 / 73 | 2043 / 102 |

</details>

The total is the sum of the speeds of all streams after their first token. It is lower with 9 streams than with 8, and lower
with 17 than with 16, for all three kinds. The code line with 16 streams is higher than the 1904 tok/s above because the prompts and the
output length differ. Raw data: [decode-short.json](data/decode-short.json).

```bash
python3 bench/text_kinds.py --streams 1,8,16,20 --rounds 2
```

### 1 to 20 streams, context larger than the GPUs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/decode-spill-dark.svg">
  <img alt="Line chart: total decode speed with short prompts and with about 287k tokens of context per stream" src="img/decode-spill-light.svg">
</picture>

The unfriendly case: the same tasks, but every stream first carries its own document of 257k to 330k tokens (287k on average). With 20
streams that is 5.74M tokens, 3.2 times the resident region of 1.8M. The documents were in the live context and only the last few tokens were new
(at most 166), so this measures decoding, not prefill.

- With **20 streams** the total is **1501 tok/s** instead of 2043 with short prompts, 27 % less. Every stream still gets 58 tok/s
  (prose) to 88 tok/s (structured output).
- With one stream the long context alone costs 16 %. Nothing is read from the host there.
- The first token takes 0.5 s with one stream and 2.2 s with 20 (median), 3.8 s at worst.
- No failed request, no preemption.

<details><summary>All values: total / per stream in tok/s</summary>

| Streams | Context | Code | Structured | Prose | Mean of the three | Against short prompts | First token p50 |
|---|---|---|---|---|---|---|---|
| 1 | 0.28M | 382 / 382 | 510 / 510 | 218 / 218 | 370 / 370 | -16 % | 0.5 s |
| 2 | 0.56M | 627 / 314 | 707 / 353 | 374 / 187 | 569 / 285 | -16 % | 0.6 s |
| 3 | 0.82M | 792 / 264 | 806 / 268 | 441 / 147 | 680 / 226 | -12 % | 0.7 s |
| 4 | 1.08M | 947 / 237 | 1002 / 250 | 552 / 138 | 834 / 208 | -10 % | 0.8 s |
| 5 | 1.34M | 906 / 181 | 1022 / 204 | 591 / 118 | 839 / 168 | -13 % | 0.9 s |
| 6 | 1.61M | 866 / 144 | 1060 / 177 | 665 / 111 | 864 / 144 | -22 % | 1.0 s |
| 7 | 1.89M | 954 / 136 | 1036 / 148 | 639 / 91 | 876 / 125 | -28 % | 1.0 s |
| 8 | 2.16M | 1046 / 131 | 1140 / 142 | 702 / 88 | 963 / 120 | -28 % | 1.2 s |
| 9 | 2.42M | 1092 / 121 | 1218 / 135 | 742 / 82 | 1018 / 113 | -18 % | 1.3 s |
| 10 | 2.71M | 1186 / 118 | 1338 / 134 | 820 / 82 | 1114 / 111 | -17 % | 1.4 s |
| 11 | 2.97M | 1269 / 115 | 1367 / 124 | 864 / 79 | 1167 / 106 | -19 % | 1.5 s |
| 12 | 3.24M | 1358 / 113 | 1450 / 121 | 923 / 77 | 1244 / 104 | -18 % | 1.6 s |
| 13 | 3.53M | 1242 / 96 | 1413 / 109 | 873 / 67 | 1176 / 90 | -27 % | 1.8 s |
| 14 | 3.83M | 1320 / 94 | 1471 / 105 | 918 / 66 | 1236 / 88 | -28 % | 1.7 s |
| 15 | 4.13M | 1378 / 92 | 1509 / 101 | 968 / 65 | 1285 / 86 | -28 % | 1.9 s |
| 16 | 4.45M | 1426 / 89 | 1565 / 98 | 1002 / 63 | 1331 / 83 | -30 % | 1.9 s |
| 17 | 4.78M | 1464 / 86 | 1622 / 95 | 1034 / 61 | 1373 / 81 | -25 % | 2.0 s |
| 18 | 5.11M | 1506 / 84 | 1696 / 94 | 1071 / 60 | 1424 / 79 | -26 % | 2.2 s |
| 19 | 5.43M | 1546 / 81 | 1717 / 90 | 1124 / 59 | 1462 / 77 | -25 % | 2.2 s |
| 20 | 5.74M | 1588 / 79 | 1763 / 88 | 1152 / 58 | 1501 / 75 | -27 % | 2.2 s |

</details>

**How much of this is the host pool?** The levels were repeated with the first 320,000 characters of each document (73k-77k tokens on
average), so that all streams fit on the GPUs:

| Streams | Fits on the GPUs | Does not fit | Difference |
|---|---|---|---|
| 8 | 1219 tok/s | 963 tok/s | -21 % |
| 12 | 1344 tok/s | 1244 tok/s | -7 % |
| 16 | 1650 tok/s | 1331 tok/s | -19 % |
| 20 | 1738 tok/s | 1501 tok/s | -14 % |

The contexts of the two columns differ in length, so the difference is an upper estimate and not only the cost of host reads.

**Was the host really used?** Yes. In the engine log, 1410 of 1434 steps in the first minute read from the host pool, 3.6 MiB per step
on the first GPU. With 4 streams or fewer no step
did. In the minute with 6 and 5 streams some steps still read from the host, although the contexts would fit.

One run on one day, two rounds per value. Raw data: [decode-long.json](data/decode-long.json).

```bash
python3 bench/long_decode.py out.jsonl --doc-chars 1180000 --offset 10 --control-chars 320000
```

### Prefill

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
| Largest load tested | 5.74M | 20 streams with long documents, see above |
| Maximum | 7,898,241 | engine start-up log, best case; never loaded to this point |
| Without the pool, guaranteed / maximum | 2,610,271 / 3,256,425 | engine start-up log |
| RAM tier with 48 GiB | 57.5M | 112,347 chunks of 512 tokens |

## Reload instead of recompute

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/reload-dark.svg">
  <img alt="Bar chart: time to first token of a 115k-token session from RAM, from NVMe and recomputed" src="img/reload-light.svg">
</picture>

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

## Check with the launcher of this repository

2026-12-15, fresh clone, image built from the repository, default settings with an NVMe tier, fixed prompt text from
`bench/make-corpus.sh`:

| Check | Result |
|---|---|
| First start with an empty cache / restart including the stop | 3 min 52 s / 2 min 45 s |
| Live context reported by the engine | 3,775,779-7,898,241 tokens, the same as above |
| `prefill.py` 602, 603, 604 (117k-120k tokens) | 13,049 / 13,163 / 13,081 tok/s |
| `prefill.py` 606 twice with the same salt | 9.24 s, then 0.22 s |
| The same prompt after `launch.sh restart` | 0.91 s, 121,344 of 121,797 tokens from the cache |
| `decode.py`, 1 stream, 512 tokens | 597 tok/s |
| `decode.py`, 16 streams, 256 tokens | 1879 tok/s in total |
| `toolcalls.py` | 5 of 5, after the restart 2 of 2 |

No engine error. This was a check of about 8 minutes, not a load test.

## What is not here

- MATH-500, GSM8K and the KL test set are third-party data and are not shipped. `bench/logprobs.py` does a similar KL check with
  your own text.
- No comparison with other engines or GPUs.
- No results for other GPU counts or other model revisions.
