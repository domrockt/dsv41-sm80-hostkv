# Reproducing the measurements

This page describes how the numbers of this project were measured, and how to get comparable numbers on another machine. The
results themselves are in [benchmarks.md](benchmarks.md).

> **What is still missing.** The published numbers were measured with Python files from our own server as prompt text, which we do
> not ship. The fixed prompt text below is new. With it there are reference values for
> [decode and prefill](benchmarks.md#check-with-the-launcher-of-this-repository) and for
> [long contexts](benchmarks.md#1-to-20-streams-context-larger-than-the-gpus), but **not yet for the complete suite**. For the session
> loads, expect the same size of numbers, not the same digits.

## Quick version

```bash
# 1. The same prompt text for everyone, taken from the pinned image (about 490 MB)
bench/make-corpus.sh /path/to/corpus
export BENCH_TEXT_DIR=/path/to/corpus

# 2. Start the engine and make sure that nobody else uses it
scripts/launch.sh start

# 3. Run. "quick" needs no more than the defaults, "full" adds the long tests
python3 bench/run_suite.py run results/a --profile quick --container dsv41-vllm

# 4. Once more with other text, to see how much your own results vary
python3 bench/run_suite.py run results/b --profile quick --container dsv41-vllm --run-index 1
python3 bench/run_suite.py compare results/a/report.json results/b/report.json
```

`report.md` holds the results together with GPU, driver, CPU, RAM, kernel, image, settings and the fingerprint of the prompt text. It
contains no host name, path or address. Read it once before you publish it anyway.

## What makes two results comparable

| Must be the same | Why | Where to see it |
|---|---|---|
| Image | other code, other numbers | `image_id`; `scripts/verify-image.sh` checks the content |
| Model revision | other weights change speculative decoding | here: DeepSeek-V4.1-Flash-1214 |
| Settings | above all the KV sizes, `MAX_NUM_SEQS` and the prefill interval | `engine_args`, `engine_env` |
| Prompt text | token counts, speculative decoding and the Engram cache depend on it | `corpus` must say "reference text" |
| Profile | it defines the load | first line of the report |
| Idle machine | one other request changes everything | the script refuses to start otherwise |
| State of the caches | see the next section | order of the steps, `--run-index` |

GPU power limit, PCIe connection, RAM speed and the disk of the Engram tables may differ. Those are the differences you want to
measure, so state them.

## The four cache states

Most wrong results come from an unknown cache state. The same 115k-token prompt takes 9 s or 0.2 s, depending on where its KV is.

| State | How to get it | Published |
|---|---|---|
| Cold | a prompt that was never sent: random `--salt`, or a new `--run-index` | about 9 s |
| GPU cache | send the same prompt again at once | 0.22 s |
| RAM tier | development mode: `POST /reset_prefix_cache` between two runs with the same `--salt` | 0.45-0.52 s |
| NVMe tier | development mode: `POST /reset_prefix_cache?reset_external=true`, or a clean restart | 0.56-0.60 s, 0.86-0.92 s after a restart |

Always look at `cached` in the output. It shows how many prompt tokens were reused. A "cold" result with `cached` above 0 is not cold.

There is a fifth cache that is easy to forget: the page cache of the operating system for the Engram tables. After a start it is
empty, and the first long prompts are slower. That is why the suite begins with a warm-up that does not count. Memory pressure can
empty it again: single cold prompts were 5 to 15 % slower for that reason, in every configuration.

Development mode (`EXTRA_ENV="VLLM_SERVER_DEV_MODE=1"`) opens administrative endpoints. Use it only on a server that others cannot
reach, and turn it off afterwards.

## What each step measures

All requests use temperature 0, no reasoning, and a fixed output length (`ignore_eos`), except for the question and tool-call tests,
which need natural answers.

| Step | Method | Looks at |
|---|---|---|
| `decode.py`, 1 stream | 3 rounds of 512 tokens after a warm-up, median | pure decode speed with one fixed coding prompt, to compare versions |
| `text_kinds.py` | four prompts each for code, structured output and prose, 3 rounds, mean | what a user really gets; not part of the suite |
| `decode.py`, 16 streams | 4 rounds of 256 tokens, median of the sum | batching |
| `long_decode.py` | the tasks of `text_kinds.py` behind a separate long document per stream | decoding while KV is read from host RAM; not part of the suite, takes about 25 minutes |
| `prefill.py` | three different prompts of 430,000 characters, median | prompt processing and Engram reads |
| `sessions.py`, 16 users | one document of about 150k tokens is sent once. Then 16 sessions work on parts of it for 300 s | the normal load of coding agents |
| `sessions.py --unique`, 20 users | every session has its own 270k tokens, 5.4M in total | more context than the resident region holds |
| `long_context_qa.py` | 200 questions on facts hidden in 8 contexts of 200k-800k tokens, asked in turn | does moved KV still give the right answer? |
| `logprobs.py` | next-token distributions at 48 points after a long prompt, cold and cached | small numerical errors that a question would not show |
| `toolcalls.py` | 5 rounds with four parallel tool calls, streaming and not | the API that agents need |

In the session load, every turn appends a piece of code (median about 300 tokens) and generates an answer (median about 280 tokens),
with 0.3 s in between. Sizes are drawn from a fixed random seed, so the same arguments give the same load. It is a closed loop: a
user sends the next request only after the last answer. A faster engine therefore gets more requests, and **turns per hour** is the
main result.

Read the results of one run together. More turns per hour with more failed requests, or with far more uncached tokens per turn, is
not an improvement.

## The over-capacity test

This test shows what the pool is for. The published comparison used a smaller resident region, so that a short test could exceed it
three times:

```bash
# pool, region of 672k tokens, 12 sessions with 168k tokens each = 2.02M tokens
KV_CACHE_BYTES=2042240000 RESIDENT_TOKENS=672000 scripts/launch.sh restart
python3 bench/sessions.py out/over --users 12 --unique --doc-chars 630000 --a-tokens 300 --duration 75
```

The reference for "100 %" is the same load on an engine where it fits. Published: 6421 turns/h against 6521, time to first token
p50 0.69 s. Go back to the defaults afterwards with `scripts/launch.sh restart`.

## Testing for wrong output

A cache that returns wrong data is worse than no cache. Four checks, from coarse to fine:

1. **Questions.** Compare the answers of two engines with `long_context_qa.py score A.jsonl B.jsonl`. Use the questions of type
   `single` as the hard criterion: all of them were right in every published run. The type `hop` is too hard for the model without
   reasoning and says nothing.
2. **Distributions.** Run `logprobs.py dump` cold, then again after a reload or a restart, and compare with `cmp`.
3. **Noise first.** Make two dumps of an **unchanged** engine. They are not identical. A change is only suspicious when it is clearly
   larger than that.
4. **Bytes.** `EXTRA_ENV="VLLM_DSV41_UNI_VERIFY=1"` compares rows from the tiers with their source while the engine runs. The result
   is in the log lines with `UNI1 stats`. It costs speed, so do not measure with it.

Compare only prompts with the same cached length. When one engine continues after 512-token steps and the other after 128-token
steps, the distributions differ although nothing is wrong. That looked like a quality problem here until it was understood.

## Testing the bad moments

| Test | How | Good result |
|---|---|---|
| Clean restart | send a prompt with a fixed `--salt`, `scripts/launch.sh restart`, send it again | nearly everything `cached` |
| Hard kill | the same with `docker kill` instead of a clean stop | nothing cached, no error; the next clean restart works again |
| Leftovers | `scripts/shm-clean.sh --dry-run` after the hard kill | lists the old files, and the next start removes them |
| Burst after a restart | many long sessions at once, right after the start | no failed request. Some sessions may be recomputed, see [limitations](limitations.md#known-problems) |
| Endurance | session loads in turn for two hours or more, noting GPU memory and RAM | no error, no steady growth, the last round as fast as the first |

## How we compare two versions

One run proves little. The rules that were used for this project:

- **Same session, alternating.** For example old, new, old, new within one hour. Numbers from different days are not compared.
- **The old version runs twice.** The difference between its two runs is the noise. It was up to 2 % for turns per hour.
- **Limits before the test.** They were written down first and not changed afterwards (next table).
- **The same extras on both sides.** Our first comparisons let the new version run without tiers while the old one had them. That
  made the new version look about 1 % too good in cold prefill.
- **One change at a time.**
- **Bad results are kept.** A test that fails its limit is published or the change is dropped.

| Measurement | Limit against the old version |
|---|---|
| Turns per hour, 16 users | within 2 % |
| Decode, 1 and 16 streams | within 1 % |
| Cold prefill | within 2 % |
| Time to first token p50, 16 users | at most 0.05 s slower |
| Turns per hour, 3x over capacity | at least 85 % of the speed without overflow |
| KL divergence, cold against reloaded | at most 0.03 |
| Long-context questions | at most 2 points of 100 fewer |
| Failed requests, engine errors, preemptions | 0 |
| GPU memory | at most 80,900 MiB |

## Share your results

Results from other hardware are the most useful contribution to this project. Open an issue with the template "Benchmark result" and
paste `report.md`. Please add what the report cannot know: how the GPUs are connected, where the Engram tables are stored, and
everything that you changed.

Results that are worse than ours are just as welcome.
