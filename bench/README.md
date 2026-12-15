# Benchmark scripts

Python 3.10+, standard library only. Results and conditions are in [docs/benchmarks.md](../docs/benchmarks.md).

```bash
export BENCH_URL=http://127.0.0.1:8000          # default
export BENCH_KEY=...                            # only if the server has an API key
export BENCH_TEXT_DIR=/path/with/python/files   # prompt text
```

To run everything in a fixed order and get a report: `python3 bench/run_suite.py run OUTDIR`. The method and the conditions for a fair
comparison are in [docs/reproducing.md](../docs/reproducing.md).

| Script | Measures |
|---|---|
| `run_suite.py` | all of the below, with a report; `compare` shows the difference between two reports |
| `make-corpus.sh` | nothing: it writes the fixed prompt text |
| `decode.py` | decode speed with one or more streams |
| `text_kinds.py` | decode speed for code, structured output and prose, with one or more streams |
| `long_decode.py` | the same with a long document per stream, up to more context than fits on the GPUs |
| `prefill.py` | time to first token of one long prompt: cold, cached, or reloaded from a tier |
| `sessions.py` | many agent-like sessions in a closed loop, with shared or separate documents |
| `long_context_qa.py` | right answers about facts hidden in contexts of 200k-800k tokens |
| `logprobs.py` | KL divergence between two runs after a long prompt, for example computed against reloaded |
| `toolcalls.py` | parallel tool calls, streaming and not streaming |

Every script explains its options with `--help`, including the settings behind the published numbers (`toolcalls.py` takes only
the number of runs).

**Prompt text.** Prompts are cut from `*.py` files. Without `BENCH_TEXT_DIR` the scripts use the installed Python packages, which
may be too little: the 20-user load needs about 26 million characters. The published numbers used 467 MB of Python files. Use
`make-corpus.sh` to get the same text as everyone else. Other text
gives other token counts and cache hit rates, so compare only runs with the same directory.

**Before you measure.** Run on an idle server, and repeat each measurement. Leave out the first run after a start, because the
page cache for the Engram tables is still cold.

These are cleaned-up versions of the scripts that produced the published numbers. The load pattern, the prompts and the
calculations were kept. The cleaned-up versions were tested against a stand-in server (`tests/bench_smoke.py`), not against a GPU
engine.
