# Prefill communication

`apply_comm15.py` edits the row-sharded prefill in `models/deepseek_v41/nvidia/model.py` and installs
`src/prefill_comm_opt.py`.

| Variable | Launcher | Effect |
|---|---|---|
| `VLLM_DSV41_PREFILL_MOE_PIPE` | 2 | two half batches in the MoE layer, each with a reduce-scatter instead of an all-reduce; 2 also splits the input all-gather |
| `VLLM_DSV41_PREFILL_MOE_PIPE_MIN_TOKENS` | 4096 (default) | smallest step that uses it |
| `VLLM_DSV41_PREFILL_2MB_OPROJ_ANY` | 1 | two-part output projection also for prefill chunks that share their step with decode rows |
| `VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS` | 1024 (default) | smallest row-sharded step |
| `VLLM_DSV41_PREFILL_COMM_TRACE` | off | logs the path that each batch shape takes |

**Effect.** About 4 % faster prefill on GPUs that share one PCIe 4.0 x16 uplink.

**Tests.** `tests/test_prefill_comm_opt.py` checks the row bookkeeping against a plain all-reduce, and the patcher against the
unpatched `model.py`. Needs PyTorch, no GPU.
