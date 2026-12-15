#!/usr/bin/env python3
"""Connect the Engram lookahead prefetcher (engram_lookahead.py) to the model runner's per-request hooks.

Edits models/deepseek_v41/nvidia/model_state.py: new requests, removed requests and every scheduled step are reported to
EngineHooks, which queues the Engram rows of later prefill chunks (posix_fadvise only, advisory).
Opt-in via VLLM_DSV41_ENGRAM_LOOKAHEAD=<chunks>; unset or 0 leaves the hooks at None.

Usage: 05_lookahead_hooks.py <vllm/models/deepseek_v41/nvidia/model_state.py>
"""
import sys

# (anchor that must occur exactly once, text inserted right after it)
EDITS = [
    (
'''\
    return max_graph_tokens + 2 * window


''',
'''\
def _engram_lookahead_hooks(model: nn.Module) -> Any:
    """Engram lookahead prefetch (VLLM_DSV41_ENGRAM_LOOKAHEAD, default off; common/engram_lookahead.py): the
    engine hooks, or None when off. Logs exactly one on/off line per rank (the "on" line comes with the first
    request, when the prefetcher is built); never raises."""
    try:
        from vllm.logger import init_logger
        from vllm.models.deepseek_v41.common import engram_lookahead as ela

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else -1

        def build(settings: Any) -> Any:
            from vllm.models.deepseek_v41.common.engram_hostfunc import build_lookahead

            return build_lookahead(model, settings)

        return ela.EngineHooks.create(build, rank, init_logger("vllm.models.deepseek_v41.common.engram_lookahead"))
    except Exception as e:  # noqa: BLE001 - advisory feature: never fail the engine over it
        try:
            from vllm.logger import init_logger

            init_logger(__name__).warning("engram lookahead: off (hook set-up failed: %r)", e)
        except Exception:  # noqa: BLE001
            pass
        return None


''',
    ),
    (
'''\
        super().__init__(vllm_config, model, encoder_cache, device)
''',
'''\
        # Engram lookahead prefetch (VLLM_DSV41_ENGRAM_LOOKAHEAD): None = off (the default).
        self._engram_la = _engram_lookahead_hooks(model)
''',
    ),
    (
'''\
        self._replay_start_np[req_index] = new_req_data.replay_start
''',
'''\
        if self._engram_la is not None:  # never raises
            self._engram_la.on_add(req_index, new_req_data)
''',
    ),
    (
'''\
            ) or self.vllm_config.aux_output_config.enable_return_routed_experts

''',
'''\
    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        if self._engram_la is not None:  # finished, aborted or preempted: drop its prefetch state
            self._engram_la.on_remove(req_id)

''',
    ),
    (
'''\
                req_ids=input_batch.req_ids[: input_batch.num_reqs],
            )
''',
'''\
        if self._engram_la is not None:  # queue the Engram rows of later chunks (CPU only, never raises)
            self._engram_la.on_step(input_batch)
''',
    ),
]

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
if "_engram_la" in src:
    sys.exit(f"{path}: already patched")
for anchor, new in EDITS:
    n = src.count(anchor)
    if n != 1:
        sys.exit(f"{path}: anchor found {n}x (expected 1):\n{anchor}")
    src = src.replace(anchor, anchor + new)
open(path, "w", encoding="utf-8").write(src)
print("patched", path, f"({len(EDITS)} edits)")
