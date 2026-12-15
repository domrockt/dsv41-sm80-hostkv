#!/usr/bin/env python3
"""apply_comm15.py VLLM_PKG_DIR - apply the opt-in prefill comm patch "comm15".

Edits `models/deepseek_v41/nvidia/model.py` by exact-text replacement (every
anchor must occur exactly once, otherwise nothing is written and the exit code
is non-zero) and installs `prefill_comm_opt.py` beside `pcie_dma_ring.py`.
Every new code path is gated by an env flag that defaults to off, see
`prefill_comm_opt.py`:

  VLLM_DSV41_PREFILL_MOE_PIPE=1|2            pipelined 2-microbatch MoE
  VLLM_DSV41_PREFILL_MOE_PIPE_MIN_TOKENS=N   (default 4096)
  VLLM_DSV41_PREFILL_2MB_OPROJ_ANY=1         2-microbatch o_proj for any M
  VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS=N  row-sharded prefill from N rows
                                             (default 1024 = stock, 256..1024)
  VLLM_DSV41_PREFILL_COMM_TRACE=1            log the path per batch shape
"""

import pathlib
import py_compile
import shutil
import sys

MARK = "comm15"

# 1. Plans and the two ring closures, right before the stock `_ag_bf16`.
OLD_SETUP = '''        q_scratch = (
            torch.empty(S * H + (S * H // 32) * 2, dtype=torch.uint8, device=dev)
            if use_ag_int8
            else None
        )

        def _ag_bf16(shard: torch.Tensor, out_full: torch.Tensor) -> None:
'''
NEW_SETUP = '''        q_scratch = (
            torch.empty(S * H + (S * H // 32) * 2, dtype=torch.uint8, device=dev)
            if use_ag_int8
            else None
        )

        # ---- comm15 (opt-in, default off; see prefill_comm_opt.py) ----
        from .specialized_decode.ampere import prefill_comm_opt as _comm15

        _c15_max_chunk = getattr(dma, "max_chunk_bytes", None)
        _c15_moe = (
            _comm15.plan_moe_pipe(
                M,
                W,
                H,
                expert_parallel=bool(self.parallel_config.enable_expert_parallel),
                max_chunk_bytes=_c15_max_chunk,
            )
            if dma is not None
            else None
        )
        _c15_oproj = (
            _comm15.plan_oproj_any(
                M,
                W,
                H,
                stock_applies=use_2mb_oproj,
                max_chunk_bytes=_c15_max_chunk,
            )
            if dma is not None
            else None
        )
        # Row bookkeeping once per batch, not once per layer.
        _c15_part_ids = (
            _comm15.split_ids(_c15_moe[0], input_ids) if _c15_moe is not None else None
        )
        _c15_oproj_idx = (
            _comm15.split_row_index(_c15_oproj, dev) if _c15_oproj is not None else None
        )
        _comm15.trace_path(
            M=M,
            W=W,
            S=S,
            layers=len(layer_ids),
            stock_2mb_moe=use_2mb_moe,
            stock_2mb_oproj=use_2mb_oproj,
            ag_int8=use_ag_int8,
            moe_pipe=(0 if _c15_moe is None else (2 if _c15_moe[1] else 1)),
            oproj_any=_c15_oproj is not None,
        )

        def _c15_ag_part(
            shard_part: torch.Tensor,
            out_part: torch.Tensor,
            part: int,
            stream: torch.cuda.Stream,
        ) -> None:
            assert dma is not None and _c15_moe is not None
            if q_scratch is not None and dma.supports_shard_int8(shard_part):
                n0 = _comm15.int8_packed_bytes(_c15_moe[0].s0, H)
                scratch = q_scratch[:n0] if part == 0 else q_scratch[n0:]
                dma.all_gather_int8(shard_part, out_part, scratch, stream=stream)
            elif dma.supports_shard(shard_part):
                dma.all_gather(shard_part, out_part, stream=stream)
            else:
                with torch.cuda.stream(stream):
                    dist.all_gather_single(out_part, shard_part, group=tp_dev_group)

        def _c15_rs_part(
            inp: torch.Tensor, out: torch.Tensor, stream: torch.cuda.Stream
        ) -> None:
            assert dma is not None
            if dma.supports_full(inp):
                dma.reduce_scatter(inp, out, stream=stream)
            else:
                with torch.cuda.stream(stream):
                    dist.reduce_scatter_single(out, inp, group=tp_dev_group)

        def _ag_bf16(shard: torch.Tensor, out_full: torch.Tensor) -> None:
'''

# 2. The any-M 2-microbatch o_proj, between the stock aligned path and the
#    stock single reduce-scatter.
OLD_OPROJ = '''                    def_stream.wait_event(ev_h1_done)
                else:
                    try:
                        layer.attn.wo_b.reduce_results = False
                        y_partial = layer.attn._o_proj(attn_out, positions)
'''
NEW_OPROJ = '''                    def_stream.wait_event(ev_h1_done)
                elif (
                    _c15_oproj is not None
                    and isinstance(attn_out, torch.Tensor)
                    and attn_out.dim() >= 2
                    and dma is not None
                ):
                    # comm15: 2-microbatch o_proj with the first part's ring
                    # reduce-scatter behind the second part, for any M.
                    def _c15_o_proj_part(
                        a_rows: torch.Tensor,
                        out_rows: torch.Tensor,
                        _attn: typing.Any = layer.attn,
                    ) -> None:
                        _attn._o_proj(
                            a_rows, positions[: a_rows.shape[0]], out=out_rows
                        )

                    try:
                        layer.attn.wo_b.reduce_results = False
                        _comm15.run_oproj_2mb(
                            split=_c15_oproj,
                            attn_out=attn_out,
                            o_proj=_c15_o_proj_part,
                            full_buf=full_buf,
                            shard_buf=shard_buf,
                            rs_part=_c15_rs_part,
                            def_stream=def_stream,
                            comm_stream=comm_stream,
                            events=evs,
                            row_index=_c15_oproj_idx,
                        )
                    finally:
                        layer.attn.wo_b.reduce_results = orig_wob_reduce
                    del attn_out
                else:
                    try:
                        layer.attn.wo_b.reduce_results = False
                        y_partial = layer.attn._o_proj(attn_out, positions)
'''

# 3. The pipelined MoE, ahead of the stock 2-microbatch MoE.
OLD_MOE = '''            _ag_bf16(x_ffn_loc, full_buf)
            del x_ffn_loc
            x_ffn_in = full_buf[:M]

            # 3. FFN / MoE
            moe_cfg = getattr(layer.ffn.experts, "moe_config", None)
            if not is_last:
                if (
                    use_2mb_moe
                    and moe_cfg is not None
                    and mega_gate_metadata is None
                    and dma is not None
                ):
'''
NEW_MOE = '''            # 3. FFN / MoE
            moe_cfg = getattr(layer.ffn.experts, "moe_config", None)
            _c15_pipe_this = (
                _c15_moe is not None
                and not is_last
                and moe_cfg is not None
                and mega_gate_metadata is None
                and dma is not None
            )
            if _c15_pipe_this and _c15_moe[1]:
                # comm15 mode 2: run_moe_pipe gathers the MoE input in two
                # parts, the second one behind microbatch 0.
                x_ffn_in = None
            else:
                _ag_bf16(x_ffn_loc, full_buf)
                x_ffn_in = full_buf[:M]
                if not _c15_pipe_this:
                    del x_ffn_loc
            if not is_last:
                if _c15_pipe_this:
                    # comm15: shard-aligned 2-microbatch MoE, each microbatch
                    # ring reduce-scattered straight into the local shard.
                    orig_skip = moe_cfg.skip_final_all_reduce
                    try:
                        moe_cfg.skip_final_all_reduce = True
                        _comm15.run_moe_pipe(
                            split=_c15_moe[0],
                            split_ag=_c15_moe[1],
                            ffn=lambda _x, _ids, _ffn=layer.ffn: _ffn(_x, _ids, None),
                            x_ffn_loc=x_ffn_loc,
                            x_ffn_full=None if _c15_moe[1] else full_buf,
                            input_ids=input_ids,
                            full_buf=full_buf,
                            shard_buf=shard_buf,
                            ag_part=_c15_ag_part,
                            rs_part=_c15_rs_part,
                            def_stream=def_stream,
                            comm_stream=comm_stream,
                            events=evs,
                            part_ids=_c15_part_ids,
                        )
                    finally:
                        moe_cfg.skip_final_all_reduce = orig_skip
                    del x_ffn_in, x_ffn_loc
                    async_eng_g = None
                elif (
                    use_2mb_moe
                    and moe_cfg is not None
                    and mega_gate_metadata is None
                    and dma is not None
                ):
'''

# 4. The batch size from which `_run_layers` takes the row-sharded prefill
#    (stock: the literal 1024; below it every boundary is a PyNCCL all-reduce
#    of the full [M, hidden] partial as soon as M exceeds the Lamport kernel's
#    192 rows).
OLD_MIN = '''        full_num_tokens = positions.shape[0]
        mega_gate_metadata = self._mega_gate_metadata(input_ids)
        if (
            full_num_tokens >= 1024
            and len(layer_ids) > 0
'''
NEW_MIN = '''        full_num_tokens = positions.shape[0]
        mega_gate_metadata = self._mega_gate_metadata(input_ids)
        # comm15 (opt-in): VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS, default
        # 1024 (the stock threshold).
        from .specialized_decode.ampere.prefill_comm_opt import (
            prefill_row_shard_min_tokens as _c15_row_shard_min_tokens,
        )

        if (
            full_num_tokens >= _c15_row_shard_min_tokens()
            and len(layer_ids) > 0
'''

EDITS = (
    ("setup", OLD_SETUP, NEW_SETUP),
    ("oproj", OLD_OPROJ, NEW_OPROJ),
    ("moe", OLD_MOE, NEW_MOE),
    ("row_shard_min", OLD_MIN, NEW_MIN),
)


def patch_text(text: str) -> str:
    if MARK in text:
        raise SystemExit("model.py already carries comm15 - refusing to patch twice")
    for name, old, new in EDITS:
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"anchor '{name}' found {count} times (want 1) - not patched")
        text = text.replace(old, new)
    return text


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    pkg = pathlib.Path(sys.argv[1])
    here = pathlib.Path(__file__).resolve().parent
    model = pkg / "models/deepseek_v41/nvidia/model.py"
    ampere = pkg / "models/deepseek_v41/nvidia/specialized_decode/ampere"
    if not model.is_file() or not (ampere / "pcie_dma_ring.py").is_file():
        raise SystemExit(f"{pkg} is not the DSV4.1 SM80 vllm package")
    stock = model.read_text(encoding="utf-8")
    patched = patch_text(stock)
    compile(patched, str(model), "exec")  # refuse to write a file that does not parse
    helper = ampere / "prefill_comm_opt.py"
    shutil.copyfile(here / "src/prefill_comm_opt.py", helper)
    py_compile.compile(str(helper), doraise=True)
    model.write_text(patched, encoding="utf-8")
    py_compile.compile(str(model), doraise=True)
    added = len(patched.splitlines()) - len(stock.splitlines())
    print(f"comm15 applied: {model} ({len(EDITS)} edits, +{added} lines), {helper}")


if __name__ == "__main__":
    main()
