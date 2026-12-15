# SPDX-License-Identifier: Apache-2.0
"""Opt-in communication optimizations for the SM80 row-sharded prefill
(rig patch "comm15", 2026-12-14). Everything in here is OFF by default.

The stock row-sharded prefill (`_run_layers_prefill_row_shard`) keeps the mHC
state sharded by rows and moves sublayer inputs/outputs over the Copy-Engine
ring (`pcie_dma_ring.py`). Three things in it cost PCIe time that is not hidden
behind compute:

1. The 2-microbatch MoE (taken at `M >= 4096`) all-reduces both microbatches
   over the ring (reduce-scatter + all-gather, 6 hops) and then keeps only this
   rank's rows: the all-gather half of both all-reduces is thrown away.
2. The all-gather of the MoE input runs to completion on the compute stream
   before the first microbatch starts.
3. The 2-microbatch `o_proj` (which hides half of the attention reduce-scatter
   behind the second half's projection) only applies when `M % W == 0` and
   `S % 16 == 0`; a prefill chunk that shares its step with decode rows has an
   arbitrary `M` and falls back to one exposed reduce-scatter.

This module holds the row bookkeeping and the stream choreography for

* `VLLM_DSV41_PREFILL_MOE_PIPE=1`: shard-aligned microbatches (microbatch k is
  part k of EVERY rank's shard) so that each microbatch needs only a ring
  reduce-scatter (3 hops, half the bytes of the all-reduce), written straight
  into the local shard;
* `VLLM_DSV41_PREFILL_MOE_PIPE=2`: the same, plus the MoE-input all-gather split
  into the same two parts; part 1 travels while microbatch 0 computes. The
  gathered parts are the microbatch inputs, so no row copies are needed;
* `VLLM_DSV41_PREFILL_2MB_OPROJ_ANY=1`: the 2-microbatch `o_proj` for any `M`
  (uneven parts, padded tail), used only where the stock aligned path does not
  apply;
* `VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS=N` (256..1024, default 1024 = the
  stock threshold): batches of N or more rows take the row-sharded prefill.
  Stock sends batches of 193..1023 rows through the general layer path, whose
  boundaries are PyNCCL all-reduces of the full `[M, hidden]` partial;
* `VLLM_DSV41_PREFILL_COMM_TRACE=1`: log which path each distinct batch shape
  takes (once per shape).

None of this quantizes anything. The MoE and `o_proj` are row-wise, so a row
permutation does not change a row's partial sums; the ring reduce-scatter adds
the ranks' partials in the same order as the stock whole-MoE path (owner of a
row = the rank whose shard holds it), and the block-32 int8 all-gather codec
works on 32-element blocks inside a row, so gathering a shard in two row
ranges is bitwise the gather of the whole shard.

Pure host logic: only `torch` tensor indexing, callbacks and stream/event
objects passed in by the caller, so it is unit-tested on CPU with fakes
(`test_prefill_comm_opt.py`).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

logger = logging.getLogger(__name__)

_ON = ("1", "true", "yes", "on", "force")

# Rows per rank that each part must be a multiple of (the stock 2-microbatch
# MoE uses multiples of W * 64 tokens) and the smallest part worth splitting.
ROW_ALIGN = 64
MIN_PART_ROWS = 64


def prefill_moe_pipe_mode() -> int:
    """0 = off (default), 1 = shard-aligned microbatches + reduce-scatter,
    2 = 1 + split MoE-input all-gather overlapped with microbatch 0."""
    raw = os.environ.get("VLLM_DSV41_PREFILL_MOE_PIPE", "0").strip().lower()
    if raw in ("2", "split", "split_ag"):
        return 2
    if raw in ("1", "rs") or raw in _ON:
        return 1
    return 0


def prefill_moe_pipe_min_tokens() -> int:
    """Smallest batch the pipelined MoE takes. Default 4096: exactly where the
    stock 2-microbatch MoE is taken on 4 GPUs (below that, running the MoE
    twice re-reads every expert's weights and costs more than it hides)."""
    raw = os.environ.get("VLLM_DSV41_PREFILL_MOE_PIPE_MIN_TOKENS", "").strip()
    try:
        value = int(raw) if raw else 4096
    except ValueError:
        value = 4096
    return max(1024, value)


def prefill_2mb_oproj_any_enabled() -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_2MB_OPROJ_ANY", "0").strip().lower()
    return raw in _ON


def prefill_comm_trace_enabled() -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_COMM_TRACE", "0").strip().lower()
    return raw in _ON


# Stock threshold of `_run_layers` and the range the knob may move it in. The
# floor keeps the row-sharded path clear of the Lamport kernel's rows (192).
ROW_SHARD_STOCK_MIN_TOKENS = 1024
ROW_SHARD_FLOOR_TOKENS = 256
_row_shard_min_tokens: int | None = None


def prefill_row_shard_min_tokens() -> int:
    """Smallest batch (all rows of one step, decode rows included) that takes
    the row-sharded prefill. Default 1024, the stock threshold; lowering it
    (`VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS`, 256..1024) moves mid-size
    batches from two PyNCCL all-reduces of the full partial per layer to the
    ring reduce-scatter / int8 all-gather path. Read once per process: every
    rank of a TP group must use the same value."""
    global _row_shard_min_tokens
    if _row_shard_min_tokens is None:
        raw = os.environ.get("VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS", "").strip()
        try:
            value = int(raw) if raw else ROW_SHARD_STOCK_MIN_TOKENS
        except ValueError:
            value = ROW_SHARD_STOCK_MIN_TOKENS
        _row_shard_min_tokens = min(
            ROW_SHARD_STOCK_MIN_TOKENS, max(ROW_SHARD_FLOOR_TOKENS, value)
        )
    return _row_shard_min_tokens


@dataclass(frozen=True)
class ShardSplit:
    """Two rank-major parts of a batch of `num_tokens` rows that is sharded by
    rows over `world` ranks (rank `j` owns global rows `[j * S, (j + 1) * S)`,
    the tail padded up to `world * S`).

    Part 0 holds the first `s0` rows of every rank's shard, part 1 the other
    `s1 = S - s0`, each in rank order: row `j * s_k + i` of part `k` is global
    row `j * S + k * s0 + i`. A ring reduce-scatter of part `k` therefore
    leaves rank `r` with exactly its own rows of that part, and a ring
    all-gather of every rank's part-`k` rows produces part `k`. The padded
    rows are the last rows of the last rank's shard, so they are the last
    `pad` rows of part 1.
    """

    num_tokens: int
    world: int
    shard_rows: int
    s0: int
    s1: int

    @property
    def m_pad(self) -> int:
        return self.world * self.shard_rows

    @property
    def pad(self) -> int:
        return self.m_pad - self.num_tokens

    @property
    def m0(self) -> int:
        return self.world * self.s0

    @property
    def m1_pad(self) -> int:
        return self.world * self.s1

    @property
    def m1(self) -> int:
        return self.m1_pad - self.pad


def plan_shard_split(
    num_tokens: int,
    world: int,
    *,
    row_align: int = ROW_ALIGN,
    min_part_rows: int = MIN_PART_ROWS,
) -> ShardSplit | None:
    """The split for a batch, or None when the batch is too small to split."""
    if world < 2 or num_tokens < world or row_align < 1:
        return None
    shard_rows = -(-num_tokens // world)
    s0 = (shard_rows // 2 // row_align) * row_align
    s1 = shard_rows - s0
    pad = world * shard_rows - num_tokens
    if s0 < min_part_rows or s1 < min_part_rows or pad >= s1:
        return None
    return ShardSplit(num_tokens, world, shard_rows, s0, s1)


def plan_moe_pipe(
    num_tokens: int,
    world: int,
    hidden: int,
    *,
    expert_parallel: bool,
    max_chunk_bytes: int | None,
) -> tuple[ShardSplit, bool] | None:
    """`(split, split_ag)` when the pipelined MoE applies to this batch."""
    mode = prefill_moe_pipe_mode()
    if mode == 0 or expert_parallel or world < 3:
        return None
    if num_tokens < prefill_moe_pipe_min_tokens():
        return None
    split = plan_shard_split(num_tokens, world)
    if split is None or not _ring_sizes_ok(split, hidden, max_chunk_bytes):
        return None
    return split, mode >= 2


def plan_oproj_any(
    num_tokens: int,
    world: int,
    hidden: int,
    *,
    stock_applies: bool,
    max_chunk_bytes: int | None,
) -> ShardSplit | None:
    """The split for the any-`M` 2-microbatch `o_proj`, only where the stock
    aligned path is not taken."""
    if stock_applies or not prefill_2mb_oproj_any_enabled() or world < 2:
        return None
    if num_tokens < 1024:
        return None
    # o_proj has no per-expert weights to re-read, so a finer alignment is
    # enough here (the stock path asks for S % 16 == 0).
    split = plan_shard_split(num_tokens, world, row_align=16)
    if split is None or not _ring_sizes_ok(split, hidden, max_chunk_bytes):
        return None
    return split


def _ring_sizes_ok(split: ShardSplit, hidden: int, max_chunk_bytes: int | None) -> bool:
    """The ring's own size rules for the parts (see `PcieDmaRing.supports_*`):
    BF16 chunks of whole 16-byte vectors, int8 blocks of 32 values, and each
    hop's chunk within the slab slot."""
    for rows in (split.s0, split.s1):
        elems = rows * hidden
        if elems % 32 != 0:
            return False
        if max_chunk_bytes is not None and elems * 2 > max_chunk_bytes:
            return False
    return True


def int8_packed_bytes(rows: int, hidden: int) -> int:
    """Bytes of the block-32 int8 codec for `rows` rows: one byte a value
    plus an FP16 scale per 32 values."""
    elems = rows * hidden
    return elems + (elems // 32) * 2


def split_row_index(
    split: ShardSplit, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Global row ids of part 0 and of part 1 (without its padded tail)."""
    base = torch.arange(split.world, device=device).unsqueeze(1) * split.shard_rows
    idx0 = (base + torch.arange(split.s0, device=device)).reshape(-1)
    idx1 = (base + split.s0 + torch.arange(split.s1, device=device)).reshape(-1)
    return idx0, idx1[: split.m1]


def split_ids(
    split: ShardSplit, input_ids: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """A per-row tensor (the token ids) permuted into the two parts. The
    caller computes this once per batch, not once per layer."""
    if input_ids is None:
        return None, None
    idx0, idx1 = split_row_index(split, input_ids.device)
    return input_ids.index_select(0, idx0), input_ids.index_select(0, idx1)


_TRACED: set[tuple] = set()


def trace_path(**fields: Any) -> None:
    """Log a path decision once per distinct value set (at most 256)."""
    if not prefill_comm_trace_enabled():
        return
    key = tuple(sorted(fields.items()))
    if key in _TRACED or len(_TRACED) >= 256:
        return
    _TRACED.add(key)
    logger.info(
        "DSV4.1 prefill comm15 path: %s",
        " ".join(f"{k}={v}" for k, v in sorted(fields.items())),
    )


def run_moe_pipe(
    *,
    split: ShardSplit,
    split_ag: bool,
    ffn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    x_ffn_loc: torch.Tensor,
    x_ffn_full: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    full_buf: torch.Tensor,
    shard_buf: torch.Tensor,
    ag_part: Callable[[torch.Tensor, torch.Tensor, int, Any], None],
    rs_part: Callable[[torch.Tensor, torch.Tensor, Any], None],
    def_stream: Any,
    comm_stream: Any,
    events: Sequence[Any],
    part_ids: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
) -> None:
    """The MoE of one row-sharded prefill layer in two shard-aligned
    microbatches, each reduce-scattered into `shard_buf` on `comm_stream`.

    `part_ids` is `split_ids(split, input_ids)` when the caller has it (the
    ids do not change from layer to layer); otherwise it is formed here.

    `ffn(x, ids)` returns this rank's unreduced partial output for rows `x`
    (row-wise). `ag_part(shard_rows, out_rows, part, stream)` all-gathers one
    part of this rank's rows; `rs_part(inp, out, stream)` reduce-scatters
    `inp` (`world` equal chunks, chunk `j` owned by rank `j`) into `out`.
    Both enqueue on `stream` and return immediately.

    `x_ffn_loc` is this rank's `[S, H]` MoE input. With `split_ag` it is
    gathered here in two parts into `full_buf` (`x_ffn_full` is ignored);
    otherwise `x_ffn_full` must hold the gathered `[world * S, H]` rows.

    On return the compute stream has waited for both reduce-scatters, so
    `shard_buf` holds the reduced MoE output of this rank's rows (zeros in
    the padded rows) and every buffer handed in may be reused.
    """
    world, shard_rows, s0 = split.world, split.shard_rows, split.s0
    m0, m1_pad, m1, pad = split.m0, split.m1_pad, split.m1, split.pad
    hidden = shard_buf.shape[1]
    ev_h0_ready, ev_h0_done, ev_h1_ready, ev_h1_done = events[:4]
    ev_ag_ready, ev_ag_done = events[4:6]

    ids0, ids1 = part_ids if part_ids is not None else split_ids(split, input_ids)

    if split_ag:
        x_loc = x_ffn_loc if x_ffn_loc.is_contiguous() else x_ffn_loc.contiguous()
        buf0 = full_buf[:m0]
        buf1 = full_buf[m0 : m0 + m1_pad]
        # Part 0 on the compute stream (half the exposed bytes of the whole
        # gather), part 1 on the comm stream behind microbatch 0.
        ag_part(x_loc[:s0], buf0, 0, def_stream)
        ev_ag_ready.record(def_stream)
        comm_stream.wait_event(ev_ag_ready)
        ag_part(x_loc[s0:], buf1, 1, comm_stream)
        ev_ag_done.record(comm_stream)
        x0 = buf0
    else:
        assert x_ffn_full is not None
        x_view = x_ffn_full[: world * shard_rows].view(world, shard_rows, hidden)
        x0 = x_view[:, :s0].reshape(m0, hidden)

    h0 = ffn(x0, ids0)
    ev_h0_ready.record(def_stream)
    comm_stream.wait_event(ev_h0_ready)
    rs_part(h0, shard_buf[:s0], comm_stream)
    ev_h0_done.record(comm_stream)

    if split_ag:
        def_stream.wait_event(ev_ag_done)
        x1 = buf1[:m1]
    else:
        x1 = x_view[:, s0:].reshape(m1_pad, hidden)[:m1]
    h1 = ffn(x1, ids1)
    del x0, x1
    if pad > 0 or not h1.is_contiguous():
        # The reduce-scatter wants `world` equal chunks: pad the tail with
        # zeros. `full_buf` is free again (both microbatches have read it).
        h1_in = full_buf[:m1_pad]
        h1_in[:m1].copy_(h1)
        if pad > 0:
            h1_in[m1:].zero_()
    else:
        h1_in = h1
    ev_h1_ready.record(def_stream)
    comm_stream.wait_event(ev_h1_ready)
    rs_part(h1_in, shard_buf[s0:], comm_stream)
    ev_h1_done.record(comm_stream)

    def_stream.wait_event(ev_h0_done)
    def_stream.wait_event(ev_h1_done)
    # h0 / h1 / x_ffn_loc were read on the comm stream: they are released
    # only now that the compute stream is ordered behind those reads.
    del h0, h1, h1_in


def run_oproj_2mb(
    *,
    split: ShardSplit,
    attn_out: torch.Tensor,
    o_proj: Callable[[torch.Tensor, torch.Tensor], None],
    full_buf: torch.Tensor,
    shard_buf: torch.Tensor,
    rs_part: Callable[[torch.Tensor, torch.Tensor, Any], None],
    def_stream: Any,
    comm_stream: Any,
    events: Sequence[Any],
    row_index: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """The attention output projection of one row-sharded prefill layer in two
    shard-aligned microbatches for any batch size: part 0's reduce-scatter
    runs on `comm_stream` while part 1 is projected.

    `row_index` is `split_row_index(split, device)` when the caller has it.

    `o_proj(rows, out)` writes this rank's unreduced projection of `rows`
    into `out` (row-wise). On return `shard_buf` holds the reduced projection
    of this rank's rows (zeros in the padded rows).
    """
    s0 = split.s0
    m0, m1_pad, m1, pad = split.m0, split.m1_pad, split.m1, split.pad
    ev_h0_ready, ev_h0_done, ev_h1_ready, ev_h1_done = events[:4]
    idx0, idx1 = (
        row_index if row_index is not None else split_row_index(split, attn_out.device)
    )
    y0 = full_buf[:m0]
    y1 = full_buf[m0 : m0 + m1_pad]

    a0 = attn_out.index_select(0, idx0)
    o_proj(a0, y0)
    del a0
    ev_h0_ready.record(def_stream)
    comm_stream.wait_event(ev_h0_ready)
    rs_part(y0, shard_buf[:s0], comm_stream)
    ev_h0_done.record(comm_stream)

    a1 = attn_out.index_select(0, idx1)
    o_proj(a1, y1[:m1])
    del a1
    if pad > 0:
        y1[m1:].zero_()
    ev_h1_ready.record(def_stream)
    comm_stream.wait_event(ev_h1_ready)
    rs_part(y1, shard_buf[s0:], comm_stream)
    ev_h1_done.record(comm_stream)

    def_stream.wait_event(ev_h0_done)
    def_stream.wait_event(ev_h1_done)
