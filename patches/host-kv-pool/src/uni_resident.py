# SPDX-License-Identifier: Apache-2.0
"""uni1 (2026-12-15): resident-first region for the DSV41 host KV pool.

`VLLM_DSV41_UNI_RESIDENT_TOKENS=N` (with `VLLM_DSV41_HOST_KV_OFFLOAD=1`) adds a
region of N tokens of compressed KV to every source layer's `gpu_slab`.  A
CPU-side allocator (identical decisions on every TP rank, because every rank
sees the same scheduler output) maps GPU Indexer block ids to blocks of that
region:

  * every block a request appends is made resident before the step that
    writes it, so the store is a pure GPU store (no host write in the kernel);
  * a block is copied to the shared host pool once (write-behind) when it is
    complete or when its request ends, by the rank `block % world`;
  * only blocks with a finished host copy are evicted, so a block is always
    valid on the GPU or in the host pool;
  * a cached prefix that is no longer resident is copied back (host -> GPU) at
    admission.

Reads: when every request of a batch is fully resident, prefill uses the stock
translate kernel with one extra table lookup (`res_of_block`) and reads the
slab directly.  Decode keeps `hisparse_resolve_residency`, whose per-request
page table (`resident_bt`) is written from the same allocator state.
"""

from __future__ import annotations

import os
import sys
import time
from collections import OrderedDict

import numpy as np


def uni_resident_tokens() -> int:
    raw = os.environ.get("VLLM_DSV41_UNI_RESIDENT_TOKENS", "")
    try:
        return max(0, int(raw)) if raw.strip() else 0
    except ValueError:
        return 0


class _Req:
    __slots__ = ("blocks", "page_of", "nres", "flushed", "synced", "full_dirty")

    def __init__(self) -> None:
        self.blocks: list[int] = []
        self.page_of: dict[int, int] = {}
        self.nres = 0  # blocks of this request that are resident (null blocks count)
        self.flushed = 0  # pages below this index were handled by the write-behind
        self.synced = 0  # entries of the GPU row that are up to date
        self.full_dirty = True


class UniAllocator:
    """CPU-side bookkeeping of the resident region.  No torch, no GPU."""

    def __init__(
        self,
        num_blocks: int,
        num_slots: int,
        slot_base: int,
        block_tokens: int,
        margin_tokens: int = 64,
        replay_window: int = 128,
        promote_idle_s: float = 0.0,
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.num_slots = int(num_slots)
        self.base = int(slot_base)
        self.block_tokens = int(block_tokens)
        self.margin = int(margin_tokens)
        self.replay_window = int(replay_window)
        self.slot_of = np.zeros(self.num_blocks, dtype=np.int32)
        self.blk_of = np.full(self.num_slots, -1, dtype=np.int64)
        self.ref = np.zeros(self.num_blocks, dtype=np.int32)
        self.dirty = np.zeros(self.num_blocks, dtype=np.bool_)
        # hostok[b]: the host pool holds (or, once the queued flush has run,
        # will hold) the complete rows of the block's current content.
        self.hostok = np.zeros(self.num_blocks, dtype=np.bool_)
        # gen[b]: counts every change of the block's rows (new content, rewrite,
        # copy-on-write target, tier load); used by the verify mode only.
        self.gen = np.zeros(self.num_blocks, dtype=np.int64)
        # Commit index at which the last copy of the block (to or from the
        # host) was issued; the block may be evicted in a later commit only.
        self.hold = np.full(self.num_blocks, -1, dtype=np.int64)
        self.free: list[int] = list(range(self.num_slots - 1, -1, -1))
        self.lru: OrderedDict[int, None] = OrderedDict()
        self.reqs: dict[int, _Req] = {}
        self.step = 0
        # Promotion policy: a prefix hit may take the slot of an unreferenced
        # block only when that block has been idle for promote_idle_s seconds
        # of the scheduler clock (tick()).  Without a clock there is no limit.
        self.promote_idle = float(promote_idle_s)
        self.now: float | None = None
        self.idle_at = np.zeros(self.num_blocks, dtype=np.float64)
        # Copies to issue at the next commit, in this order:
        # ("F", slab block, host block) = slab -> host pool (rank block % world),
        # ("P", host block, slab block) = host pool -> slab (every rank),
        # ("C", slab block, slab block) = copy inside the slab (every rank),
        # ("H", host block, slab block) = as "P", for a copy-on-write page.
        self.ops: list[tuple[str, int, int]] = []
        self.tbl: dict[int, int] = {}
        self.rows_dirty: set[int] = set()
        self.stat = {
            "new": 0, "hit_res": 0, "promoted": 0, "hit_host": 0, "evicted": 0,
            "demoted": 0, "flushed": 0, "same_step": 0, "fast": 0, "mixed": 0,
            "young": 0, "cow": 0, "loaded": 0,
        }

    def tick(self, now) -> None:
        """Scheduler clock (seconds, the same value on every rank)."""
        if now is not None:
            now = float(now)
            if self.now is None or now > self.now:
                self.now = now

    # ---- events (called before the commit of the step that uses them) ----
    def set_copies(self, copies) -> None:
        """Copy-on-write pages of this step (sub-block prefix hits): the
        scheduler gave a request the private page dst for the hit that ends
        inside the cached page src.  dst gets a slot and the rows of src now,
        in the step in which the worker copies the Indexer page; the request
        then finds dst resident (also when it is sent in a later step)."""
        if not copies:
            return
        nb = self.num_blocks
        for src, dst in copies:
            src, dst = int(src), int(dst)
            if not 0 < dst < nb:
                continue
            if self.slot_of[dst]:
                self.lru.pop(dst, None)  # slot of the page's previous owner
            else:
                pinned = 0 < src < nb and self.slot_of[src] and self.ref[src] == 0 and src in self.lru
                if pinned:
                    del self.lru[src]
                idx = self._alloc(must=True)
                if pinned:
                    self.lru[src] = None
                self.slot_of[dst] = self.base + idx
                self.blk_of[idx] = dst
                self.tbl[dst] = self.base + idx
            if 0 < src < nb:
                if self.slot_of[src]:
                    self.ops.append(("C", int(self.slot_of[src]), int(self.slot_of[dst])))
                else:
                    self.ops.append(("H", src, int(self.slot_of[dst])))
            self.dirty[dst] = True
            self.hostok[dst] = False
            self.gen[dst] += 1
            self.hold[dst] = self.step
            self.stat["cow"] += 1

    def on_load(self, blocks, resident: bool = False) -> list[int]:
        """Blocks whose content was replaced by a KV tier load.  The block
        loses the slot and the links of its previous life.  With `resident`
        it gets a slot right away when one is free or idle (the worker then
        copies the rows tier -> slab and the write-behind copies them to the
        host pool at the next commit); the returned list holds that slot per
        block, or 0: the worker then writes the rows to the host pool and the
        request that owns the block finds a host-only page."""
        nb = self.num_blocks
        out: list[int] = []
        for b in blocks:
            b = int(b)
            out.append(0)
            if not 0 < b < nb:
                continue
            if self.ref[b] > 0:
                had_slot = bool(self.slot_of[b])
                for s, rq in self.reqs.items():
                    page = rq.page_of.pop(b, None)
                    if page is None:
                        continue
                    rq.blocks[page] = 0
                    if not had_slot:
                        rq.nres += 1
                    rq.full_dirty = True
                    self.rows_dirty.add(s)
                self.ref[b] = 0
            if self.slot_of[b]:
                idx = int(self.slot_of[b]) - self.base
                self.slot_of[b] = 0
                self.blk_of[idx] = -1
                self.tbl[b] = 0
                self.lru.pop(b, None)
                self.free.append(idx)
            if self.ops:
                # a flush of the old content that is still queued must not run
                self.ops = [
                    op for op in self.ops
                    if not ((op[0] == "F" and op[2] == b) or (op[0] in ("P", "H") and op[1] == b))
                ]
            self.dirty[b] = False
            self.hold[b] = self.step
            self.hostok[b] = True  # written by every rank now, or by the flush queued below
            self.gen[b] += 1
            self.stat["loaded"] += 1
            if resident:
                idx = self._alloc(must=False)
                if idx >= 0:
                    self.slot_of[b] = self.base + idx
                    self.blk_of[idx] = b
                    self.tbl[b] = self.base + idx
                    self._queue_flush(b)  # slab -> host pool at the next commit
                    self.lru[b] = None
                    self.lru.move_to_end(b)
                    if self.now is not None:
                        self.idle_at[b] = self.now
                    out[-1] = self.base + idx
        return out

    def on_add(self, s: int, block_ids, num_computed_tokens: int, replay_start=None) -> None:
        if s in self.reqs:
            self.on_remove(s)
        rq = _Req()
        self.reqs[s] = rq
        t = self.block_tokens
        nct = max(0, int(num_computed_tokens))
        # A prefix hit of H tokens ends on a block boundary.  With the SWA
        # bounded replay the scheduler rewinds the computed count to
        # replay_start = H - window (Request.replay_start); the replayed tokens
        # keep their cached compressed KV, so their blocks are hits as well.
        # replay_start == 0 with a computed count > 0 is a hit whose window was
        # loaded (nothing rewound).  Without replay_start (tests): the window
        # is shorter than a block and ceil() gives the same count.
        end = nct
        if replay_start is not None and nct > 0 and int(replay_start) == nct:
            end = nct + self.replay_window
        hit = min(len(block_ids), -(-end // t))
        rq.flushed = hit
        first_rw = nct // t  # blocks from here on may be written again (replay, last token)
        # Pin the pages that are resident before any slot is taken: a promotion
        # of this request must not evict one of its own unreferenced pages.
        nb = self.num_blocks
        for b in block_ids:
            b = int(b)
            if 0 < b < nb and self.slot_of[b] and self.ref[b] == 0:
                self.lru.pop(b, None)
        for i, b in enumerate(block_ids):
            self._attach(rq, int(b), i < hit, first_rw <= i < hit)
        self.rows_dirty.add(s)

    def on_append(self, s: int, block_ids) -> None:
        rq = self.reqs.get(s)
        if rq is None:
            rq = _Req()
            self.reqs[s] = rq
        for b in block_ids:
            self._attach(rq, int(b), False)
        self.rows_dirty.add(s)

    def on_remove(self, s: int) -> None:
        rq = self.reqs.pop(s, None)
        self.rows_dirty.discard(s)
        if rq is None:
            return
        nb = self.num_blocks
        for b in rq.blocks:
            if b <= 0 or b >= nb:
                continue
            if self.dirty[b] and self.slot_of[b]:
                self._queue_flush(b)
            self.ref[b] -= 1
            if self.ref[b] <= 0:
                self.ref[b] = 0
                if self.slot_of[b]:
                    self.lru[b] = None
                    self.lru.move_to_end(b)
                    if self.now is not None:
                        self.idle_at[b] = self.now

    # ---- internals ----
    def host_visible(self, b: int, rank: int, tp_size: int) -> bool:
        """Between a commit and the next one: may rank `rank` read the rows of
        block b from the host pool now?  The copy must be complete, and its
        last flush must be ordered before this rank's stream position: issued
        at an earlier commit (a forward with its collectives lies in between),
        or at the commit just done by this rank itself (flushes run on rank
        b % tp_size)."""
        if not self.hostok[b] or self.dirty[b]:
            return False
        h = int(self.hold[b])
        return h <= self.step - 2 or (h == self.step - 1 and b % tp_size == rank)

    def _queue_flush(self, b: int) -> None:
        self.ops.append(("F", int(self.slot_of[b]), b))
        self.dirty[b] = False
        self.hostok[b] = True
        self.hold[b] = self.step
        self.stat["flushed"] += 1

    def _attach(self, rq: _Req, b: int, is_hit: bool, rewrite: bool = False) -> None:
        page = len(rq.blocks)
        rq.blocks.append(b)
        if b <= 0 or b >= self.num_blocks:
            rq.nres += 1
            return
        rq.page_of[b] = page
        self.ref[b] += 1
        if self.slot_of[b]:
            if self.ref[b] == 1:
                self.lru.pop(b, None)
            if is_hit:
                self.stat["hit_res"] += 1
                if rewrite:
                    self.dirty[b] = True
                    self.gen[b] += 1
            else:
                self.dirty[b] = True
                self.hostok[b] = False
                self.gen[b] += 1
                self.stat["new"] += 1
            rq.nres += 1
            return
        idx = self._alloc(must=not is_hit)
        if idx < 0:
            self.stat["hit_host"] += 1
            return
        self.slot_of[b] = self.base + idx
        self.blk_of[idx] = b
        self.tbl[b] = self.base + idx
        if self.ref[b] > 1:
            # other live requests hold this block as a host-only page
            for s2, r2 in self.reqs.items():
                if r2 is not rq and b in r2.page_of:
                    r2.nres += 1
                    r2.full_dirty = True
                    self.rows_dirty.add(s2)
        if is_hit:
            self.ops.append(("P", b, self.base + idx))
            self.dirty[b] = bool(rewrite)
            if rewrite:
                self.gen[b] += 1
            self.hold[b] = self.step
            self.stat["promoted"] += 1
        else:
            self.dirty[b] = True
            self.hostok[b] = False
            self.gen[b] += 1
            self.stat["new"] += 1
        rq.nres += 1

    def _alloc(self, must: bool) -> int:
        if self.free:
            return self.free.pop()
        victim = -1
        for n, b in enumerate(self.lru):
            if self.hold[b] < self.step:
                victim = b
                break
            if n >= 256:
                break
        if (
            victim >= 0
            and not must
            and self.now is not None
            and self.now - self.idle_at[victim] < self.promote_idle
        ):
            # The oldest unreferenced block is still warm: its request is likely
            # to come back, and moving whole contexts in and out costs more than
            # reading this hit from the host pool.
            self.stat["young"] += 1
            return -1
        if victim >= 0:
            del self.lru[victim]
            return self._evict(victim)
        if not must:
            return -1
        victim = self._pick_live(self.step)
        if victim < 0:
            victim = self._pick_live(self.step + 1)
            if victim >= 0:
                self.stat["same_step"] += 1
        if victim < 0 and self.lru:
            # Every unreferenced block was copied in this very commit.
            victim = next(iter(self.lru))
            del self.lru[victim]
            self.stat["same_step"] += 1
            return self._evict(victim)
        if victim < 0:
            raise RuntimeError(
                "DSV41 uni: resident region exhausted (no block with a host copy); "
                f"slots={self.num_slots} live_reqs={len(self.reqs)}"
            )
        return self._evict(victim)

    def _pick_live(self, limit: int) -> int:
        """Oldest clean page of the request that holds most resident pages."""
        for rq in sorted(self.reqs.values(), key=lambda r: -r.nres):
            if rq.nres <= 0:
                break
            for b in rq.blocks:
                if b <= 0 or b >= self.num_blocks:
                    continue
                if self.slot_of[b] and not self.dirty[b] and self.hold[b] < limit:
                    return b
        return -1

    def _evict(self, b: int) -> int:
        idx = int(self.slot_of[b]) - self.base
        self.slot_of[b] = 0
        self.blk_of[idx] = -1
        self.tbl[b] = 0
        if self.ref[b] > 0:
            self.stat["demoted"] += 1
            for s, rq in self.reqs.items():
                if b in rq.page_of:
                    rq.nres -= 1
                    rq.full_dirty = True
                    self.rows_dirty.add(s)
        else:
            self.stat["evicted"] += 1
        return idx

    # ---- per step ----
    def commit(self, nct, batch):
        """Close the event phase of one step.

        nct: per-state-index computed-token counts (upper bounds), or None.
        batch: state indices of the requests of this step.
        Returns (ops, table updates, row updates, fast).
        """
        nb = self.num_blocks
        t = self.block_tokens
        if nct is not None:
            for s, rq in self.reqs.items():
                complete = min((int(nct[s]) - self.margin) // t, len(rq.blocks) - 1)
                while rq.flushed < complete:
                    b = rq.blocks[rq.flushed]
                    if 0 < b < nb and self.dirty[b] and self.slot_of[b]:
                        self._queue_flush(b)
                    rq.flushed += 1
        rows = []
        for s in self.rows_dirty:
            rq = self.reqs.get(s)
            if rq is None:
                continue
            start = 0 if rq.full_dirty else rq.synced
            n = len(rq.blocks)
            if n > start:
                blk = np.asarray(rq.blocks[start:], dtype=np.int64)
                ok = (blk > 0) & (blk < nb)
                row = np.where(ok, self.slot_of[np.where(ok, blk, 0)], 0).astype(np.int32)
                rows.append((s, start, row))
            rq.synced = n
            rq.full_dirty = False
        self.rows_dirty.clear()
        fast = True
        for s in batch:
            rq = self.reqs.get(int(s))
            if rq is not None and rq.nres != len(rq.blocks):
                fast = False
                break
        self.stat["fast" if fast else "mixed"] += 1
        out = (self.ops, self.tbl, rows, fast)
        self.ops, self.tbl = [], {}
        self.step += 1
        return out

    def resident_blocks(self) -> int:
        return self.num_slots - len(self.free)

    def all_full(self) -> bool:
        """True while every live request has all its pages in the resident region."""
        for rq in self.reqs.values():
            if rq.nres != len(rq.blocks):
                return False
        return True


def _runs(pairs):
    """Merge (a, b) pairs into (a, b, n) runs where both sides are consecutive."""
    out = []
    for a, b in sorted(pairs):
        if out and out[-1][0] + out[-1][2] == a and out[-1][1] + out[-1][2] == b:
            out[-1][2] += 1
        else:
            out.append([a, b, 1])
    return out


# --------------------------------------------------------------------------
# GPU side
# --------------------------------------------------------------------------
try:  # the allocator above stays importable without torch/triton (unit tests)
    import torch

    from vllm.triton_utils import tl, triton
except Exception:  # pragma: no cover
    torch = None
    tl = triton = None

if triton is not None:

    @triton.jit
    def _uni_topk_kernel(
        global_topk_indices_ptr,
        global_topk_indices_stride: tl.constexpr,
        topk_lens_ptr,
        topk_indices_ptr,
        topk_indices_stride: tl.constexpr,
        topk: tl.constexpr,
        token_to_req_indices_ptr,
        block_table_ptr,
        block_table_stride: tl.constexpr,
        block_size: tl.constexpr,
        is_valid_token_ptr,
        res_of_block_ptr,
        TRITON_BLOCK_SIZE: tl.constexpr,
    ):
        """`_compute_global_topk_indices_and_lens_kernel` with one more lookup:
        Indexer block id -> block of the resident region of the slab."""
        token_idx = tl.program_id(0)
        is_valid_token = tl.load(is_valid_token_ptr + token_idx)
        req_idx = tl.load(token_to_req_indices_ptr + token_idx)

        count = tl.zeros((), dtype=tl.int32)
        for i in range(0, topk, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            mask = offset < topk

            local_idx = tl.load(
                topk_indices_ptr + token_idx * topk_indices_stride + offset,
                mask=mask,
                other=-1,
            )
            is_valid = local_idx >= 0

            block_indices = local_idx // block_size
            block_numbers = tl.load(
                block_table_ptr + req_idx * block_table_stride + block_indices,
                mask=mask & is_valid,
                other=0,
            )
            res_numbers = tl.load(
                res_of_block_ptr + block_numbers,
                mask=mask & is_valid,
                other=0,
            )
            block_offsets = local_idx % block_size

            slot_ids = res_numbers * block_size + block_offsets
            slot_ids = tl.where(is_valid, slot_ids, -1)
            tl.store(
                global_topk_indices_ptr + token_idx * global_topk_indices_stride + offset,
                slot_ids,
                mask=mask,
            )
            count += tl.sum(is_valid.to(tl.int32), axis=0)

        tl.store(topk_lens_ptr + token_idx, tl.where(is_valid_token, count, 0))


def compute_global_topk_uni(
    topk_indices,
    token_to_req_indices,
    block_table,
    block_size: int,
    is_valid_token,
    res_of_block,
):
    """Stock translate, but the result indexes the resident region of the slab."""
    num_tokens = topk_indices.shape[0]
    global_topk_indices = torch.empty_like(topk_indices)
    topk_lens = torch.empty(num_tokens, dtype=torch.int32, device=topk_indices.device)
    _uni_topk_kernel[(num_tokens,)](
        global_topk_indices,
        global_topk_indices.stride(0),
        topk_lens,
        topk_indices,
        topk_indices.stride(0),
        topk_indices.shape[-1],
        token_to_req_indices,
        block_table,
        block_table.stride(0),
        block_size,
        is_valid_token,
        res_of_block,
        TRITON_BLOCK_SIZE=1024,
    )
    return global_topk_indices, topk_lens


def _variant_capture() -> bool:
    """True while the CUDA graph manager warms up or captures a graph of the
    second (resolve-path) set; see cudagraph_utils.UNI_VARIANT_CAPTURE."""
    m = sys.modules.get("vllm.v1.worker.gpu.cudagraph_utils")
    return m is not None and bool(getattr(m, "UNI_VARIANT_CAPTURE", False))


class UniResidentMixin:
    """Mixed into `DSV41HostKVOffloadManager`."""

    uni: UniAllocator | None = None
    uni_fast = False
    _uni_decode_mode = "resolve"

    @property
    def uni_decode_stock(self) -> bool:
        """Decode read path of this step: True = resident translate (as cheap as
        the stock GPU path), False = residency resolve kernel + hot buffer.
        Mode "auto": the CUDA graphs are captured with the resident translate;
        a step with a request that is not fully resident (uni_need_eager) takes
        the resolve path, from the second graph set
        (VLLM_DSV41_UNI_VARIANT_GRAPHS) or without a graph."""
        m = self._uni_decode_mode
        if m == "auto":
            if _variant_capture():
                return False
            return bool(self.uni_fast) or torch.cuda.is_current_stream_capturing()
        return m == "stock"

    def uni_need_eager(self) -> bool:
        if self.uni is None or self._uni_decode_mode != "auto":
            return False
        if self.uni.all_full():
            return False
        self._uni_acc["eager"] += 1
        return True

    def _uni_init(self, host_num_blocks: int, block_tokens: int, num_slots: int, res_base: int) -> None:
        self.uni = None
        self.uni_fast = False
        self._uni_decode_mode = "resolve"
        self._uni_prev_idx = None
        if num_slots <= 0:
            return
        replay_window = int(os.environ.get("VLLM_DSV41_UNI_REPLAY_WINDOW", "128") or 128)
        min_slots = int(os.environ.get("VLLM_DSV41_UNI_MIN_SLOTS", "") or (4 * self.max_num_reqs + 64))
        if num_slots < min_slots:
            raise ValueError(
                f"DSV41 uni: VLLM_DSV41_UNI_RESIDENT_TOKENS gives {num_slots} blocks; need at least {min_slots}"
            )
        self.uni = UniAllocator(
            host_num_blocks, num_slots, res_base, block_tokens,
            margin_tokens=int(os.environ.get("VLLM_DSV41_UNI_MARGIN_TOKENS", "64") or 64),
            replay_window=replay_window,
            promote_idle_s=float(os.environ.get("VLLM_DSV41_UNI_PROMOTE_IDLE_S", "15") or 0),
        )
        self._uni_block_tokens = block_tokens
        self._uni_group = -1
        self.res_of_block = torch.zeros(
            (host_num_blocks,), dtype=torch.int32, device=self.device
        )
        shared = None
        for st in self.layers.values():
            if shared is None:
                shared = st.resident_bt
            else:
                st.resident_bt = shared
        self._uni_rows = shared
        mode = os.environ.get("VLLM_DSV41_UNI_DECODE", "auto") or "auto"
        if mode not in ("auto", "stock", "resolve"):
            raise ValueError(f"DSV41 uni: VLLM_DSV41_UNI_DECODE={mode!r} (auto|stock|resolve)")
        self._uni_decode_mode = mode
        self._uni_skip_prep = os.environ.get("VLLM_DSV41_UNI_SKIP_PREP", "1") == "1"
        self._uni_tier_load_resident = os.environ.get("VLLM_DSV41_UNI_TIER_LOAD_RESIDENT", "1") == "1"
        self._uni_acc = {
            "host_rows": 0, "slab_rows": 0, "hybrid": 0, "copy_ms": 0.0, "prep_skip": 0, "eager": 0,
            "tier_st": 0, "tier_st_host": 0, "tier_skip": 0, "tier_ld": 0, "tier_ld_host": 0, "tier_ms": 0.0,
            "vfy_ok": 0, "vfy_part": 0, "vfy_xrank": 0, "vfy_bad": 0, "vfy_drop": 0, "vfy_rows": 0,
        }
        # Verify mode (VLLM_DSV41_UNI_VERIFY=1, tests only): every tier row written or read by
        # this rank is compared byte by byte with the block's rows in the host pool, once the
        # flush of the block is complete and ordered for this rank.
        self._uni_verify = os.environ.get("VLLM_DSV41_UNI_VERIFY", "0") == "1"
        self._uni_vq: list[tuple[int, int, int, int, int, float, int]] = []
        self._uni_vlog = 0

    # ---- read-path helpers used by ampere/attention.py ----
    _uni_fast_idx = None

    def uni_topk(self, topk_indices, token_to_req_indices, block_table, block_size, is_valid_token):
        """Prefill translate.  Fully resident batch: indices into the slab
        (remembered, so resolve_and_fetch_prefill() returns the slab as the
        cache).  Otherwise the stock host-row translate."""
        if self.uni is not None and self.uni_fast:
            out = compute_global_topk_uni(
                topk_indices, token_to_req_indices, block_table, block_size,
                is_valid_token, self.res_of_block,
            )
            self._uni_fast_idx = out[0]
            return out
        self._uni_fast_idx = None
        from vllm.models.deepseek_v41.common.ops import (
            compute_global_topk_indices_and_lens,
        )

        return compute_global_topk_indices_and_lens(
            topk_indices, token_to_req_indices, block_table, block_size, is_valid_token
        )

    def uni_topk_resident(self, topk_indices, token_to_req_indices, block_table, block_size, is_valid_token):
        return compute_global_topk_uni(
            topk_indices, token_to_req_indices, block_table, block_size,
            is_valid_token, self.res_of_block,
        )

    # ---- hooks from the model runner ----
    def _uni_group_of(self, block_sizes) -> int:
        g = self._uni_group
        if g < 0:
            cand = [i for i, b in enumerate(block_sizes) if int(b) == self._uni_block_tokens]
            if not cand:
                raise RuntimeError(
                    f"DSV41 uni: no KV group with block size {self._uni_block_tokens} in {list(block_sizes)}"
                )
            g = self._uni_group = cand[-1]
        return g

    def uni_on_add(self, req_index: int, block_ids, block_sizes, num_computed_tokens: int, replay_start=None) -> None:
        self.uni.on_add(
            int(req_index), block_ids[self._uni_group_of(block_sizes)], num_computed_tokens, replay_start
        )

    def uni_on_append(self, req_index: int, block_ids, block_sizes) -> None:
        ids = block_ids[self._uni_group_of(block_sizes)]
        if ids:
            self.uni.on_append(int(req_index), ids)

    def uni_on_remove(self, req_index: int) -> None:
        self.uni.on_remove(int(req_index))

    def uni_tick(self, now, copies=None) -> None:
        self.uni.tick(now)
        if copies:
            self.uni.set_copies(copies)

    # ---- KV offload tier: the rows of a block travel with its Indexer page ----
    def uni_tier_tensors(self):
        """Host pool as one int8 tensor per source layer, [blocks, bytes of the
        rows of one block]; the tier treats them like KV cache tensors."""
        out = []
        for st in self.layers.values():
            hc = st.host_cache
            spb = st.spec.states_per_block
            page = spb * int(hc.shape[1])
            nb = int(hc.shape[0]) // spb
            assert hc.dtype == torch.uint8 and hc.is_contiguous()
            out.append(
                torch.tensor([], dtype=torch.int8).set_(
                    hc.untyped_storage(), hc.storage_offset(), (nb, page), (page, 1)
                )
            )
        return out

    def uni_verify_note(self, layer_i: int, blocks, addrs) -> None:
        """Verify mode: the rows of `blocks` (source layer number layer_i) were
        copied to or from the tier rows at `addrs` in this step."""
        u = self.uni
        for b, a in zip(blocks, addrs):
            b = int(b)
            self._uni_vq.append((b, int(u.gen[b]), layer_i, int(a), u.step, time.monotonic(), 0))

    def _uni_verify_run(self) -> None:
        """After a commit: compare tier rows noted two or more commits ago with
        the host pool, on the CPU.  The copy to or from the tier row has run by
        then (a forward has synchronised this rank's stream since).  The flush
        of the block must have been issued two commits ago as well, whichever
        rank ran it (host_visible()'s own-rank case orders GPU reads only).
        Entries older than 10 s are dropped: across an idle gap the tier row
        may have been given to another block (cache reset in tests).
        The CPU can be more than one step ahead of the GPUs (asynchronous
        output), so a first mismatch only re-queues the entry; it is reported
        when the rows still differ three commits later.
        Counters: vfy_ok; vfy_xrank = a few rows differ and the host copy was
        written by another rank than the tier row (the ranks' slabs are not
        bit-identical); vfy_part = a few rows differ, same rank; vfy_bad = half
        of the rows or more differ (the rows of another block)."""
        import ctypes

        u, acc = self.uni, self._uni_acc
        lay = list(self.layers.values())
        keep = []
        done = 0
        now = time.monotonic()
        for it in self._uni_vq:
            b, g, li, addr, s0, t0, tries = it
            if int(u.gen[b]) != g or now - t0 > 10.0:
                acc["vfy_drop"] += 1  # rows changed since (rewrite, reuse, load), or too old
                continue
            if (
                done >= 512 or u.step < s0 + 3 or not u.hostok[b] or u.dirty[b]
                or int(u.hold[b]) > u.step - 3
            ):
                keep.append(it)
                continue
            st = lay[li]
            spb = st.spec.states_per_block
            host = st.host_cache[b * spb : (b + 1) * spb].numpy()
            tier = np.ctypeslib.as_array((ctypes.c_uint8 * host.size).from_address(addr)).reshape(host.shape)
            done += 1
            if np.array_equal(host, tier):
                acc["vfy_ok"] += 1
                continue
            if not tries:
                keep.append((b, g, li, addr, u.step, now, 1))  # look again three commits later
                continue
            d = host != tier
            rows = np.flatnonzero(d.any(axis=1))
            acc["vfy_rows"] += len(rows)
            kind = "vfy_bad" if 2 * len(rows) >= spb else ("vfy_xrank" if b % self.tp_size != self.tp_rank else "vfy_part")
            acc[kind] += 1
            if self._uni_vlog < 80:
                self._uni_vlog += 1
                rr, cc = np.nonzero(d)
                sample = [(int(r), int(c), int(host[r, c]), int(tier[r, c])) for r, c in zip(rr[:6], cc[:6])]
                print(
                    "UNI1 verify MISMATCH %s rank=%d flush_rank=%d block=%d layer=%d rows=%d/%d bytes=%d maxabs=%d "
                    "first=%d last=%d noted_step=%d step=%d hold=%d slot=%d sample(row,col,host,tier)=%s"
                    % (kind, self.tp_rank, b % self.tp_size, b, li, len(rows), spb, int(d.sum()),
                       int(np.abs(host.astype(np.int16) - tier.astype(np.int16)).max()),
                       rows[0], rows[-1], s0, u.step, int(u.hold[b]), int(u.slot_of[b]), sample),
                    file=sys.stderr, flush=True,
                )
        self._uni_vq = keep

    def uni_tier_store_plan(self, layer_i: int, blocks):
        """Writer rank, when it builds the store of the Indexer pages of
        `blocks` (source layer number layer_i).  Returns
        ("slab", addresses): every block has a committed slab slot; the rows
            go slab slot -> tier row in the job's batched copy;
        ("mixed", None): some blocks have no committed slot, but their host
            copy is complete and visible to this rank (UniAllocator.
            host_visible); uni_tier_store() copies block by block;
        ("skip", None): a block has neither.  The job is reported as failed and
            nothing is written; the scheduler submits its blocks again, one
            step later the flush is visible.  A tier row with wrong rows would
            be accepted on a later reload, so it must never be written."""
        u = self.uni
        blocks = np.asarray(blocks, dtype=np.int64)
        slots = u.slot_of[blocks].astype(np.int64)
        if u.tbl:
            for i, b in enumerate(blocks):
                if int(b) in u.tbl:
                    slots[i] = 0  # slot changed in the step that is not committed yet
        bad = slots <= 0
        if not bad.any():
            if layer_i == 0:
                self._uni_acc["tier_st"] += len(blocks)
            slab = list(self.layers.values())[layer_i].gpu_slab
            return "slab", np.uint64(slab.data_ptr()) + slots.astype(np.uint64) * np.uint64(slab.stride(0))
        for b in blocks[bad]:
            if not u.host_visible(int(b), self.tp_rank, self.tp_size):
                if layer_i == 0:
                    self._uni_acc["tier_skip"] += len(blocks)
                return "skip", None
        if layer_i == 0:
            self._uni_acc["tier_st"] += len(blocks)
        return "mixed", None

    def uni_tier_store(self, b: int, views) -> None:
        """Copy the rows of block b into the tier row (views: one uint8 CPU
        view per source layer), one copy per source layer on the compute
        stream: after the forward that wrote the rows and before any later
        reuse of the slot.  Used for jobs with a block that has no committed
        slot (uni_tier_store_plan "mixed"; such a block is read from the host
        pool through the GPU, so the read is ordered after the flush) and for
        every job with VLLM_DSV41_UNI_TIER_STORE=torch."""
        u = self.uni
        b = int(b)
        slot = 0 if b in u.tbl else int(u.slot_of[b])
        for st, v in zip(self.layers.values(), views):
            if slot:
                v.copy_(st.gpu_slab[slot].reshape(-1), non_blocking=True)
            else:
                spb = st.spec.states_per_block
                tmp = st.host_cache[b * spb : (b + 1) * spb].to(self.device, non_blocking=True)
                v.copy_(tmp.reshape(-1), non_blocking=True)
        if not slot:
            self._uni_acc["tier_st_host"] += 1
        if self._uni_verify:
            for li, v in enumerate(views):
                self.uni_verify_note(li, (b,), (v.data_ptr(),))

    def uni_tier_load(self, b: int, views) -> None:
        """Rows of a tier row -> block b.  Called on EVERY rank when it submits
        the load of the block's Indexer page.  Slot available: tier -> slab on
        this rank's compute stream (the block is resident when its request
        arrives).  Otherwise tier -> host pool: each rank writes the same bytes
        through its own compute stream, so its later reads of the block
        (promotion, mixed gather) are ordered after the write, and after any
        flush of the block's previous content."""
        b = int(b)
        slot = self.uni.on_load((b,), resident=self._uni_tier_load_resident)[0]
        if self._uni_verify:
            for li, v in enumerate(views):
                self.uni_verify_note(li, (b,), (v.data_ptr(),))
        if slot:
            # tier -> slab; the allocator queued the flush to the host pool
            for st, v in zip(self.layers.values(), views):
                st.gpu_slab[slot].copy_(v.view(st.spec.states_per_block, -1), non_blocking=True)
            self._uni_acc["tier_ld"] += 1
            return
        for st, v in zip(self.layers.values(), views):
            spb = st.spec.states_per_block
            tmp = v.to(self.device, non_blocking=True)
            st.host_cache[b * spb : (b + 1) * spb].copy_(tmp.view(spb, -1), non_blocking=True)
        self._uni_acc["tier_ld_host"] += 1

    # ---- per step ----
    def _uni_commit(self, idx_mapping_np, num_reqs: int, nct_np) -> None:
        u = self.uni
        batch = idx_mapping_np[:num_reqs].tolist() if idx_mapping_np is not None else ()
        ops, tbl, rows, fast = u.commit(nct_np, batch)
        if self._uni_vq:
            self._uni_verify_run()
        if idx_mapping_np is None:
            fast = False
        dev = self.device
        i, n_ops = 0, len(ops)
        while i < n_ops:
            # copies are issued in the allocator's order; consecutive promotions are merged
            if ops[i][0] == "F":
                _, a, b = ops[i]
                i += 1
                if b % self.tp_size != self.tp_rank:
                    continue
                for st in self.layers.values():
                    spb = st.spec.states_per_block
                    st.host_cache[b * spb : (b + 1) * spb].copy_(st.gpu_slab[a], non_blocking=True)
                continue
            if ops[i][0] == "C":
                _, a, a2 = ops[i]
                i += 1
                for st in self.layers.values():
                    st.gpu_slab[a2].copy_(st.gpu_slab[a])
                continue
            j = i
            while j < n_ops and ops[j][0] in ("P", "H"):
                j += 1
            runs = _runs([(b, a) for _, b, a in ops[i:j]])
            i = j
            for st in self.layers.values():
                spb = st.spec.states_per_block
                for b, a, n in runs:
                    st.gpu_slab[a : a + n].copy_(
                        st.host_cache[b * spb : (b + n) * spb].view(n, spb, -1),
                        non_blocking=True,
                    )
        if tbl:
            ids = torch.tensor(list(tbl.keys()), dtype=torch.int64, device=dev)
            vals = torch.tensor(list(tbl.values()), dtype=torch.int32, device=dev)
            self.res_of_block.index_put_((ids,), vals)
        for s, start, row in rows:
            self._uni_rows[s, start : start + len(row)] = torch.from_numpy(row).to(dev)
        self.uni_fast = fast

    def _uni_publish(self, st, latent, positions, slot_mapping, cos_sin_cache) -> None:
        from .quantize import store_compressed_records_uni

        store_compressed_records_uni(
            latent, positions, slot_mapping, cos_sin_cache,
            st.spec.compress_ratio, st.gpu_slab, self.res_of_block,
        )

    def _uni_fetch_prefill(self, layer_id: int, global_host_indices, compressed_lens):
        """Prefill gather for a batch that is not fully resident: unique rows,
        resident ones from the slab, the others from the host pool."""
        st = self.layers[layer_id]
        blk_sz = st.spec.states_per_block
        rec = st.gpu_slab.shape[-1]
        T, topk = global_host_indices.shape
        flat = global_host_indices.reshape(-1)
        valid_mask = flat >= 0
        valid_rows = flat[valid_mask]
        if valid_rows.numel() == 0:
            if self._prefill_staging is None or self._prefill_staging_rows < blk_sz:
                self._prefill_staging = torch.empty((blk_sz, rec), dtype=torch.uint8, device=self.device)
                self._prefill_staging_rows = blk_sz
            return self._prefill_staging[:blk_sz].view(1, blk_sz, rec), global_host_indices, compressed_lens
        unique_rows, inverse = torch.unique(valid_rows, return_inverse=True)
        num_unique = int(unique_rows.numel())
        num_stg_blks = (num_unique + blk_sz - 1) // blk_sz
        cap_rows = num_stg_blks * blk_sz
        max_persist_rows = (48 * 1024 * 1024) // rec
        if cap_rows > max_persist_rows:
            staging_buf = torch.empty((cap_rows, rec), dtype=torch.uint8, device=self.device)
        else:
            if self._prefill_staging is None or self._prefill_staging_rows < cap_rows:
                alloc_rows = ((max(cap_rows, 4096) + blk_sz - 1) // blk_sz) * blk_sz
                self._prefill_staging = torch.empty((alloc_rows, rec), dtype=torch.uint8, device=self.device)
                self._prefill_staging_rows = alloc_rows
            staging_buf = self._prefill_staging[:cap_rows]
        staging_slab = staging_buf.view(num_stg_blks, blk_sz, rec)
        u = unique_rows.to(torch.int64)
        blk = torch.div(u, blk_sz, rounding_mode="floor")
        res = self.res_of_block[blk].to(torch.int64)
        is_res = res > 0
        src = torch.where(is_res, res * blk_sz + (u - blk * blk_sz), torch.zeros_like(u))
        torch.index_select(st.gpu_slab.view(-1, rec), 0, src, out=staging_buf[:num_unique])
        miss = torch.nonzero(~is_res).flatten()
        k = int(miss.numel())
        self._uni_acc["hybrid"] += 1
        self._uni_acc["host_rows"] += k
        self._uni_acc["slab_rows"] += num_unique - k
        if k > 0:
            rows_r = int(os.environ.get("VLLM_DSV41_HOST_KV_PREFILL_GATHER_ROWS", "1") or 1)
            if rows_r < 1 or k < 8 * rows_r:
                rows_r = 1
            per = (k + rows_r - 1) // rows_r
            miss_h = torch.zeros((rows_r * per,), dtype=torch.int32, device=self.device)
            miss_d = torch.zeros((rows_r * per,), dtype=torch.int32, device=self.device)
            miss_h[:k] = u[miss].to(torch.int32)
            miss_d[:k] = miss.to(torch.int32)
            miss_c = (k - torch.arange(rows_r, dtype=torch.int32, device=self.device) * per).clamp_(0, per)
            torch.ops._C_cache_ops.hisparse_gather_compact(
                st.host_cache, staging_slab, miss_h.view(rows_r, per), miss_d.view(rows_r, per), miss_c
            )
        remapped = torch.full_like(flat, -1)
        remapped[valid_mask] = inverse.to(dtype=torch.int32)
        return staging_slab, remapped.view(T, topk), compressed_lens

    def _uni_stats(self) -> str:
        u = self.uni
        s, a = u.stat, self._uni_acc
        line = (
            "resident=%d/%d live_reqs=%d | new=%d hit_res=%d promoted=%d hit_host=%d evicted=%d demoted=%d "
            "flushed=%d same_step=%d | steps fast=%d mixed=%d | hybrid gathers=%d slab_rows=%d host_rows=%d prep_skip=%d eager_steps=%d young=%d cow=%d "
            "| tier stored=%d stored_host=%d skipped=%d loaded=%d loaded_host=%d store_ms=%d "
            "| verify vfy_ok=%d vfy_xrank=%d vfy_part=%d vfy_bad=%d vfy_drop=%d vfy_rows=%d vfy_queue=%d"
            % (
                u.resident_blocks(), u.num_slots, len(u.reqs), s["new"], s["hit_res"], s["promoted"],
                s["hit_host"], s["evicted"], s["demoted"], s["flushed"], s["same_step"], s["fast"], s["mixed"],
                a["hybrid"], a["slab_rows"], a["host_rows"], a["prep_skip"], a["eager"], s["young"], s["cow"],
                a["tier_st"], a["tier_st_host"], a["tier_skip"], a["tier_ld"], a["tier_ld_host"], int(a["tier_ms"]),
                a["vfy_ok"], a["vfy_xrank"], a["vfy_part"], a["vfy_bad"], a["vfy_drop"], a["vfy_rows"], len(self._uni_vq),
            )
        )
        for k in s:
            s[k] = 0
        for k in a:
            a[k] = 0 if isinstance(a[k], int) else 0.0
        return line
