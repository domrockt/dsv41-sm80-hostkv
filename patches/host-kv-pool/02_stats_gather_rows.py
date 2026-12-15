#!/usr/bin/env python3
"""Opt-in statistics, timers and a wider prefill gather for the host KV pool.

Every change is opt-in by environment variable; with none of them set the behaviour is unchanged.

  VLLM_DSV41_HOST_KV_STATS=<seconds>          rank 0 logs one line per interval: decode hot-buffer hits/misses per
                                              source layer (from the residency kernel's own counters), steps, and
                                              the prefill host-gather volume. Costs one tiny D2H read per interval.
  VLLM_DSV41_HOST_KV_PROFILE=1                adds wall-clock timers around the prefill host gather and the publish
                                              barrier (one extra stream sync per source layer and prefill step).
  VLLM_DSV41_HOST_KV_PREFILL_GATHER_ROWS=<R>  prefill host gather: split the unique-row list into R plan rows.
                                              Stock passes ONE plan row, and hisparse_gather_compact then launches
                                              only 8 CTAs (128 warps) for the whole gather; R=64 gives 64 CTAs
                                              (1024 warps) of outstanding PCIe reads. Same rows, same destination.

Usage: 02_stats_gather_rows.py <host_kv_offload.py patched by 01>
"""
import sys

p = sys.argv[1]
s = open(p).read()


def once(old, new):
    global s
    assert s.count(old) == 1, f"anchor not found exactly once: {old[:70]!r}"
    s = s.replace(old, new)


# --- A: module-level switches ------------------------------------------------------------------------------------
once(
    '_DSV41_PREFILL_ALLGATHER_UNSAFE = os.environ.get("VLLM_DSV41_PREFILL_ALLGATHER_UNSAFE", "0") == "1"\n',
    '_DSV41_PREFILL_ALLGATHER_UNSAFE = os.environ.get("VLLM_DSV41_PREFILL_ALLGATHER_UNSAFE", "0") == "1"\n'
    "# hkv16 2026-12-14: opt-in stats / profile / prefill gather width (defaults = stock behaviour)\n"
    "import time as _hkv_time\n"
    '_HKV_STATS_S = float(os.environ.get("VLLM_DSV41_HOST_KV_STATS", "0") or 0)\n'
    '_HKV_PROFILE = os.environ.get("VLLM_DSV41_HOST_KV_PROFILE", "0") == "1"\n'
    '_HKV_PREFILL_GATHER_ROWS = int(os.environ.get("VLLM_DSV41_HOST_KV_PREFILL_GATHER_ROWS", "1") or 1)\n'
    "_HKV_ACC = {\n"
    '    "pf_calls": 0, "pf_tokens": 0, "pf_uniq": 0, "pf_t_unique": 0.0, "pf_t_gather": 0.0,\n'
    '    "pub_calls": 0, "pub_t_sync": 0.0, "pub_t_tail": 0.0,\n'
    "}\n",
)

# --- B: stats state in the manager + config line ---------------------------------------------------------------
once(
    "        self._prefill_staging: torch.Tensor | None = None\n\n    def on_add_request",
    "        self._prefill_staging: torch.Tensor | None = None\n"
    '        self._hkv = {"t": _hkv_time.monotonic(), "steps": 0, "reqs": 0,\n'
    '                     "prev": {lid: (0, 0) for lid in self.layers}}\n'
    "        if tp_rank == 0:\n"
    "            logger.info(\n"
    '                "HKV16 config: host_blocks=%d block_tokens=%d max_reqs=%d topk=%d max_q=%d two_tier=%s "\n'
    '                "layers=%s tail_blocks=%d stats=%.0fs profile=%s prefill_gather_rows=%d",\n'
    "                host_num_blocks, block_size, max_num_reqs, topk, max_decode_query_len, self.two_tier,\n"
    '                ",".join(\n'
    '                    "L%d(cr%d,spb%d,hot%d,slab%.0fMiB)" % (\n'
    "                        sp.layer_id, sp.compress_ratio, sp.states_per_block, sp.hot_slots_per_req,\n"
    "                        self.layers[sp.layer_id].gpu_slab.numel() / 2**20)\n"
    "                    for sp in specs),\n"
    "                ACTIVE_TAIL_BLOCKS, _HKV_STATS_S, _HKV_PROFILE, _HKV_PREFILL_GATHER_ROWS,\n"
    "            )\n"
    "\n"
    "    def _hkv_tick(self, n: int) -> None:\n"
    '        """hkv16: periodic stats line (rank 0). Reads the residency kernels\' hit/miss counters."""\n'
    "        h = self._hkv\n"
    '        h["steps"] += 1\n'
    '        h["reqs"] += n\n'
    "        now = _hkv_time.monotonic()\n"
    '        dt = now - h["t"]\n'
    "        if dt < _HKV_STATS_S:\n"
    "            return\n"
    "        acc = dict(_HKV_ACC)\n"
    "        for k in _HKV_ACC:\n"
    "            _HKV_ACC[k] = 0 if isinstance(_HKV_ACC[k], int) else 0.0\n"
    '        steps, reqs = h["steps"], h["reqs"]\n'
    '        h["t"], h["steps"], h["reqs"] = now, 0, 0\n'
    "        if self.tp_rank != 0:\n"
    "            return\n"
    "        parts = []\n"
    "        tot_miss = 0\n"
    "        for lid, st in self.layers.items():\n"
    "            hits, miss = st.stats.view(torch.int64).tolist()\n"
    '            ph, pm = h["prev"][lid]\n'
    "            if hits < ph or miss < pm:  # counters were reset (graph capture)\n"
    "                ph, pm = 0, 0\n"
    '            h["prev"][lid] = (hits, miss)\n'
    "            dh, dm = hits - ph, miss - pm\n"
    "            tot_miss += dm\n"
    '            parts.append("L%d hit=%d miss=%d (%.2f%%)" % (lid, dh, dm, 100.0 * dm / max(1, dh + dm)))\n'
    "        logger.info(\n"
    '            "HKV16 stats %.1fs: steps=%d reqs/step=%.2f | decode %s | miss/step=%.1f (%.1f KiB/step H2D) | "\n'
    '            "prefill gathers=%d q_tokens=%d uniq_rows=%d (%.1f MiB) t_unique=%.1fms t_gather=%.1fms | "\n'
    '            "publish(prefill)=%d t_sync+barrier=%.1fms t_tailcopy=%.1fms",\n'
    '            dt, steps, reqs / max(1, steps), " ".join(parts), tot_miss / max(1, steps),\n'
    "            tot_miss * NVFP4_RECORD_BYTES / 1024.0 / max(1, steps),\n"
    '            acc["pf_calls"], acc["pf_tokens"], acc["pf_uniq"], acc["pf_uniq"] * NVFP4_RECORD_BYTES / 2**20,\n'
    '            acc["pf_t_unique"] * 1e3, acc["pf_t_gather"] * 1e3,\n'
    '            acc["pub_calls"], acc["pub_t_sync"] * 1e3, acc["pub_t_tail"] * 1e3,\n'
    "        )\n"
    "\n"
    "    def on_add_request",
)

# --- C: prepare_step wrapper -----------------------------------------------------------------------------------
once(
    "    def prepare_step(\n        self,\n        idx_mapping: torch.Tensor,\n        num_reqs: int,\n"
    "        req_ids: list[str] | tuple[str, ...] | None = None,\n    ) -> None:\n",
    "    def prepare_step(\n        self,\n        idx_mapping: torch.Tensor,\n        num_reqs: int,\n"
    "        req_ids: list[str] | tuple[str, ...] | None = None,\n    ) -> None:\n"
    "        self._prepare_step_impl(idx_mapping, num_reqs, req_ids)\n"
    "        if _HKV_STATS_S > 0 and not torch.cuda.is_current_stream_capturing():\n"
    "            self._hkv_tick(num_reqs)\n"
    "\n"
    "    def _prepare_step_impl(\n        self,\n        idx_mapping: torch.Tensor,\n        num_reqs: int,\n"
    "        req_ids: list[str] | tuple[str, ...] | None = None,\n    ) -> None:\n",
)

# --- D: publish (prefill) timers -------------------------------------------------------------------------------
once(
    "        if is_prefill:\n"
    "            if self.tp_size > 1 and self.tp_group is not None:\n"
    "                torch.cuda.current_stream(self.device).synchronize()\n"
    "                dist.barrier(group=self.tp_cpu_group or self.tp_group)\n",
    "        if is_prefill:\n"
    "            _t0 = _hkv_time.perf_counter() if _HKV_PROFILE else 0.0\n"
    "            if self.tp_size > 1 and self.tp_group is not None:\n"
    "                torch.cuda.current_stream(self.device).synchronize()\n"
    "                dist.barrier(group=self.tp_cpu_group or self.tp_group)\n"
    "            if _HKV_PROFILE:\n"
    "                _t1 = _hkv_time.perf_counter()\n"
    '                _HKV_ACC["pub_calls"] += 1\n'
    '                _HKV_ACC["pub_t_sync"] += _t1 - _t0\n',
)
once(
    "                                st.resident_bt[s_idx, last_page] = tail_blk\n",
    "                                st.resident_bt[s_idx, last_page] = tail_blk\n"
    "            if _HKV_PROFILE:\n"
    "                torch.cuda.current_stream(self.device).synchronize()\n"
    '                _HKV_ACC["pub_t_tail"] += _hkv_time.perf_counter() - _t1\n',
)

# --- E: prefill gather: counters, timers, wide plan --------------------------------------------------------------
once(
    "        flat = global_host_indices.reshape(-1)\n        valid_mask = flat >= 0\n",
    "        _t0 = _hkv_time.perf_counter() if _HKV_PROFILE else 0.0\n"
    "        flat = global_host_indices.reshape(-1)\n        valid_mask = flat >= 0\n",
)
once(
    "        num_unique = int(unique_rows.numel())\n",
    "        num_unique = int(unique_rows.numel())\n"
    '        _HKV_ACC["pf_calls"] += 1\n'
    '        _HKV_ACC["pf_tokens"] += int(T)\n'
    '        _HKV_ACC["pf_uniq"] += num_unique\n'
    "        if _HKV_PROFILE:\n"
    "            torch.cuda.current_stream(self.device).synchronize()\n"
    "            _t1 = _hkv_time.perf_counter()\n"
    '            _HKV_ACC["pf_t_unique"] += _t1 - _t0\n',
)
once(
    "        else:\n"
    "            miss_h = u_i32.view(1, num_unique).contiguous()\n"
    "            miss_d = torch.arange(num_unique, dtype=torch.int32, device=self.device).view(1, num_unique)\n"
    "            miss_c = torch.tensor([num_unique], dtype=torch.int32, device=self.device)\n"
    "            torch.ops._C_cache_ops.hisparse_gather_compact(\n"
    "                st.host_cache, staging_slab, miss_h, miss_d, miss_c\n"
    "            )\n",
    "        elif _HKV_PREFILL_GATHER_ROWS > 1 and num_unique >= 8 * _HKV_PREFILL_GATHER_ROWS:\n"
    "            # hkv16: same rows, same destinations, but R plan rows -> R CTAs of PCIe reads instead of 8.\n"
    "            _R = _HKV_PREFILL_GATHER_ROWS\n"
    "            _K = (num_unique + _R - 1) // _R\n"
    "            miss_h = torch.zeros((_R * _K,), dtype=torch.int32, device=self.device)\n"
    "            miss_h[:num_unique] = u_i32\n"
    "            miss_d = torch.arange(_R * _K, dtype=torch.int32, device=self.device)\n"
    "            miss_c = (\n"
    "                num_unique - torch.arange(_R, dtype=torch.int32, device=self.device) * _K\n"
    "            ).clamp_(0, _K)\n"
    "            torch.ops._C_cache_ops.hisparse_gather_compact(\n"
    "                st.host_cache, staging_slab, miss_h.view(_R, _K), miss_d.view(_R, _K), miss_c\n"
    "            )\n"
    "        else:\n"
    "            miss_h = u_i32.view(1, num_unique).contiguous()\n"
    "            miss_d = torch.arange(num_unique, dtype=torch.int32, device=self.device).view(1, num_unique)\n"
    "            miss_c = torch.tensor([num_unique], dtype=torch.int32, device=self.device)\n"
    "            torch.ops._C_cache_ops.hisparse_gather_compact(\n"
    "                st.host_cache, staging_slab, miss_h, miss_d, miss_c\n"
    "            )\n",
)
once(
    "        remapped = torch.full_like(flat, -1)\n",
    "        if _HKV_PROFILE:\n"
    "            torch.cuda.current_stream(self.device).synchronize()\n"
    '            _HKV_ACC["pf_t_gather"] += _hkv_time.perf_counter() - _t1\n'
    "        remapped = torch.full_like(flat, -1)\n",
)

open(p, "w").write(s)
print("patched", p)
