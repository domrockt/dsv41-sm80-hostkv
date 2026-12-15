#!/usr/bin/env python3
"""Opt-in sharded prefill gather with one canonical row list.

VLLM_DSV41_HOST_KV_PREFILL_SHARD=<min query rows, 0 = off (default)>: prefill host gather with ONE canonical row list.

Default (after patch 01): every TP rank pulls ALL unique top-k rows from host RAM itself. On the
test system all four GPUs sit behind one PCIe x16 uplink (24 GB/s for one GPU, 6.2 GB/s each when all four pull), so the
same bytes cross the uplink four times. Upstream's 1/4-shard + all_gather was switched off because each rank cut ITS
OWN unique list into quarters; the lists differ between ranks in ~4 % of the calls and the quarters then do not fit.
Here rank 0 broadcasts its list, every rank pulls a quarter of THAT list, all_gather (GPU to GPU through the PCIe
switch, not the uplink) completes it, and every rank maps its own rows into it with searchsorted. Rows a rank needs
that rank 0 did not list (the 4 % case) are pulled from host RAM by that rank alone. The collective calls depend only
on the number of query rows T (same on all ranks), never on rank-local data.
Not used by the default configuration.

Usage: 04_prefill_shard_gather.py <host_kv_offload.py patched by 01 and 02>
"""
import sys
p = sys.argv[1]; s = open(p).read()
def once(old, new):
    global s
    assert s.count(old) == 1, f"anchor not found exactly once: {old[:70]!r}"
    s = s.replace(old, new)

once('_HKV_PREFILL_GATHER_ROWS = int(os.environ.get("VLLM_DSV41_HOST_KV_PREFILL_GATHER_ROWS", "1") or 1)\n',
     '_HKV_PREFILL_GATHER_ROWS = int(os.environ.get("VLLM_DSV41_HOST_KV_PREFILL_GATHER_ROWS", "1") or 1)\n'
     '_HKV_PREFILL_SHARD_T = int(os.environ.get("VLLM_DSV41_HOST_KV_PREFILL_SHARD", "0") or 0)\n')
once('    "pub_calls": 0, "pub_t_sync": 0.0, "pub_t_tail": 0.0,\n', '    "pub_calls": 0, "pub_t_sync": 0.0, "pub_t_tail": 0.0, "pf_shard": 0, "pf_extra": 0,\n')
once('            "publish(prefill)=%d t_sync+barrier=%.1fms t_tailcopy=%.1fms",\n', '            "publish(prefill)=%d t_sync+barrier=%.1fms t_tailcopy=%.1fms | shard gathers=%d extra_rows=%d",\n')
once('            acc["pub_calls"], acc["pub_t_sync"] * 1e3, acc["pub_t_tail"] * 1e3,\n', '            acc["pub_calls"], acc["pub_t_sync"] * 1e3, acc["pub_t_tail"] * 1e3, acc["pf_shard"], acc["pf_extra"],\n')

# decision before any rank-local early return
once("        flat = global_host_indices.reshape(-1)\n        valid_mask = flat >= 0\n        valid_rows = flat[valid_mask]\n        if valid_rows.numel() == 0:\n",
     "        flat = global_host_indices.reshape(-1)\n        valid_mask = flat >= 0\n        valid_rows = flat[valid_mask]\n"
     "        _use_shard = (\n"
     "            _HKV_PREFILL_SHARD_T > 0 and distributed and self.tp_size > 1\n"
     "            and self.tp_group is not None and T >= _HKV_PREFILL_SHARD_T\n"
     "        )  # depends on T only: every rank takes the same branch\n"
     "        if valid_rows.numel() == 0 and not _use_shard:\n")
once("        num_stg_blks = (num_unique + blk_sz - 1) // blk_sz\n        cap_rows = num_stg_blks * blk_sz\n",
     "        if _use_shard:\n"
     "            staging_slab, remapped = self._hkv_prefill_shard_gather(\n"
     "                st, blk_sz, unique_rows, num_unique, inverse, flat, valid_mask\n"
     "            )\n"
     "            if _HKV_PROFILE:\n"
     "                torch.cuda.current_stream(self.device).synchronize()\n"
     '                _HKV_ACC["pf_t_gather"] += _hkv_time.perf_counter() - _t1\n'
     "            return staging_slab, remapped.view(T, topk), compressed_lens\n"
     "        num_stg_blks = (num_unique + blk_sz - 1) // blk_sz\n        cap_rows = num_stg_blks * blk_sz\n")
once("    def _hkv_tick(self, n: int) -> None:\n",
     "    def _hkv_prefill_shard_gather(self, st, blk_sz, unique_rows, num_unique, inverse, flat, valid_mask):\n"
     '        """hkv16: canonical-list quarter gather (see patch_hkv16_shard.py). Returns (staging_slab, remapped_flat)."""\n'
     "        tp = self.tp_size\n"
     "        dev = self.device\n"
     "        gather = torch.ops._C_cache_ops.hisparse_gather_compact\n"
     "        hdr = torch.tensor([num_unique], dtype=torch.int64, device=dev)\n"
     "        dist.broadcast(hdr, src=0, group=self.tp_group)\n"
     "        cnt0 = int(hdr.item())\n"
     "        shard = max(1, (cnt0 + tp - 1) // tp)\n"
     "        padded = shard * tp\n"
     "        canon = torch.zeros((padded,), dtype=torch.int32, device=dev)  # padding = row 0 (null block)\n"
     "        own = unique_rows.to(dtype=torch.int32)\n"
     "        if self.tp_rank == 0 and cnt0 > 0:\n"
     "            canon[:cnt0] = own\n"
     "        dist.broadcast(canon, src=0, group=self.tp_group)\n"
     "        if num_unique > 0 and cnt0 > 0:\n"
     "            cview = canon[:cnt0]\n"
     "            posc = torch.searchsorted(cview, own).clamp_(max=cnt0 - 1)\n"
     "            found = cview[posc] == own\n"
     "            nmiss = int((~found).sum().item())\n"
     "        else:\n"
     "            posc = torch.zeros((num_unique,), dtype=torch.int64, device=dev)\n"
     "            found = torch.zeros((num_unique,), dtype=torch.bool, device=dev)\n"
     "            nmiss = num_unique\n"
     "        total = padded + nmiss\n"
     "        num_stg_blks = (total + blk_sz - 1) // blk_sz\n"
     "        cap_rows = num_stg_blks * blk_sz\n"
     "        if cap_rows > (48 * 1024 * 1024) // NVFP4_RECORD_BYTES:\n"
     "            staging_buf = torch.empty((cap_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=dev)\n"
     "        else:\n"
     "            if self._prefill_staging is None or self._prefill_staging_rows < cap_rows:\n"
     "                alloc_rows = ((max(cap_rows, 4096) + blk_sz - 1) // blk_sz) * blk_sz\n"
     "                self._prefill_staging = torch.empty(\n"
     "                    (alloc_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=dev\n"
     "                )\n"
     "                self._prefill_staging_rows = alloc_rows\n"
     "            staging_buf = self._prefill_staging[:cap_rows]\n"
     "        staging_slab = staging_buf.view(num_stg_blks, blk_sz, NVFP4_RECORD_BYTES)\n"
     "        # my quarter of the canonical list: host RAM -> GPU (64 plan rows = 64 CTAs when it is big enough)\n"
     "        R = 64 if shard >= 4096 else 1\n"
     "        K = (shard + R - 1) // R\n"
     "        my_h = torch.zeros((R * K,), dtype=torch.int32, device=dev)\n"
     "        my_h[:shard] = canon[self.tp_rank * shard : (self.tp_rank + 1) * shard]\n"
     "        my_d = torch.arange(R * K, dtype=torch.int32, device=dev)\n"
     "        my_c = (shard - torch.arange(R, dtype=torch.int32, device=dev) * K).clamp_(0, K)\n"
     "        shard_buf = torch.empty((1, R * K, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=dev)\n"
     "        gather(st.host_cache, shard_buf, my_h.view(R, K), my_d.view(R, K), my_c)\n"
     "        dist.all_gather_into_tensor(\n"
     "            staging_buf[:padded],\n"
     "            shard_buf.view(R * K, NVFP4_RECORD_BYTES)[:shard],\n"
     "            group=self.tp_group,\n"
     "        )\n"
     "        posmap = posc.to(dtype=torch.int32)\n"
     "        if nmiss > 0:\n"
     "            # rows this rank selected and rank 0 did not: pull them here, behind the canonical rows\n"
     "            miss = ~found\n"
     "            miss_h = own[miss].view(1, nmiss).contiguous()\n"
     "            miss_d = (padded + torch.arange(nmiss, dtype=torch.int32, device=dev)).view(1, nmiss)\n"
     "            miss_c = torch.tensor([nmiss], dtype=torch.int32, device=dev)\n"
     "            gather(st.host_cache, staging_slab, miss_h, miss_d, miss_c)\n"
     "            extra_pos = (padded - 1 + torch.cumsum(miss.to(torch.int32), 0)).to(torch.int32)\n"
     "            posmap = torch.where(found, posmap, extra_pos)\n"
     '        _HKV_ACC["pf_shard"] += 1\n'
     '        _HKV_ACC["pf_extra"] += nmiss\n'
     "        remapped = torch.full_like(flat, -1)\n"
     "        if num_unique > 0:\n"
     "            remapped[valid_mask] = posmap[inverse]\n"
     "        return staging_slab, remapped\n"
     "\n"
     "    def _hkv_tick(self, n: int) -> None:\n")
open(p, "w").write(s); print("patched", p)
