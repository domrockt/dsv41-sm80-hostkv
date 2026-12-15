#!/usr/bin/env python3
"""Resident-first region for the DSV41 host KV pool ("uni1").

Everything is opt-in: without VLLM_DSV41_UNI_RESIDENT_TOKENS (>0) and VLLM_DSV41_HOST_KV_OFFLOAD=1 the engine behaves
as before this patch. Every edit is an exact-text replacement that must match exactly once.
Needs patches 01-04 of this directory and both patches of ../tier.

Usage: 05_resident_region.py <site-packages/vllm> <dir with uni_resident.py and quantize_uni_add.py>
"""
import shutil
import sys
from pathlib import Path

VLLM = Path(sys.argv[1])
SRC = Path(sys.argv[2])
AMP = VLLM / "models/deepseek_v41/nvidia/specialized_decode/ampere"


def edit(path: Path, pairs, count=1):
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        n = s.count(old)
        if n != count:
            raise SystemExit(f"{path.name}: anchor found {n}x (want {count}): {old[:90]!r}")
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")
    print(f"patched {path} ({len(pairs)} edits)")


# ---- new module + store kernel -------------------------------------------
shutil.copy(SRC / "uni_resident.py", AMP / "uni_resident.py")
q = AMP / "quantize.py"
qs = q.read_text(encoding="utf-8")
if "CompressedRecordUni" in qs:
    raise SystemExit("quantize.py already patched")
q.write_text(qs.rstrip("\n") + "\n" + (SRC / "quantize_uni_add.py").read_text(encoding="utf-8"), encoding="utf-8")
print(f"patched {q} (append)")

# ---- host_kv_offload.py ----------------------------------------------------
edit(AMP / "host_kv_offload.py", [
    (
        "from vllm.utils.host_memory import pin_tensor, unpin_tensor\n",
        "from vllm.utils.host_memory import pin_tensor, unpin_tensor\n"
        "\nfrom .uni_resident import UniResidentMixin, uni_resident_tokens  # uni1\n",
    ),
    (
        "        hi_hot_slots_per_req: int = 0,\n    ) -> None:\n        self.spec = spec\n",
        "        hi_hot_slots_per_req: int = 0,\n        num_res_blocks: int = 0,\n    ) -> None:\n        self.spec = spec\n",
    ),
    (
        "        total_gpu_blocks = 1 + self.num_tail_blocks + self.num_hot_blocks\n",
        "        # uni1: [1+tail .. 1+tail+res) = resident region (same block ids in every layer)\n"
        "        self.num_res_blocks = max(0, int(num_res_blocks))\n"
        "        self.res_base = 1 + self.num_tail_blocks\n"
        "        total_gpu_blocks = (\n"
        "            1 + self.num_tail_blocks + self.num_res_blocks + self.num_hot_blocks\n"
        "        )\n",
    ),
    (
        "        hot_base = 1 + self.num_tail_blocks\n",
        "        hot_base = 1 + self.num_tail_blocks + self.num_res_blocks\n",
    ),
    (
        "class DSV41HostKVOffloadManager:\n",
        "class DSV41HostKVOffloadManager(UniResidentMixin):\n",
    ),
    (
        "        self.layers: dict[int, SourceLayerOffloadState] = {}\n",
        "        uni_slots = max(0, min(uni_resident_tokens() // block_size, host_num_blocks - 1))  # uni1\n"
        "        self.layers: dict[int, SourceLayerOffloadState] = {}\n",
    ),
    (
        "                hi_hot_slots_per_req=self.hi_hot_slots,\n            )\n",
        "                hi_hot_slots_per_req=self.hi_hot_slots,\n                num_res_blocks=uni_slots,\n            )\n",
    ),
    (
        "        self._hot_base = 1 + max_num_reqs * ACTIVE_TAIL_BLOCKS\n",
        "        self._hot_base = 1 + max_num_reqs * ACTIVE_TAIL_BLOCKS + uni_slots\n",
    ),
    (
        "        self._hkv = {\"t\": _hkv_time.monotonic(), \"steps\": 0, \"reqs\": 0,\n"
        "                     \"prev\": {lid: (0, 0) for lid in self.layers}}\n",
        "        self._hkv = {\"t\": _hkv_time.monotonic(), \"steps\": 0, \"reqs\": 0,\n"
        "                     \"prev\": {lid: (0, 0) for lid in self.layers}}\n"
        "        self._uni_init(host_num_blocks, block_size, uni_slots, 1 + max_num_reqs * ACTIVE_TAIL_BLOCKS)\n"
        "        if self.uni is not None and tp_rank == 0:\n"
        "            logger.info(\n"
        "                \"UNI1 config: resident_blocks=%d (%d tokens, %.0f MiB per GPU) res_base=%d hot_base=%d \"\n"
        "                \"decode=%s skip_prep=%s margin=%d\",\n"
        "                uni_slots, uni_slots * block_size,\n"
        "                uni_slots * sum(sp.cmp_block_bytes for sp in specs) / 2**20,\n"
        "                1 + max_num_reqs * ACTIVE_TAIL_BLOCKS, self._hot_base,\n"
        "                self._uni_decode_mode, self._uni_skip_prep, self.uni.margin,\n"
        "            )\n",
    ),
    (
        "        self._prepare_step_impl(idx_mapping, num_reqs, req_ids)\n"
        "        if _HKV_STATS_S > 0 and not torch.cuda.is_current_stream_capturing():\n"
        "            self._hkv_tick(num_reqs)\n",
        "        if self.uni is None:\n"
        "            self._prepare_step_impl(idx_mapping, num_reqs, req_ids)\n"
        "            if _HKV_STATS_S > 0 and not torch.cuda.is_current_stream_capturing():\n"
        "                self._hkv_tick(num_reqs)\n"
        "            return\n"
        "        # uni1: skip the table kernel when the batch did not change; then run\n"
        "        # the resident allocator's commit for this step.\n"
        "        capturing = torch.cuda.is_current_stream_capturing()\n"
        "        skip = False\n"
        "        if not capturing and self._uni_skip_prep and idx_mapping_np is not None:\n"
        "            key = idx_mapping_np[:num_reqs].tobytes()\n"
        "            skip = key == self._uni_prev_idx\n"
        "            self._uni_prev_idx = key\n"
        "        else:\n"
        "            self._uni_prev_idx = None\n"
        "        if skip:\n"
        "            self._uni_acc[\"prep_skip\"] += 1\n"
        "        else:\n"
        "            self._prepare_step_impl(idx_mapping, num_reqs, req_ids)\n"
        "        if not capturing:\n"
        "            self._uni_commit(idx_mapping_np, num_reqs, nct_np)\n"
        "            if _HKV_STATS_S > 0:\n"
        "                self._hkv_tick(num_reqs)\n",
    ),
    (
        "        req_ids: list[str] | tuple[str, ...] | None = None,\n"
        "    ) -> None:\n"
        "        if self.uni is None:\n",
        "        req_ids: list[str] | tuple[str, ...] | None = None,\n"
        "        idx_mapping_np=None,\n"
        "        nct_np=None,\n"
        "    ) -> None:\n"
        "        if self.uni is None:\n",
    ),
    (
        "        tokens = host_slot_mapping.numel()\n        if tokens == 0:\n            return\n        tail_tokens = (\n",
        "        tokens = host_slot_mapping.numel()\n        if tokens == 0:\n            return\n"
        "        if self.uni is not None:  # uni1: pure GPU store into the resident region\n"
        "            self._uni_publish(st, latent, positions, host_slot_mapping, cos_sin_cache)\n"
        "            return\n"
        "        tail_tokens = (\n",
    ),
    (
        "        st = self.layers[layer_id]\n        blk_sz = st.spec.states_per_block\n        T, topk = global_host_indices.shape\n",
        "        if self.uni is not None:  # uni1\n"
        "            if global_host_indices is self._uni_fast_idx:\n"
        "                # already translated to the resident region by uni_topk()\n"
        "                return self.layers[layer_id].gpu_slab, global_host_indices, compressed_lens\n"
        "            return self._uni_fetch_prefill(layer_id, global_host_indices, compressed_lens)\n"
        "        st = self.layers[layer_id]\n        blk_sz = st.spec.states_per_block\n        T, topk = global_host_indices.shape\n",
    ),
    (
        "    # Reserve 48 MiB for peak sparse prefill staging buffer\n    total += 48 * 1024 * 1024\n    return total\n",
        "    # Reserve 48 MiB for peak sparse prefill staging buffer\n    total += 48 * 1024 * 1024\n"
        "    uni_slots = uni_resident_tokens() // blk_tok  # uni1: resident region + block table\n"
        "    if uni_slots > 0:\n"
        "        for sp in _REGISTERED_SOURCE_SPECS.values():\n"
        "            total += uni_slots * (blk_tok // sp.compress_ratio) * NVFP4_RECORD_BYTES\n"
        "        total += 8 * 1024 * 1024\n"
        "    return total\n",
    ),
    (
        "            acc[\"pub_calls\"], acc[\"pub_t_sync\"] * 1e3, acc[\"pub_t_tail\"] * 1e3, acc[\"pf_shard\"], acc[\"pf_extra\"],\n        )\n",
        "            acc[\"pub_calls\"], acc[\"pub_t_sync\"] * 1e3, acc[\"pub_t_tail\"] * 1e3, acc[\"pf_shard\"], acc[\"pf_extra\"],\n        )\n"
        "        if self.uni is not None:\n"
        "            logger.info(\"UNI1 stats %.1fs: %s\", dt, self._uni_stats())\n",
    ),
])
hko = AMP / "host_kv_offload.py"
hko.write_text(hko.read_text(encoding="utf-8").rstrip("\n") + '''


# ---- uni1: hooks called by the model runner (no-ops without the resident region) ----
def uni_hook_add(req_index: int, new_req_data: Any, block_sizes: Any) -> None:
    mgr = _MANAGER
    if mgr is not None and mgr.uni is not None:
        mgr.uni_on_add(
            req_index, new_req_data.block_ids, block_sizes, new_req_data.num_computed_tokens,
            getattr(new_req_data, "replay_start", None),
        )


def uni_hook_append(req_index: int, block_ids: Any, block_sizes: Any) -> None:
    mgr = _MANAGER
    if mgr is not None and mgr.uni is not None:
        mgr.uni_on_append(req_index, block_ids, block_sizes)


def uni_hook_remove(req_index: int) -> None:
    mgr = _MANAGER
    if mgr is not None and mgr.uni is not None:
        mgr.uni_on_remove(req_index)


def uni_hook_need_eager() -> bool:
    """True when this step must not replay a graph of the resident read path
    (a live request has pages outside the resident region).  The runner then
    takes a graph of the second set (resolve path) or runs without a graph."""
    mgr = _MANAGER
    return mgr is not None and mgr.uni is not None and mgr.uni_need_eager()


def uni_hook_tick(scheduler_output: Any) -> None:
    """Scheduler clock for the promotion policy (set once per step, before the
    request events of that step)."""
    mgr = _MANAGER
    if mgr is not None and mgr.uni is not None:
        mgr.uni_tick(
            getattr(scheduler_output, "uni_now", None),
            getattr(scheduler_output, "kv_cache_block_copies", None),
        )
''', encoding="utf-8")

# ---- ampere/attention.py: read paths ---------------------------------------
edit(AMP / "attention.py", [
    (
        "g_idx, g_lens = compute_global_topk_indices_and_lens(\n",
        "g_idx, g_lens = offload_mgr.uni_topk(  # uni1: resident translate when the batch is fully resident\n",
    ),
], count=2)
edit(AMP / "attention.py", [
    (
        "                    elif is_decode_seg:\n"
        "                        compressed_cache, compressed_indices, compressed_lens = (\n"
        "                            offload_mgr.resolve_and_fetch_decode(\n",
        "                    elif is_decode_seg and offload_mgr.uni_decode_stock:\n"
        "                        # uni1 measurement switch: stock translate for decode (valid\n"
        "                        # only while every decoding request is fully resident)\n"
        "                        compressed_indices, compressed_lens = offload_mgr.uni_topk_resident(\n"
        "                            self.topk_indices_buffer[rows],\n"
        "                            swa_metadata.token_to_req_indices[rows],\n"
        "                            compressed_metadata.block_table,\n"
        "                            blk_size,\n"
        "                            swa_metadata.is_valid_token[rows],\n"
        "                        )\n"
        "                        compressed_cache = offload_mgr.layers[self.kv_source_layer_id].gpu_slab\n"
        "                        if topk_cache is not None and cache_key is not None:\n"
        "                            topk_cache[cache_key] = (\n"
        "                                compressed_cache,\n"
        "                                compressed_indices,\n"
        "                                compressed_lens,\n"
        "                            )\n"
        "                    elif is_decode_seg:\n"
        "                        compressed_cache, compressed_indices, compressed_lens = (\n"
        "                            offload_mgr.resolve_and_fetch_decode(\n",
    ),
])

# ---- model_state.py: per-step CPU inputs -----------------------------------
edit(VLLM / "models/deepseek_v41/nvidia/model_state.py", [
    (
        "                req_ids=input_batch.req_ids[: input_batch.num_reqs],\n            )\n",
        "                req_ids=input_batch.req_ids[: input_batch.num_reqs],\n"
        "                idx_mapping_np=input_batch.idx_mapping_np,  # uni1\n"
        "                nct_np=req_states.num_computed_tokens_np,\n"
        "            )\n",
    ),
])

# ---- model runner: block-id events -----------------------------------------
HK = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.host_kv_offload"
edit(VLLM / "v1/worker/gpu/model_runner.py", [
    (
        "            self.block_tables.append_block_ids(\n"
        "                req_index, new_req_data.block_ids, overwrite=True\n"
        "            )\n",
        "            self.block_tables.append_block_ids(\n"
        "                req_index, new_req_data.block_ids, overwrite=True\n"
        "            )\n"
        "            _uni1_hooks()[0](req_index, new_req_data, self.block_tables.block_sizes)\n",
    ),
    (
        "                self.block_tables.append_block_ids(\n"
        "                    req_index, req_new_block_ids, overwrite=False\n"
        "                )\n",
        "                self.block_tables.append_block_ids(\n"
        "                    req_index, req_new_block_ids, overwrite=False\n"
        "                )\n"
        "                _uni1_hooks()[1](req_index, req_new_block_ids, self.block_tables.block_sizes)\n",
    ),
    (
        "        req_idx = self.req_states.remove_request(req_id)\n"
        "        if req_idx is None:\n"
        "            return False\n",
        "        req_idx = self.req_states.remove_request(req_id)\n"
        "        if req_idx is None:\n"
        "            return False\n"
        "        _uni1_hooks()[2](req_idx)\n",
    ),
    (
        "        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(\n"
        "            self.cudagraph_manager,\n",
        "        # uni: a step with a request outside the resident region takes a graph\n"
        "        # of the second set (keyed num_active_loras=-1), else no graph.\n"
        "        _uni_variant = (not is_profile) and bool(_uni1_hooks()[3]())\n"
        "        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(\n"
        "            self.cudagraph_manager,\n",
    ),
    (
        "            need_eager=is_profile or skip_compiled,\n"
        "            num_active_loras=num_active_loras,\n",
        "            need_eager=is_profile or skip_compiled,\n"
        "            num_active_loras=(-1 if _uni_variant else num_active_loras),\n",
    ),
    (
        "            allow_skip_drafts=scheduler_output.skip_drafts,\n"
        "        )\n",
        "            allow_skip_drafts=scheduler_output.skip_drafts,\n"
        "        )\n"
        "        if _uni_variant and batch_desc.num_active_loras < 0 and batch_desc.cg_mode != CUDAGraphMode.FULL:\n"
        "            batch_desc = __import__(\"dataclasses\").replace(batch_desc, num_active_loras=num_active_loras)\n",
    ),
    (
        "    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:\n"
        "        finished_req_ids = scheduler_output.finished_req_ids\n",
        "    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:\n"
        "        _uni1_hooks()[4](scheduler_output)\n"
        "        finished_req_ids = scheduler_output.finished_req_ids\n",
    ),
])

# ---- scheduler output: clock for the promotion policy -----------------------
edit(VLLM / "v1/core/sched/output.py", [
    (
        "from dataclasses import dataclass, field\n",
        "import time\nfrom dataclasses import dataclass, field\n",
    ),
    (
        "    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None\n",
        "    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None\n"
        "\n"
        "    # uni: scheduler clock (seconds); every rank receives the same value.\n"
        "    uni_now: float = field(default_factory=time.monotonic)\n",
    ),
])

# ---- scheduler: sub-block prefix hits for the Indexer group (opt-in) --------
# VLLM_DSV41_UNI_SUBBLOCK_HITS=<tokens> (e.g. 128): prefix hits may end every <tokens> inside
# an Indexer block; the hit's last page is a private copy (the fork's Mamba partial-hit path,
# opened for a full-attention group), and a finished request registers the end of its text.
edit(VLLM / "v1/core/kv_cache_utils.py", [
    (
        "def partial_hash_hits_enabled(\n",
        "def _uni_subblock_unit() -> int:\n"
        "    if os.environ.get(\"VLLM_DSV41_HOST_KV_OFFLOAD\", \"0\") != \"1\":\n"
        "        return 0\n"
        "    return int(os.environ.get(\"VLLM_DSV41_UNI_SUBBLOCK_HITS\", \"0\") or 0)\n"
        "\n\n"
        "def _uni_subblock_group(kv_cache_groups, hash_block_size: int, dcp_world_size: int) -> bool:\n"
        "    \"\"\"uni: a prefix-cacheable full-attention group with blocks larger than the hash block.\"\"\"\n"
        "    if _uni_subblock_unit() <= 0 or dcp_world_size != 1:\n"
        "        return False\n"
        "    return any(\n"
        "        group.prefix_cacheable\n"
        "        and getattr(group.manager_cls, \"supports_fine_grained_hash_lookup\", False)\n"
        "        and group.block_size > hash_block_size\n"
        "        for group in kv_cache_groups\n"
        "    )\n"
        "\n\n"
        "def partial_hash_hits_enabled(\n",
    ),
    (
        "        for group in kv_cache_groups\n"
        "    ):\n"
        "        return False\n"
        "    if manager_classes is None:\n"
        "        return True\n",
        "        for group in kv_cache_groups\n"
        "    ) and not _uni_subblock_group(kv_cache_groups, hash_block_size, dcp_world_size):\n"
        "        return False\n"
        "    if manager_classes is None:\n"
        "        return True\n",
    ),
    (
        "    requested = cache_config.prefix_match_unit\n",
        "    requested = cache_config.prefix_match_unit\n"
        "    if requested is None and _uni_subblock_unit() > 0:\n"
        "        requested = _uni_subblock_unit()\n",
    ),
])
edit(VLLM / "v1/core/single_type_kv_cache_manager.py", [
    (
        "    ) -> None:\n"
        "        super().cache_blocks(\n"
        "            request,\n"
        "            num_tokens,\n"
        "            retention_interval=retention_interval,\n"
        "            replay_boundaries=replay_boundaries,\n"
        "        )\n"
        "        hash_block_size = self.block_pool.hash_block_size\n"
        "        if self.block_size == hash_block_size:\n"
        "            return\n"
        "        self._cache_partial_tail_block(request, num_tokens)\n",
        "    ) -> None:\n"
        "        uni_pre = self.num_cached_block.get(request.request_id, 0)\n"
        "        super().cache_blocks(\n"
        "            request,\n"
        "            num_tokens,\n"
        "            retention_interval=retention_interval,\n"
        "            replay_boundaries=replay_boundaries,\n"
        "        )\n"
        "        hash_block_size = self.block_pool.hash_block_size\n"
        "        if self.block_size == hash_block_size:\n"
        "            return\n"
        "        if _uni_subblock_hits():\n"
        "            self._uni_cache_fine(request, uni_pre)\n"
        "            return\n"
        "        self._cache_partial_tail_block(request, num_tokens)\n",
    ),
    (
        "    def _cache_partial_tail_block(\n"
        "        self,\n"
        "        request: Request,\n"
        "        num_tokens: int,\n"
        "    ) -> None:\n",
        "    def cache_blocks_on_free(self, request: Request) -> None:\n"
        "        \"\"\"uni: register what the request computed up to its end, so the next\n"
        "        turn of the conversation hits up to it (sub-block prefix hits).\"\"\"\n"
        "        if not _uni_subblock_hits() or not self.enable_caching:\n"
        "            return\n"
        "        if self.block_size != self.block_pool.hash_block_size:\n"
        "            self._uni_cache_fine(request, None)\n"
        "        self.__dict__.setdefault(\"_uni_fine_done\", {}).pop(request.request_id, None)\n"
        "\n"
        "    def _uni_cache_fine(self, request: Request, num_cached_before: int | None) -> None:\n"
        "        \"\"\"uni: make every hash boundary inside a block a prefix-cache entry\n"
        "        (as the stock 128-token blocks do), for tokens whose KV is written:\n"
        "        computed in an earlier step and confirmed.  A hit that ends on such\n"
        "        a boundary gets a private copy of the block (copy-on-write).\"\"\"\n"
        "        hash_block_size = self.block_pool.hash_block_size\n"
        "        block_size = self.block_size\n"
        "        if self.cache_hit_alignment_tokens != hash_block_size:\n"
        "            return\n"
        "        done = self.__dict__.setdefault(\"_uni_fine_done\", {})\n"
        "        request_id = request.request_id\n"
        "        cur = done.get(request_id)\n"
        "        if cur is None:\n"
        "            if num_cached_before is None:\n"
        "                return\n"
        "            # first call (admission step): the copy of a partial hit runs in\n"
        "            # this step, so nothing of this request is registered yet\n"
        "            done[request_id] = num_cached_before * block_size\n"
        "            return\n"
        "        written = max(0, request.num_computed_tokens - getattr(request, \"num_in_flight_tokens\", 0))\n"
        "        end = min(written, len(request.block_hashes) * hash_block_size)\n"
        "        end -= end % hash_block_size\n"
        "        if end <= cur:\n"
        "            return\n"
        "        blocks = self.req_to_blocks.get(request_id)\n"
        "        if not blocks:\n"
        "            return\n"
        "        for boundary in range(cur + hash_block_size, end + 1, hash_block_size):\n"
        "            if boundary % block_size == 0:\n"
        "                continue  # the block's own hash\n"
        "            block_idx = boundary // block_size\n"
        "            if block_idx >= len(blocks):\n"
        "                break\n"
        "            if blocks[block_idx].is_null:\n"
        "                continue\n"
        "            self.block_pool.cache_partial_block(\n"
        "                request=request,\n"
        "                block=blocks[block_idx],\n"
        "                num_tokens=boundary,\n"
        "                kv_cache_group_id=self.kv_cache_group_id,\n"
        "                block_size=block_size,\n"
        "            )\n"
        "        done[request_id] = end\n"
        "\n"
        "    def _cache_partial_tail_block(\n"
        "        self,\n"
        "        request: Request,\n"
        "        num_tokens: int,\n"
        "    ) -> None:\n",
    ),
])
smt = VLLM / "v1/core/single_type_kv_cache_manager.py"
smt.write_text(smt.read_text(encoding="utf-8").rstrip("\n") + """


_UNI_SUBBLOCK_HITS = None


def _uni_subblock_hits() -> bool:
    \"\"\"uni: VLLM_DSV41_UNI_SUBBLOCK_HITS=<tokens> with the DSV41 host KV pool.\"\"\"
    global _UNI_SUBBLOCK_HITS
    if _UNI_SUBBLOCK_HITS is None:
        import os

        _UNI_SUBBLOCK_HITS = (
            os.environ.get("VLLM_DSV41_HOST_KV_OFFLOAD", "0") == "1"
            and int(os.environ.get("VLLM_DSV41_UNI_SUBBLOCK_HITS", "0") or 0) > 0
        )
    return _UNI_SUBBLOCK_HITS
""", encoding="utf-8")

# Block pool: with sub-block hits a block keeps the entries of its shorter boundaries
# when a longer one or the block's own hash is registered (attention KV stays valid).
edit(VLLM / "v1/core/block_pool.py", [
    (
        "        if replace_existing_hashes:\n"
        "            removed_hashes = self._remove_cached_block_hashes(block)\n",
        "        uni_kept: list = []\n"
        "        if replace_existing_hashes:\n"
        "            removed_hashes = self._remove_cached_block_hashes(block)\n",
    ),
    (
        "            and block.block_hash_num_tokens < num_hash_blocks * self.hash_block_size\n"
        "        ):\n"
        "            removed_hashes = self._remove_cached_block_hashes(block)\n"
        "            self._emit_block_removed_events(removed_hashes)\n"
        "        self._insert_block_hash(\n"
        "            block_hash_with_group_id,\n"
        "            block,\n"
        "            num_tokens=num_hash_blocks * self.hash_block_size,\n"
        "        )\n",
        "            and block.block_hash_num_tokens < num_hash_blocks * self.hash_block_size\n"
        "        ):\n"
        "            removed_hashes = self._remove_cached_block_hashes(block)\n"
        "            if _uni_keep_partial():\n"
        "                uni_kept = removed_hashes\n"
        "            else:\n"
        "                self._emit_block_removed_events(removed_hashes)\n"
        "        self._insert_block_hash(\n"
        "            block_hash_with_group_id,\n"
        "            block,\n"
        "            num_tokens=num_hash_blocks * self.hash_block_size,\n"
        "        )\n"
        "        for kept_hash in uni_kept:\n"
        "            self._insert_block_hash(kept_hash, block, num_tokens=None)\n",
    ),
    (
        "                removed_hashes = self._remove_cached_block_hashes(blk)\n"
        "                self._emit_block_removed_events(removed_hashes)\n"
        "            self._insert_block_hash(\n"
        "                block_hash_with_group_id,\n"
        "                blk,\n"
        "                num_tokens=num_hash_tokens,\n"
        "            )\n",
        "                removed_hashes = self._remove_cached_block_hashes(blk)\n"
        "                if _uni_keep_partial():\n"
        "                    for kept_hash in removed_hashes:\n"
        "                        uni_keep.append((kept_hash, blk))\n"
        "                else:\n"
        "                    self._emit_block_removed_events(removed_hashes)\n"
        "            self._insert_block_hash(\n"
        "                block_hash_with_group_id,\n"
        "                blk,\n"
        "                num_tokens=num_hash_tokens,\n"
        "            )\n"
        "            while uni_keep:\n"
        "                kept_hash, kept_blk = uni_keep.pop()\n"
        "                self._insert_block_hash(kept_hash, kept_blk, num_tokens=None)\n",
    ),
    (
        "        for i, blk in enumerate(new_full_blocks):\n",
        "        uni_keep: list = []\n"
        "        for i, blk in enumerate(new_full_blocks):\n",
    ),
])
bp = VLLM / "v1/core/block_pool.py"
bp.write_text(bp.read_text(encoding="utf-8").rstrip("\n") + """


_UNI_KEEP_PARTIAL = None


def _uni_keep_partial() -> bool:
    global _UNI_KEEP_PARTIAL
    if _UNI_KEEP_PARTIAL is None:
        import os

        _UNI_KEEP_PARTIAL = (
            os.environ.get("VLLM_DSV41_HOST_KV_OFFLOAD", "0") == "1"
            and int(os.environ.get("VLLM_DSV41_UNI_SUBBLOCK_HITS", "0") or 0) > 0
        )
    return _UNI_KEEP_PARTIAL
""", encoding="utf-8")

# ---- CUDA graphs: second (resolve-path) decode set --------------------------
edit(VLLM / "v1/worker/gpu/cudagraph_utils.py", [
    (
        "@dataclass(frozen=True)\nclass BatchExecutionDescriptor:\n",
        "# uni: True while a graph of the second set (num_active_loras == -1) is warmed\n"
        "# up or captured; the DSV41 host KV pool then takes its resolve read path.\n"
        "UNI_VARIANT_CAPTURE = False\n\n\n"
        "@dataclass(frozen=True)\nclass BatchExecutionDescriptor:\n",
    ),
    (
        "                if sdesc not in decode_descs:\n"
        "                    decode_descs.append(sdesc)\n",
        "                if sdesc not in decode_descs:\n"
        "                    decode_descs.append(sdesc)\n"
        "            raw_var = os.environ.get(\"VLLM_DSV41_UNI_VARIANT_GRAPHS\", \"\").strip()\n"
        "            if (\n"
        "                raw_var\n"
        "                and raw_var.lower() not in (\"0\", \"off\", \"none\")\n"
        "                and os.environ.get(\"VLLM_DSV41_HOST_KV_OFFLOAD\", \"0\") == \"1\"\n"
        "                and int(os.environ.get(\"VLLM_DSV41_UNI_RESIDENT_TOKENS\", \"0\") or 0) > 0\n"
        "                and (os.environ.get(\"VLLM_DSV41_UNI_DECODE\", \"auto\") or \"auto\") == \"auto\"\n"
        "            ):\n"
        "                # uni: graphs with the resolve read path for steps with a request\n"
        "                # outside the resident region, keyed num_active_loras=-1.\n"
        "                for clause in raw_var.split(\";\"):\n"
        "                    if \":\" not in clause:\n"
        "                        continue\n"
        "                    r_part, w_part = clause.split(\":\", 1)\n"
        "                    v_widths: list[int] = []\n"
        "                    for tok in w_part.split(\",\"):\n"
        "                        tok = tok.strip()\n"
        "                        if \"-\" in tok:\n"
        "                            lo_s, hi_s = tok.split(\"-\", 1)\n"
        "                            v_widths.extend(range(int(lo_s), int(hi_s) + 1))\n"
        "                        elif tok:\n"
        "                            v_widths.append(int(tok))\n"
        "                    for reqs in (int(x) for x in r_part.split(\",\") if x.strip()):\n"
        "                        for width in v_widths:\n"
        "                            rows = reqs * width\n"
        "                            if (\n"
        "                                reqs > self.max_num_reqs\n"
        "                                or not 1 <= width <= self.decode_query_len\n"
        "                                or rows > decode_max_tokens\n"
        "                            ):\n"
        "                                continue\n"
        "                            vdesc = BatchExecutionDescriptor(\n"
        "                                cg_mode=decode_mode,\n"
        "                                num_tokens=rows,\n"
        "                                num_reqs=reqs,\n"
        "                                uniform_token_count=width,\n"
        "                                num_active_loras=-1,\n"
        "                            )\n"
        "                            if vdesc not in decode_descs:\n"
        "                                decode_descs.append(vdesc)\n",
    ),
    (
        "                for desc in descs:\n"
        "                    # Prepare inputs and get forward function\n",
        "                for desc in descs:\n"
        "                    globals()[\"UNI_VARIANT_CAPTURE\"] = desc.num_active_loras < 0\n"
        "                    # Prepare inputs and get forward function\n",
    ),
    (
        "        self._graphs_captured = True\n",
        "        globals()[\"UNI_VARIANT_CAPTURE\"] = False\n"
        "        self._graphs_captured = True\n",
    ),
])
mr = VLLM / "v1/worker/gpu/model_runner.py"
mr.write_text(mr.read_text(encoding="utf-8").rstrip("\n") + f'''


_UNI1_HOOKS = None


def _uni1_hooks():
    """uni1: block-id events for the DSV41 resident region (no-ops for other setups)."""
    global _UNI1_HOOKS
    if _UNI1_HOOKS is None:
        try:
            from {HK} import (
                uni_hook_add,
                uni_hook_append,
                uni_hook_need_eager,
                uni_hook_remove,
                uni_hook_tick,
            )

            _UNI1_HOOKS = (
                uni_hook_add, uni_hook_append, uni_hook_remove, uni_hook_need_eager, uni_hook_tick,
            )
        except Exception:  # model family without the host KV pool
            _noop = lambda *a, **k: None  # noqa: E731
            _UNI1_HOOKS = (_noop, _noop, _noop, _noop, _noop)
    return _UNI1_HOOKS
''', encoding="utf-8")

# ---- KV offload tier with the host rows (M3) -----------------------------------
# One tier row = Indexer page (GPU) + the compressed-KV rows of the same block id
# (host pool / resident region).  VLLM_DSV41_UNI_TIER_ROW_BYTES=<bytes of rows per block>.
OFFL = VLLM / "distributed/kv_transfer/kv_connector/v1/offloading"
edit(OFFL / "config.py", [
    (
        "        total_gpu_kv_bytes = kv_cache_config.kv_cache_tensors[0].size\n"
        "        worker_kv_bytes_per_block = total_gpu_kv_bytes // kv_cache_config.num_blocks\n",
        "        total_gpu_kv_bytes = kv_cache_config.kv_cache_tensors[0].size\n"
        "        worker_kv_bytes_per_block = total_gpu_kv_bytes // kv_cache_config.num_blocks\n"
        "        worker_kv_bytes_per_block += _uni_tier_row_bytes()\n",
    ),
])
cf = OFFL / "config.py"
cf.write_text(cf.read_text(encoding="utf-8").rstrip("\n") + """


def _uni_tier_row_bytes() -> int:
    \"\"\"uni: bytes of compressed-KV host rows stored with each tier block
    (VLLM_DSV41_UNI_TIER_ROW_BYTES, only with the DSV41 host KV pool).\"\"\"
    import os

    if os.environ.get("VLLM_DSV41_HOST_KV_OFFLOAD", "0") != "1":
        return 0
    return max(0, int(os.environ.get("VLLM_DSV41_UNI_TIER_ROW_BYTES", "0") or 0))
""", encoding="utf-8")

edit(OFFL / "worker.py", [
    (
        "            self._init_worker(\n"
        "                CanonicalKVCaches(\n"
        "                    [CanonicalKVCacheTensor(packed_tensor, block_stride)],\n"
        "                    [[CanonicalKVCacheRef(0, block_stride)] for _ in selected_groups],\n"
        "                )\n"
        "            )\n"
        "            return\n",
        "            uni_tensors, uni_refs = _uni_tier_host_tensors(self.spec, len(selected_groups))\n"
        "            self._init_worker(\n"
        "                CanonicalKVCaches(\n"
        "                    [CanonicalKVCacheTensor(packed_tensor, block_stride)] + uni_tensors,\n"
        "                    [\n"
        "                        [CanonicalKVCacheRef(0, block_stride)] + list(uni_refs)\n"
        "                        for _ in selected_groups\n"
        "                    ],\n"
        "                )\n"
        "            )\n"
        "            return\n",
    ),
    (
        "        canonical_kv_caches = CanonicalKVCaches(\n"
        "            tensors=block_tensors,\n"
        "            group_data_refs=group_data_refs,\n"
        "        )\n",
        "        _uni_tier_host_tensors(self.spec, 0)  # host KV pool: packed layout only\n"
        "        canonical_kv_caches = CanonicalKVCaches(\n"
        "            tensors=block_tensors,\n"
        "            group_data_refs=group_data_refs,\n"
        "        )\n",
    ),
])
wf = OFFL / "worker.py"
wf.write_text(wf.read_text(encoding="utf-8").rstrip("\n") + """


def _uni_tier_host_tensors(spec, num_groups: int):
    \"\"\"uni: the compressed-KV rows of each block (DSV41 host KV pool) as extra
    tier tensors, one per source layer, so that a tier row holds everything a
    block needs.  Without the host pool: nothing.  With it, anything that
    would store Indexer pages without their rows refuses to start.\"\"\"
    import os

    if os.environ.get("VLLM_DSV41_HOST_KV_OFFLOAD", "0") != "1":
        return [], []
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.host_kv_offload import (  # noqa: E501
        get_host_kv_offload_manager,
    )

    want = int(os.environ.get("VLLM_DSV41_UNI_TIER_ROW_BYTES", "0") or 0)
    mgr = get_host_kv_offload_manager()
    extra = getattr(spec, "extra_config", None) or {}
    problem = None
    if mgr is None or getattr(mgr, "uni", None) is None:
        problem = "the resident region (VLLM_DSV41_UNI_RESIDENT_TOKENS) is not active"
    elif want <= 0:
        problem = "VLLM_DSV41_UNI_TIER_ROW_BYTES is not set"
    elif num_groups != 1:
        problem = f"{num_groups} offloaded KV groups in a packed layout (need exactly 1)"
    elif extra.get("sync_load_budget_bytes"):
        problem = "sync_load_budget_bytes is set (loads must be asynchronous)"
    elif int(getattr(spec, "blocks_per_chunk", 1)) != 1:
        problem = "blocks_per_chunk != 1"
    if problem is not None:
        raise RuntimeError(
            "DSV41 host KV pool with a KV offload tier: " + problem
            + ". A tier row must hold the compressed-KV rows of its block; refusing to start."
        )
    views = mgr.uni_tier_tensors()
    got = sum(int(v.shape[1]) for v in views)
    if got != want:
        raise RuntimeError(
            f"VLLM_DSV41_UNI_TIER_ROW_BYTES={want}, but the host rows of one block are {got} bytes"
        )
    logger.info(
        "uni: KV offload tier rows carry %d bytes of host rows per block (%d source layers)",
        got, len(views),
    )
    return (
        [CanonicalKVCacheTensor(v, int(v.shape[1])) for v in views],
        [CanonicalKVCacheRef(i + 1, int(v.shape[1])) for i, v in enumerate(views)],
    )
""", encoding="utf-8")

GW = VLLM / "v1/kv_offload/cpu/gpu_worker.py"
edit(GW, [
    (
        "        # list of pinned descriptor buffer sets available for re-use\n"
        "        self._buffer_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []\n",
        "        # list of pinned descriptor buffer sets available for re-use\n"
        "        self._buffer_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []\n"
        "        # uni: tensor idx -> (base address, block stride) of the host-row tensors,\n"
        "        # and the (tensor idx, block ids, cpu chunk ids) of the transfer being built\n"
        "        self._uni_host: dict[int, tuple[int, int]] = {}\n"
        "        self._uni_pending: list = []\n"
        "        self._uni_fail = False  # a block of the store being built has no committed slab slot\n"
        "        self._uni_slab_ops = False  # the store being built reads slab slots\n",
    ),
    (
        "        num_bytes = 0\n"
        "        for d, data_ref in enumerate(self.layer_refs_per_group[g_idx]):\n"
        "            t_idx = data_ref.tensor_idx\n"
        "            end_idx = op_idx + group_size\n"
        "\n"
        "            ptr_start = dev_ptr_offset + d * group_size\n",
        "        num_bytes = 0\n"
        "        for d, data_ref in enumerate(self.layer_refs_per_group[g_idx]):\n"
        "            t_idx = data_ref.tensor_idx\n"
        "            if t_idx in self._uni_host:\n"
        "                # uni: host rows of the block; copied by _uni_copy_rows(), not by the batch\n"
        "                base, stride = self._uni_host[t_idx]\n"
        "                p0 = dev_ptr_offset + d * group_size\n"
        "                assert cpu_skip_count == 0 and len(cpu_block_ids) >= group_size\n"
        "                uni_blocks = ((device_ptrs.ptrs[p0 : p0 + group_size] - np.uint64(base)) // np.uint64(stride)).astype(np.int64)\n"
        "                if self.gpu_to_cpu:\n"
        "                    if getattr(self, \"_hkv_store_off\", False):\n"
        "                        continue\n"
        "                    uni_mode, slab_ptrs = _uni_mgr().uni_tier_store_plan(list(self._uni_host).index(t_idx), uni_blocks)\n"
        "                    if uni_mode == \"skip\":\n"
        "                        self._uni_fail = True  # rows not readable in order yet: failed store, submitted again\n"
        "                        continue\n"
        "                    if uni_mode == \"slab\" and _UNI_TIER_STORE_BATCH:\n"
        "                        # rows: slab slot -> tier row, in the same batch as the Indexer page\n"
        "                        end_idx = op_idx + group_size\n"
        "                        all_src[op_idx:end_idx] = slab_ptrs\n"
        "                        compute_sub_block_ptrs(\n"
        "                            cpu_block_ids,\n"
        "                            self.blocks_per_chunk,\n"
        "                            all_dst[op_idx:end_idx],\n"
        "                            self.cpu_tensors[t_idx],\n"
        "                            skip_count=cpu_skip_count,\n"
        "                        )\n"
        "                        all_sizes[op_idx:end_idx] = data_ref.page_size_bytes\n"
        "                        num_bytes += group_size * data_ref.page_size_bytes\n"
        "                        if _UNI_VERIFY:\n"
        "                            _uni_mgr().uni_verify_note(\n"
        "                                list(self._uni_host).index(t_idx), uni_blocks, np.asarray(all_dst[op_idx:end_idx]).tolist()\n"
        "                            )\n"
        "                        op_idx = end_idx\n"
        "                        self._uni_slab_ops = True\n"
        "                        continue\n"
        "                self._uni_pending.append((\n"
        "                    t_idx,\n"
        "                    uni_blocks,\n"
        "                    np.array(cpu_block_ids[:group_size], dtype=np.int64),\n"
        "                ))\n"
        "                continue\n"
        "            end_idx = op_idx + group_size\n"
        "\n"
        "            ptr_start = dev_ptr_offset + d * group_size\n",
    ),
    (
        "        if getattr(self, \"_hkv_store_off\", False):\n"
        "            op_idx = 0  # hkv16: another rank writes this shared row\n"
        "            num_transfer_bytes = 0\n",
        "        if getattr(self, \"_hkv_store_off\", False):\n"
        "            op_idx = 0  # hkv16: another rank writes this shared row\n"
        "            num_transfer_bytes = 0\n"
        "        uni_failed, self._uni_fail = self._uni_fail, False\n"
        "        uni_slab_ops, self._uni_slab_ops = self._uni_slab_ops, False\n"
        "        if uni_failed:\n"
        "            # uni: reported as a failed store; nothing is written for this job\n"
        "            op_idx = 0\n"
        "            num_transfer_bytes = 0\n"
        "            uni_slab_ops = False\n"
        "            self._uni_pending = []\n"
        "        if self._uni_pending:\n"
        "            # before stream.wait_stream() below: the job's end event covers these copies\n"
        "            self._uni_copy_rows()\n",
    ),
    (
        "    def _filter_writer_blocks(\n",
        "    def _uni_copy_rows(self) -> None:\n"
        "        \"\"\"uni: copy the compressed-KV rows of the transferred blocks between the\n"
        "        DSV41 host pool / resident region and the tier rows (see uni_resident.py).\n"
        "        Stores run on the writer rank only, loads on every rank.\"\"\"\n"
        "        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.host_kv_offload import (  # noqa: E501\n"
        "            get_host_kv_offload_manager,\n"
        "        )\n"
        "\n"
        "        pending, self._uni_pending = self._uni_pending, []\n"
        "        mgr = get_host_kv_offload_manager()\n"
        "        assert mgr is not None and mgr.uni is not None\n"
        "        order = list(self._uni_host)\n"
        "        per_t: dict[int, list] = {t: [] for t in order}\n"
        "        for t_idx, blocks, chunks in pending:\n"
        "            per_t[t_idx].append((blocks, chunks))\n"
        "        if self.gpu_to_cpu and getattr(self, \"_hkv_store_off\", False):\n"
        "            return\n"
        "        first = per_t[order[0]]\n"
        "        for part, (blocks, chunks) in enumerate(first):\n"
        "            for t in order[1:]:\n"
        "                assert np.array_equal(per_t[t][part][0], blocks)\n"
        "            for i in range(len(blocks)):\n"
        "                c = int(chunks[i])\n"
        "                views = [self.cpu_tensors[t][c].view(torch.uint8) for t in order]\n"
        "                if self.gpu_to_cpu:\n"
        "                    mgr.uni_tier_store(int(blocks[i]), views)\n"
        "                else:\n"
        "                    mgr.uni_tier_load(int(blocks[i]), views)\n"
        "\n"
        "    def _filter_writer_blocks(\n",
    ),
    (
        "                num_bytes=num_transfer_bytes,\n"
        "                batch_src=batch_src,\n"
        "                batch_dst=batch_dst,\n"
        "                batch_sizes=batch_sizes,\n"
        "            )\n"
        "        )\n"
        "\n"
        "        # success\n"
        "        return True\n",
        "                num_bytes=num_transfer_bytes,\n"
        "                batch_src=batch_src,\n"
        "                batch_dst=batch_dst,\n"
        "                batch_sizes=batch_sizes,\n"
        "                failed=uni_failed,\n"
        "            )\n"
        "        )\n"
        "        if uni_slab_ops:\n"
        "            # uni: this batch reads slab slots.  Everything issued on the compute stream\n"
        "            # from here on (commit copies, loads into the resident region, the next\n"
        "            # forward) runs after it; the CPU does not wait.\n"
        "            current_platform.current_stream().wait_event(end_event)\n"
        "\n"
        "        # success\n"
        "        return True\n",
    ),
    (
        "        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)\n"
        "        return self._store_handler.transfer_async(job_id, device_ptrs, dst_spec)\n",
        "        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)\n"
        "        if not self._store_handler._uni_host:\n"
        "            return self._store_handler.transfer_async(job_id, device_ptrs, dst_spec)\n"
        "        t0 = time.perf_counter()\n"
        "        ok = self._store_handler.transfer_async(job_id, device_ptrs, dst_spec)\n"
        "        _uni_mgr()._uni_acc[\"tier_ms\"] += (time.perf_counter() - t0) * 1e3\n"
        "        return ok\n",
    ),
    (
        "        self._load_handler = make_handler(gpu_to_cpu=False)\n"
        "        # Own stream, so expedited loads do not queue behind regular loads.\n"
        "        self._expedited_load_handler = make_handler(gpu_to_cpu=False)\n",
        "        self._load_handler = make_handler(gpu_to_cpu=False)\n"
        "        # Own stream, so expedited loads do not queue behind regular loads.\n"
        "        self._expedited_load_handler = make_handler(gpu_to_cpu=False)\n"
        "        # uni: CPU-side canonical tensors are the host rows of the DSV41 host KV pool\n"
        "        uni_host = {\n"
        "            t_idx: (int(kt.tensor.data_ptr()), int(kt.tensor.stride(0)))\n"
        "            for t_idx, kt in enumerate(kv_caches.tensors)\n"
        "            if kt.tensor.device.type == \"cpu\" and current_platform.is_cuda()\n"
        "        }\n"
        "        if uni_host:\n"
        "            assert blocks_per_chunk == 1 and not canonical_layout\n"
        "            for handler in (self._store_handler, self._load_handler, self._expedited_load_handler):\n"
        "                handler._uni_host = uni_host\n",
    ),
])

GW.write_text(GW.read_text(encoding="utf-8").rstrip("\n") + """


# uni: how the writer rank copies the compressed-KV rows of a stored block into the tier row.
# batch (default): slab slot -> tier row in the job's batched copy on the transfer stream.
# torch: one tensor copy per source layer on the compute stream (comparison path).
_UNI_TIER_STORE_BATCH = os.environ.get("VLLM_DSV41_UNI_TIER_STORE", "batch") != "torch"
# 1 (tests only): compare every tier row with the host pool rows of its block (uni_resident.py).
_UNI_VERIFY = os.environ.get("VLLM_DSV41_UNI_VERIFY", "0") == "1"


def _uni_mgr():
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.host_kv_offload import (  # noqa: E501
        get_host_kv_offload_manager,
    )

    mgr = get_host_kv_offload_manager()
    assert mgr is not None and mgr.uni is not None
    return mgr
""", encoding="utf-8")

print("uni1 patch complete")
