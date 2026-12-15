"""uni1 end-to-end check of the manager code on CPU.

The real patched DSV41HostKVOffloadManager runs with CPU tensors.  Only the GPU
kernels are replaced by reference implementations (store, translate, host row
gather); streams and host pinning are stubbed.  A model scheduler drives
requests with prefix hits, prefill chunks and decode steps; every read path
(resident translate, hybrid gather, per-request page table / host pool) is
compared with the records that were written.
"""
import atexit
import os
import random
import shutil
import sys
import tempfile
import types

import numpy as np
import torch

T = 512
R_BLOCKS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
os.environ["VLLM_DSV41_HOST_KV_OFFLOAD"] = "1"
os.environ["VLLM_DSV41_UNI_RESIDENT_TOKENS"] = str(R_BLOCKS * T)
os.environ["VLLM_DSV41_HOST_KV_STATS"] = "0"
os.environ["VLLM_DSV41_UNI_MIN_SLOTS"] = "1"

import triton as real_triton  # noqa: E402
import triton.language as real_tl  # noqa: E402
import vllm.triton_utils as tu  # noqa: E402

tu.triton, tu.tl = real_triton, real_tl
torch.cuda.Stream = lambda device=None: object()
torch.cuda.Event = lambda: object()
torch.cuda.is_current_stream_capturing = lambda: False

from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (  # noqa: E402
    host_kv_offload as hko,
    quantize as q,
    uni_resident as ur,
)
import vllm.models.deepseek_v41.common.ops as ops  # noqa: E402

# The pool file of this test has 76 MiB; /dev/shm has only 64 MiB during a docker build. Use a temporary directory then.
POOL_DIR = "/dev/shm"
if shutil.disk_usage(POOL_DIR).free < 128 << 20:
    POOL_DIR = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, POOL_DIR, ignore_errors=True)
    _isdir = os.path.isdir
    os.path.isdir = lambda p: p != "/dev/shm" and _isdir(p)
    tempfile.tempdir = POOL_DIR
else:
    atexit.register(lambda f=f"{POOL_DIR}/vllm_dsv41_host_kv_{os.getpid()}.bin": os.path.exists(f) and os.unlink(f))

hko.pin_tensor = lambda t: None
hko.unpin_tensor = lambda t: None
REC = 288


def ref_topk(topk, t2r, bt, bs, valid, res=None):
    v = topk >= 0
    loc = topk.clamp(min=0).long()
    blk = bt[t2r.long()[:, None].expand_as(topk), loc // bs].long()
    if res is not None:
        blk = res[blk].long()
    out = torch.where(v, blk * bs + loc % bs, torch.full_like(loc, -1)).to(topk.dtype)
    return out, torch.where(valid, v.sum(1), torch.zeros_like(v.sum(1))).to(torch.int32)


def ref_store(latent, positions, slot_mapping, cos_sin, ratio, slab, res):
    spb = slab.shape[1]
    for i in range(slot_mapping.numel()):
        slot = int(slot_mapping[i]); pos = int(positions[i])
        if slot < 0 or (pos + 1) % ratio != 0:
            continue
        hb = slot // spb
        r = int(res[hb]) if 0 < hb < res.numel() else 0
        if r > 0:
            slab[r, slot % spb, :8] = torch.tensor(list(np.int64(int(latent[i])).tobytes()), dtype=torch.uint8)


def ref_gather(host_cache, dst_slab, miss_h, miss_d, miss_c):
    dst = dst_slab.view(-1, REC)
    for r in range(miss_h.shape[0]):
        c = int(miss_c[r])
        if c > 0:
            dst[miss_d[r, :c].long()] = host_cache[miss_h[r, :c].long()]


ur.compute_global_topk_uni = lambda a, b, c, d, e, res: ref_topk(a, b, c, d, e, res)
ops.compute_global_topk_indices_and_lens = lambda a, b, c, d, e: ref_topk(a, b, c, d, e)
q.store_compressed_records_uni = ref_store
try:
    torch.ops._C_cache_ops = types.SimpleNamespace(hisparse_gather_compact=ref_gather)
except Exception:
    setattr(torch.ops, "_C_cache_ops", types.SimpleNamespace(hisparse_gather_compact=ref_gather))

MAXR, NB, MAXLEN = 4, 360, 12 * T
specs = [
    hko.SourceLayerSpec(layer_id=2, compress_ratio=2, block_size=T, hot_slots_per_req=4096),
    hko.SourceLayerSpec(layer_id=20, compress_ratio=1, block_size=T, hot_slots_per_req=4096),
]
mgr = hko.DSV41HostKVOffloadManager(
    specs=specs, host_num_blocks=NB, max_num_reqs=MAXR, max_model_len=MAXLEN, max_decode_tokens=192,
    max_decode_query_len=6, topk=512, device=torch.device("cpu"), tp_group=None, tp_cpu_group=None,
    tp_rank=0, tp_size=1,
)
mgr._prepare_step_impl = lambda *a, **k: None
hko._MANAGER = mgr
assert mgr.uni is not None and mgr.uni.num_slots == R_BLOCKS, (mgr.uni, R_BLOCKS)
for st in mgr.layers.values():
    assert st.res_base == 1 + MAXR * 2 and st.gpu_slab.shape[0] == 1 + MAXR * 2 + R_BLOCKS + st.num_hot_blocks
    assert int(st.hot_bt_static.min()) == st.res_base + R_BLOCKS
BLOCK_SIZES = [32] * 9 + [T]

rnd = random.Random(SEED)
truth = {lid: {} for lid in mgr.layers}  # layer -> {(block, row): marker}
free_blocks = list(range(1, NB)); cached = {}; chains = []; live = {}; free_s = list(range(MAXR))
block_ref = {}; uid = 0
cnt = dict(fast_reads=0, hybrid_reads=0, table_reads=0, host_table_reads=0, steps_fast=0, steps_mixed=0, adds=0, hit_blocks=0)


def marker(lid, u, cpos):
    return (lid << 48) | (u << 24) | cpos


def sched_alloc():
    for i, b in enumerate(free_blocks):
        if block_ref.get(b, 0) == 0:
            free_blocks.pop(i); cached.pop(b, None)
            return b
    raise RuntimeError("scheduler out of blocks")


class NRD:  # stands in for NewRequestData
    def __init__(self, ids, nct):
        self.block_ids = tuple([[] for _ in range(9)] + [list(ids)]); self.num_computed_tokens = nct


for step in range(STEPS):
    for s in list(live):
        r = live[s]
        if r["nct"] >= r["target"]:
            hko.uni_hook_remove(s)
            nfull = r["nct"] // T
            if nfull:
                chains.append((r["blocks"][:nfull], r["owners"][:nfull]))
            for i, b in enumerate(r["blocks"]):
                block_ref[b] -= 1
                if i < nfull:
                    cached[b] = True
                free_blocks.append(b)
            del live[s]; free_s.append(s)
    while free_s and rnd.random() < 0.6:
        s = free_s.pop(); uid += 1
        blocks, owners, nct = [], [], 0
        if chains and rnd.random() < 0.7:
            cb, co = rnd.choice(chains)
            k = rnd.randint(1, len(cb))
            if all(cached.get(b) for b in cb[:k]):
                blocks, owners, nct = list(cb[:k]), list(co[:k]), k * T
        for b in blocks:
            block_ref[b] = block_ref.get(b, 0) + 1
            if b in free_blocks:
                free_blocks.remove(b)
        prompt = max(nct + 1, min(MAXLEN - 600, nct + rnd.randint(1, 5 * T)))
        target = prompt + rnd.randint(1, 40)
        live[s] = dict(uid=uid, blocks=blocks, owners=owners, nct=nct, prompt=prompt, target=target)
        hko.uni_hook_add(s, NRD(blocks, nct), BLOCK_SIZES)
        cnt["adds"] += 1; cnt["hit_blocks"] += len(blocks)
    budget = 4096
    order = sorted(live)
    for s in order:
        r = live[s]
        if r["nct"] >= r["prompt"]:
            chunk = min(r["target"] - r["nct"], rnd.randint(1, 6))
        else:
            chunk = min(r["prompt"] - r["nct"], budget, rnd.choice([300, 1024, 4096]))
            budget -= chunk
        r["sched"] = chunk
        need = -(-(r["nct"] + chunk) // T)
        nb = []
        while len(r["blocks"]) + len(nb) < need:
            b = sched_alloc(); block_ref[b] = block_ref.get(b, 0) + 1; nb.append(b)
        if nb:
            r["blocks"].extend(nb); r["owners"].extend([r["uid"]] * len(nb))
            hko.uni_hook_append(s, tuple([[] for _ in range(9)] + [nb]), BLOCK_SIZES)
    n = len(order)
    if n == 0:
        continue
    idx_np = np.array(order, dtype=np.int32)
    nct_np = np.zeros(MAXR, dtype=np.int32)
    for s in order:
        nct_np[s] = live[s]["nct"] + rnd.randint(0, 12)
    mgr.prepare_step(torch.from_numpy(idx_np), n, req_ids=None, idx_mapping_np=idx_np, nct_np=nct_np)
    cnt["steps_fast" if mgr.uni_fast else "steps_mixed"] += 1
    bt = torch.zeros((n, MAXLEN // T + 2), dtype=torch.int32)
    for bi, s in enumerate(order):
        bt[bi, : len(live[s]["blocks"])] = torch.tensor(live[s]["blocks"], dtype=torch.int32)
    for lid, st in mgr.layers.items():
        cr, spb = st.spec.compress_ratio, st.spec.states_per_block
        # ---- reads of what was computed before this step ----
        rows_t, t2r = [], []
        for bi, s in enumerate(order):
            r = live[s]
            ncp = r["nct"] // cr
            if ncp == 0:
                continue
            for _ in range(2):
                sel = [rnd.randrange(ncp) for _ in range(rnd.randint(1, 512))]
                rows_t.append(sel + [-1] * (512 - len(sel))); t2r.append(bi)
        if rows_t:
            topk = torch.tensor(rows_t, dtype=torch.int32); t2r_t = torch.tensor(t2r, dtype=torch.int32)
            valid = torch.ones(len(rows_t), dtype=torch.bool)
            g_idx, g_lens = mgr.uni_topk(topk, t2r_t, bt, spb, valid)
            cache, idx, lens = mgr.resolve_and_fetch_prefill(lid, g_idx, g_lens, distributed=True)
            flat = cache.reshape(-1, REC)
            got = flat[idx.clamp(min=0).long().reshape(-1), :8].contiguous().view(-1).view(torch.int64).view(len(rows_t), 512)
            for ti, sel in enumerate(rows_t):
                s = order[t2r[ti]]; r = live[s]
                for j, cpos in enumerate(sel):
                    if cpos < 0:
                        assert int(idx[ti, j]) == -1
                        continue
                    want = truth[lid][(r["blocks"][cpos // spb], cpos % spb)]
                    assert int(got[ti, j]) == want, ("prefill read", step, lid, s, cpos, int(got[ti, j]), want, mgr.uni_fast)
                cnt["fast_reads" if mgr.uni_fast else "hybrid_reads"] += len(sel)
            # decode-style read through the per-request page table (resolve kernel semantics)
            for ti, sel in enumerate(rows_t[:6]):
                s = order[t2r[ti]]; r = live[s]
                for cpos in sel[:64]:
                    if cpos < 0:
                        continue
                    page = cpos // spb
                    phys = int(mgr._uni_rows[s, page])
                    if phys > 0:
                        rec = st.gpu_slab[phys, cpos % spb, :8]
                    else:
                        rec = st.host_cache[r["blocks"][page] * spb + cpos % spb, :8]
                        cnt["host_table_reads"] += 1
                    have = int(rec.contiguous().view(torch.int64)[0])
                    want = truth[lid][(r["blocks"][page], cpos % spb)]
                    assert have == want, ("table read", step, lid, s, cpos, phys, have, want)
                    cnt["table_reads"] += 1
        # ---- writes of this step ----
        pos, slots, lat = [], [], []
        for s in order:
            r = live[s]
            for p in range(r["nct"], r["nct"] + r["sched"]):
                cpos = p // cr
                b = r["blocks"][cpos // spb if cr == 1 else (p // T)]
                assert (cpos // spb) == (p // T)
                pos.append(p); slots.append(b * spb + cpos % spb)
                mk = marker(lid, r["owners"][p // T], cpos)
                lat.append(mk)
                if (p + 1) % cr == 0:
                    truth[lid][(b, cpos % spb)] = mk
        if pos:
            mgr.publish_compressed_records(
                layer_id=lid, latent=torch.tensor(lat, dtype=torch.int64), positions=torch.tensor(pos, dtype=torch.int64),
                host_slot_mapping=torch.tensor(slots, dtype=torch.int64), cos_sin_cache=None, token_to_req_indices=None,
            )
    for s in order:
        live[s]["nct"] += live[s]["sched"]
print("E2E OK", "R_BLOCKS=%d steps=%d seed=%d" % (R_BLOCKS, STEPS, SEED), cnt, dict(mgr.uni.stat), mgr._uni_acc)
