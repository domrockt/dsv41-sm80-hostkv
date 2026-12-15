#!/usr/bin/env python3
"""T4: CPU-only checks of engram_hostfunc.py logic (torch CPU + numpy; no GPU, no vllm, no .so).

usage: test_hostfunc_cpu.py [--module ../engram_hostfunc.py]
vllm is replaced by tiny stubs (logger, envs, forward_context), so this runs on a dev box as well as in the image.
Checks (review 2026-12-01):
  * padding_mask: only an exactly-T mask is used (PCP-gathered / SP-resharded masks -> None)
  * _prepare_ids: padding -> -1 only while the device honour flag is set; profile_real_reads() clears it
  * _grid: bucketed grids, all inside _grid_buckets(budget); side-stream budget 8 / PREFETCH_SMS
  * _reference_bytes: single-shard (emb.weight / weight_scale_inv) and multi-shard (_shm_multi_shards +
    _shm_row_ends, file_row_off != 0) against the concatenated synthetic table
  * dequant_reference: E4M3 incl. 0x7F/0xFF -> +-480*scale (GPU-kernel semantics), scale byte 0 -> 0
  * create(): TP agreement - one failing rank makes every rank fall back (FALLBACK=1) or raise; FULL graphs
    with a fallback raise at init; the healthy rank's instance is closed"""
import argparse
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_synth_shards as M  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)
    return cond


class _Ctx:
    is_padding = None


def stub_vllm():
    import logging

    logging.basicConfig(level=logging.WARNING)
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    lg = types.ModuleType("vllm.logger")
    lg.init_logger = logging.getLogger
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_MOE_SKIP_PADDING = True
    fc = types.ModuleType("vllm.forward_context")
    fc.CTX = _Ctx()
    fc.is_forward_context_available = lambda: True
    fc.get_forward_context = lambda: fc.CTX
    vllm.envs = envs
    for name, mod in (("vllm", vllm), ("vllm.logger", lg), ("vllm.envs", envs), ("vllm.forward_context", fc)):
        sys.modules[name] = mod
    return fc


def load(path):
    spec = importlib.util.spec_from_file_location("engram_hostfunc_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def t_padding_mask(H, fc):
    T = 6
    fc.CTX.is_padding = torch.tensor([False] * 4 + [True] * 2)
    check(H.HostFuncLookup.padding_mask(T) is fc.CTX.is_padding, "padding_mask: exact-T mask is used")
    fc.CTX.is_padding = torch.tensor([False] * 4 + [True] * 2 + [False] * 6)  # PCP gathered [2, 6]
    check(H.HostFuncLookup.padding_mask(T) is None, "padding_mask: longer (PCP-gathered) mask -> None")
    fc.CTX.is_padding = torch.tensor([False] * 3)
    check(H.HostFuncLookup.padding_mask(T) is None, "padding_mask: shorter mask -> None")
    fc.CTX.is_padding = torch.zeros(T, dtype=torch.uint8)
    p = H.HostFuncLookup.padding_mask(T)
    check(p is not None and p.dtype == torch.bool, "padding_mask: non-bool mask converted")
    fc.CTX.is_padding = None


def fake_lookup(H, T_max=8, vh=2, hs=1):
    o = H.HostFuncLookup.__new__(H.HostFuncLookup)
    o.T_max, o.vh, o.hs = T_max, vh, hs
    o.dev_ids = torch.empty((T_max, vh), dtype=torch.int32)
    o._mask = torch.zeros((T_max,), dtype=torch.bool)
    o._honor = torch.ones((1,), dtype=torch.bool)
    o._honor_py = True
    o.store = object()
    return o


def t_prepare_ids(H):
    o = fake_lookup(H)
    hash_ids = torch.arange(5 * 4, dtype=torch.int32).view(5, 4)
    pad = torch.tensor([False, False, True, False, True])
    T = o._prepare_ids(hash_ids, pad)
    ids = o.dev_ids[:T]
    exp = hash_ids[:, 1:3].clone()
    exp[pad] = -1
    check(T == 5 and torch.equal(ids, exp), "_prepare_ids: own columns, padding rows -> -1")
    H._INSTANCES.append(o)
    try:
        with H.profile_real_reads() as active:
            check(active is True and not bool(o._honor.item()) and o._honor_py is False,
                  "profile_real_reads: active, honour flag cleared")
            o._prepare_ids(hash_ids, pad)
            check(torch.equal(o.dev_ids[:5], hash_ids[:, 1:3]), "_prepare_ids while profiling: padding rows keep real ids")
        check(bool(o._honor.item()) and o._honor_py, "profile_real_reads: honour flag restored")
        os.environ["VLLM_DSV41_ENGRAM_HOSTFUNC_PROFILE_READS"] = "0"
        with H.profile_real_reads() as active:
            check(active is False and bool(o._honor.item()), "PROFILE_READS=0: upstream behaviour")
        os.environ.pop("VLLM_DSV41_ENGRAM_HOSTFUNC_PROFILE_READS")
    finally:
        H._INSTANCES.remove(o)
    with H.profile_real_reads() as active:
        check(active is False, "profile_real_reads without instances: inactive")


def t_grid(H):
    for budget in (1, 8, 12, 70):
        buckets = set(H._grid_buckets(budget))
        got = {H.HostFuncLookup._grid(n, budget) for n in range(1, 40000, 7)}
        check(got <= buckets and max(got) == budget,
              f"_grid budget {budget}: {sorted(got)} within buckets {sorted(buckets)}")
    check(H._grid_buckets(8) == [1, 2, 4, 8] and H._grid_buckets(70) == [1, 2, 4, 8, 16, 32, 64, 70],
          "_grid_buckets")
    check(H._BG_DEFAULT_SMS == 8, "side-stream default budget = upstream 8 SMs")


class FakeEmb:
    pass


def emb_single(root, lm, sid, vh, part):
    sh = lm["shards"][sid]
    dim, sd = lm["dim"], lm["dim"] // lm["block_size"]
    rows = sh["vocab_end"] - sh["vocab_start"]
    e = FakeEmb()
    e.vocab_start_idx, e.vocab_end_idx = sh["vocab_start"], sh["vocab_end"]
    w = np.fromfile(root / sh["weight_file"], dtype=np.uint8)[: rows * dim].reshape(rows, dim)
    s = np.fromfile(root / sh["scale_file"], dtype=np.uint8)[: rows * sd].reshape(rows, sd)
    e.weight = torch.nn.Parameter(torch.from_numpy(w).view(torch.float8_e4m3fn), requires_grad=False)
    e.weight_scale_inv = torch.nn.Parameter(torch.from_numpy(s), requires_grad=False)
    e._shm_multi_shards = None
    return e


def emb_multi(root, lm, vs, ve):
    """Same construction as engram.py:2216-2241 (overlaps with local_row_off)."""
    dim, sd = lm["dim"], lm["dim"] // lm["block_size"]
    e = FakeEmb()
    e.vocab_start_idx, e.vocab_end_idx = vs, ve
    multi, ends, run = [], [], 0
    for sh in lm["shards"]:
        a, b = max(sh["vocab_start"], vs), min(sh["vocab_end"], ve)
        if a >= b:
            continue
        off = a - sh["vocab_start"]
        w = np.fromfile(root / sh["weight_file"], dtype=np.uint8)[off * dim:(off + b - a) * dim]
        s = np.fromfile(root / sh["scale_file"], dtype=np.uint8)[off * sd:(off + b - a) * sd]
        multi.append((w, s, b - a))
        run += b - a
        ends.append(run)
    e._shm_multi_shards = multi
    e._shm_row_ends = ends
    e.weight = e.weight_scale_inv = None
    return e


def table(root, lm):
    w = np.concatenate([np.fromfile(root / sh["weight_file"], dtype=np.uint8)[
        : (sh["vocab_end"] - sh["vocab_start"]) * lm["dim"]] for sh in lm["shards"]]).reshape(-1, lm["dim"])
    sd = lm["dim"] // lm["block_size"]
    s = np.concatenate([np.fromfile(root / sh["scale_file"], dtype=np.uint8)[
        : (sh["vocab_end"] - sh["vocab_start"]) * sd] for sh in lm["shards"]]).reshape(-1, sd)
    return w, s


def ref_obj(H, emb, lm, vh, part):
    o = H.HostFuncLookup.__new__(H.HostFuncLookup)
    o.emb, o.vh, o.part = emb, vh, part
    o.rb, o.sb = lm["dim"], lm["dim"] // lm["block_size"]
    return o


def expected(W, S, own, part, vh, lo, hi):
    T = own.shape[0]
    full = np.full((T, part), -1, dtype=np.int64)
    full[:, :vh] = own
    flat = full.reshape(-1)
    ok = (flat >= lo) & (flat < hi)
    We = np.zeros((flat.size, W.shape[1]), np.uint8)
    Se = np.zeros((flat.size, S.shape[1]), np.uint8)
    We[ok], Se[ok] = W[flat[ok]], S[flat[ok]]
    return We, Se


def t_reference(H, tmp):
    rng = np.random.default_rng(3)
    root = tmp / "shm"
    man = M.make(root, layers=(1,), heads=8, num_shards=4, seed=5)
    lm = man["layers"]["1"]
    W, S = table(root, lm)
    for sid in range(4):
        sh = lm["shards"][sid]
        lo, hi = sh["vocab_start"], sh["vocab_end"]
        for vh, part in ((2, 2), (1, 2)):
            emb = emb_single(root, lm, sid, vh, part)
            o = ref_obj(H, emb, lm, vh, part)
            own = rng.integers(lo - 3, hi + 3, size=(37, vh))
            own[0, 0], own[1, 0], own[2, 0] = -1, lo, hi - 1
            w, s = o._reference_bytes(own)
            We, Se = expected(W, S, own, part, vh, lo, hi)
            check(np.array_equal(w, We) and np.array_equal(s, Se), f"_reference_bytes single shard {sid} vh={vh} part={part}")
    hs = lm["head_sizes"]
    lo, hi = sum(hs[:1]), sum(hs[:5])  # heads [1,5): shard 0 partial (file_row_off != 0), 1, 2 partial
    emb = emb_multi(root, lm, lo, hi)
    check(len(emb._shm_multi_shards) == 3, "multi-shard fixture spans 3 files")
    o = ref_obj(H, emb, lm, 4, 4)
    own = rng.integers(lo - 2, hi + 2, size=(200, 4))
    for k, e in enumerate(emb._shm_row_ends[:-1]):  # both sides of each boundary
        own[k, 0], own[k, 1] = lo + e - 1, lo + e
    w, s = o._reference_bytes(own)
    We, Se = expected(W, S, own, 4, 4, lo, hi)
    check(np.array_equal(w, We) and np.array_equal(s, Se), "_reference_bytes multi shard incl. boundaries")


def t_dequant(H):
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(8, 32)
    scales = torch.tensor([[127], [128], [126], [0], [127], [130], [120], [127]], dtype=torch.uint8)
    out = H.dequant_reference(codes, scales, 32).float()
    f8 = codes.view(torch.float8_e4m3fn).float()
    scale = torch.pow(2.0, scales.float() - 127)
    scale[scales == 0] = 0
    exp = (f8 * scale).to(torch.bfloat16).float()
    nan = (codes & 0x7F) == 0x7F
    exp_k = torch.where(nan, torch.sign(torch.where(codes >= 128, -1.0, 1.0)) * 480.0 * scale, exp)
    exp_k = exp_k.to(torch.bfloat16).float()
    check(torch.equal(out, exp_k), "dequant_reference: E4M3 decode, 0x7F/0xFF -> +-480*scale, scale 0 -> 0")


def t_create(H):
    class Emb:
        layer_id = 14
        _shm_cpu_only = True
        packed_fp4 = False
        dp_size = 1
        peer_rows = 0
        _shared_memory = None
        _shm_segments = [("w", "s", 0, 10, 0)]
        local_valid_heads = 2
        _hostfunc_lookup = None

    closed = []

    class Fake(H.HostFuncLookup):
        fail = False

        def __init__(self, emb, max_tokens, device):
            if Fake.fail:
                raise RuntimeError("local selftest failed")
            self.emb = emb
            emb._hostfunc_lookup = self

        def close(self):
            closed.append(self)
            self.emb._hostfunc_lookup = None

        def _start_threads(self):
            pass

    dev = torch.device("cuda", 0)
    orig_agree, orig_full = H._agree, H._full_decode_graphs
    try:
        H._full_decode_graphs = lambda: False
        H._agree = lambda ok, failed: (ok, failed)
        check(isinstance(Fake.create(Emb(), 8, dev), Fake), "create: all ranks ok -> instance")
        # this rank ok, another rank failed
        H._agree = lambda ok, failed: (False, True)
        try:
            Fake.create(Emb(), 8, dev)
            check(False, "create: other rank failed, FALLBACK=0 must raise")
        except RuntimeError as e:
            check("another TP rank" in str(e) and len(closed) == 1, "create: other rank failed -> raise here too, instance closed")
        os.environ["VLLM_DSV41_ENGRAM_HOSTFUNC_FALLBACK"] = "1"
        e1 = Emb()
        r = Fake.create(e1, 8, dev)
        check(r is None and e1._hostfunc_lookup is None and len(closed) == 2,
              "create: FALLBACK=1 + other rank failed -> every rank falls back, local instance closed")
        H._full_decode_graphs = lambda: True
        try:
            Fake.create(Emb(), 8, dev)
            check(False, "create: fallback with FULL graphs must raise at init")
        except RuntimeError as e:
            check("PIECEWISE" in str(e), "create: fallback + FULL graphs -> raise at init with PIECEWISE hint")
        H._full_decode_graphs = lambda: False
        Fake.fail = True
        H._agree = lambda ok, failed: (ok, failed)
        check(Fake.create(Emb(), 8, dev) is None, "create: FALLBACK=1 + local failure -> None")
        os.environ.pop("VLLM_DSV41_ENGRAM_HOSTFUNC_FALLBACK")
        try:
            Fake.create(Emb(), 8, dev)
            check(False, "create: local failure FALLBACK=0 must raise")
        except RuntimeError as e:
            check("local selftest failed" in str(e), "create: local failure FALLBACK=0 -> original error re-raised")
        Fake.fail = False
        seen = []
        H._agree = lambda ok, failed: (seen.append((ok, failed)), (ok, failed))[1]
        e2 = Emb()
        e2.local_valid_heads = 0
        check(Fake.create(e2, 8, dev) is None and seen[-1] == (False, False),
              "create: not-usable rank still joins the agreement (ok=0, failed=0)")
    finally:
        H._agree, H._full_decode_graphs = orig_agree, orig_full
        os.environ.pop("VLLM_DSV41_ENGRAM_HOSTFUNC_FALLBACK", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=str(HERE.parent / "engram_hostfunc.py"))
    a = ap.parse_args()
    fc = stub_vllm()
    H = load(a.module)
    check(H.ABI == 2 and len(H.STAT_NAMES) == 15, "ABI 2, 15 stats")
    check(H.flags_from_env() & H.FLAG_SCALES_RAM and H.flags_from_env() & H.FLAG_LOCK_SCALES
          and not H.flags_from_env() & H.FLAG_ABORT_ON_IO_ERROR, "default flags: SCALES=ram, mlock, no abort")
    t_padding_mask(H, fc)
    t_prepare_ids(H)
    t_grid(H)
    with tempfile.TemporaryDirectory() as td:
        t_reference(H, Path(td))
    t_dequant(H)
    t_create(H)
    if FAILS:
        print(f"\n{len(FAILS)} FAILURE(S)")
        sys.exit(1)
    print("\nALL HOSTFUNC CPU TESTS PASSED")


if __name__ == "__main__":
    main()
