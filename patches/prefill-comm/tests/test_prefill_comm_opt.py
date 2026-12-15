#!/usr/bin/env python3
"""CPU-only tests of the comm15 prefill patch (no GPU, no vllm import).

    python3 test_prefill_comm_opt.py [PATH/prefill_comm_opt.py] [PATH/model.py]

What is checked

* the row bookkeeping (`plan_shard_split`, `split_row_index`) for many batch
  sizes and world sizes: the two parts are a permutation of the batch, part k
  of rank j is exactly rows `[j*S + k*s0, ...)`, the padding is the tail of
  part 1;
* env gating: every flag defaults to off, and the plans follow the flags;
* `run_moe_pipe` (modes 1 and 2) and `run_oproj_2mb` on a simulated TP group:
  one thread per rank, a fake ring whose reduce-scatter / all-gather really
  exchange the ranks' buffers (canonical chunk ownership like the Copy-Engine
  ring), and fake streams. The result on every rank must be the exact sum of
  all ranks' partial outputs for that rank's rows. Data are small integers, so
  BF16 sums are exact and independent of the reduction order.
  Each case runs with an EAGER comm stream (an op runs when it is called) and
  a LAZY one (an op runs only when the compute stream waits for its event, or
  when a later ring op is issued): a missing wait, or a buffer reused while an
  op that reads it is still pending, changes the lazy result. `full_buf` is
  poisoned before every layer so a read of rows that were not gathered yet is
  visible too;
* every rank issues the same sequence of ring ops (kinds and sizes), which is
  what keeps the ring's sequence numbers and slots in step;
* the block-32 int8 all-gather codec (a torch model of the CUDA kernels) is
  row-split invariant: gathering a shard in two row ranges is bitwise the
  gather of the whole shard;
* ring traffic of the stock 2-microbatch MoE (two all-reduces) against the
  pipelined one (two reduce-scatters): half the rows on the wire;
* the patcher: every anchor occurs exactly once in the stock model.py, the
  result compiles, and removing the inserted text gives back the stock file.
"""

import importlib.util
import os
import pathlib
import sys
import threading

import torch

HERE = pathlib.Path(__file__).resolve().parent


def _load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find(name: str, arg_index: int) -> pathlib.Path | None:
    if len(sys.argv) > arg_index and sys.argv[arg_index]:
        return pathlib.Path(sys.argv[arg_index])
    for cand in (HERE / name, HERE.parent / "src" / name):
        if cand.is_file():
            return cand
    return None


pco = _load(_find("prefill_comm_opt.py", 1), "prefill_comm_opt")

FLAGS = (
    "VLLM_DSV41_PREFILL_MOE_PIPE",
    "VLLM_DSV41_PREFILL_MOE_PIPE_MIN_TOKENS",
    "VLLM_DSV41_PREFILL_2MB_OPROJ_ANY",
    "VLLM_DSV41_PREFILL_COMM_TRACE",
    "VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS",
)
HIDDEN = 64  # multiple of 32, small enough for a fast CPU run
POISON = 77.0


class _Env:
    def __init__(self, **kv):
        self.kv = kv

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in FLAGS}
        for k in FLAGS:
            os.environ.pop(k, None)
        os.environ.update({k: str(v) for k, v in self.kv.items()})
        pco._row_shard_min_tokens = None  # read once per process: reset the cache

    def __exit__(self, *exc):
        pco._row_shard_min_tokens = None
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ----------------------------------------------------------------------------
# Row bookkeeping
# ----------------------------------------------------------------------------
def test_split_covers_every_row_once():
    checked = 0
    for world in (2, 3, 4, 6, 8):
        for m in list(range(1024, 1100)) + [2048, 2138, 2144, 3072, 4081, 4095, 4096, 8191]:
            for align in (16, 64):
                split = pco.plan_shard_split(m, world, row_align=align)
                if split is None:
                    continue
                checked += 1
                S, s0, s1 = split.shard_rows, split.s0, split.s1
                assert S == -(-m // world) and s0 + s1 == S
                assert s0 % align == 0 and s0 >= 64 and s1 >= 64 and s0 <= s1
                assert 0 <= split.pad < world and split.pad < s1
                assert split.m0 + split.m1 == m and split.m0 + split.m1_pad == split.m_pad
                idx0, idx1 = pco.split_row_index(split)
                assert idx0.numel() == split.m0 and idx1.numel() == split.m1
                both = torch.cat([idx0, idx1])
                assert torch.equal(both.sort().values, torch.arange(m))
                # rank-major: part k of rank j is one run of that rank's shard
                assert torch.equal(
                    idx0.view(world, s0),
                    torch.arange(world).unsqueeze(1) * S + torch.arange(s0),
                )
                full1 = torch.arange(world).unsqueeze(1) * S + s0 + torch.arange(s1)
                assert torch.equal(idx1, full1.reshape(-1)[: split.m1])
                assert (full1.reshape(-1)[split.m1 :] >= m).all()
    assert checked > 300, checked
    # too small to split, or degenerate worlds
    assert pco.plan_shard_split(400, 4) is None
    ids = torch.arange(2138) * 3
    i0, i1 = pco.split_ids(pco.plan_shard_split(2138, 4), ids)
    j0, j1 = pco.split_row_index(pco.plan_shard_split(2138, 4))
    assert torch.equal(i0, j0 * 3) and torch.equal(i1, j1 * 3)
    assert pco.split_ids(pco.plan_shard_split(2138, 4), None) == (None, None)
    assert pco.plan_shard_split(4096, 1) is None
    s = pco.plan_shard_split(4096, 4)
    assert (s.shard_rows, s.s0, s.s1, s.pad, s.m0, s.m1) == (1024, 512, 512, 0, 2048, 2048)
    s = pco.plan_shard_split(2138, 4)  # 2048-token chunk + 15 decode requests x 6 rows
    assert (s.shard_rows, s.s0, s.s1, s.pad) == (535, 256, 279, 2)


def test_flags_default_off_and_gate_the_plans():
    big = 30 * 1024 * 1024
    with _Env():
        assert pco.prefill_moe_pipe_mode() == 0
        assert not pco.prefill_2mb_oproj_any_enabled()
        assert not pco.prefill_comm_trace_enabled()
        assert pco.prefill_moe_pipe_min_tokens() == 4096
        assert pco.prefill_row_shard_min_tokens() == 1024  # the stock threshold
        assert pco.plan_moe_pipe(4096, 4, 5120, expert_parallel=False, max_chunk_bytes=big) is None
        assert pco.plan_oproj_any(2138, 4, 5120, stock_applies=False, max_chunk_bytes=big) is None
    for raw in ("0", "off", "false", "", "no", "garbage"):
        with _Env(VLLM_DSV41_PREFILL_MOE_PIPE=raw, VLLM_DSV41_PREFILL_2MB_OPROJ_ANY=raw):
            assert pco.prefill_moe_pipe_mode() == 0
            assert not pco.prefill_2mb_oproj_any_enabled()
    # the row-shard threshold only moves down, never below the floor, and a
    # bad value keeps the stock one
    for raw, want in (("512", 512), ("256", 256), ("100", 256), ("4096", 1024), ("abc", 1024), ("", 1024)):
        with _Env(VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS=raw):
            assert pco.prefill_row_shard_min_tokens() == want, raw
            os.environ["VLLM_DSV41_PREFILL_ROW_SHARD_MIN_TOKENS"] = "777"
            assert pco.prefill_row_shard_min_tokens() == want  # read once
    with _Env(VLLM_DSV41_PREFILL_MOE_PIPE=1):
        split, split_ag = pco.plan_moe_pipe(4096, 4, 5120, expert_parallel=False, max_chunk_bytes=big)
        assert (split.s0, split.s1, split_ag) == (512, 512, False)
        assert pco.plan_moe_pipe(4095, 4, 5120, expert_parallel=False, max_chunk_bytes=big) is None
        assert pco.plan_moe_pipe(4096, 4, 5120, expert_parallel=True, max_chunk_bytes=big) is None
        assert pco.plan_moe_pipe(4096, 2, 5120, expert_parallel=False, max_chunk_bytes=big) is None
        # a part that does not fit one slab slot keeps the stock path
        assert pco.plan_moe_pipe(4096, 4, 5120, expert_parallel=False, max_chunk_bytes=1024) is None
    with _Env(VLLM_DSV41_PREFILL_MOE_PIPE=2, VLLM_DSV41_PREFILL_MOE_PIPE_MIN_TOKENS=2048):
        split, split_ag = pco.plan_moe_pipe(2138, 4, 5120, expert_parallel=False, max_chunk_bytes=big)
        assert (split.shard_rows, split.s0, split.s1, split.pad, split_ag) == (535, 256, 279, 2, True)
        assert pco.plan_moe_pipe(2047, 4, 5120, expert_parallel=False, max_chunk_bytes=big) is None
    with _Env(VLLM_DSV41_PREFILL_2MB_OPROJ_ANY=1):
        split = pco.plan_oproj_any(2138, 4, 5120, stock_applies=False, max_chunk_bytes=big)
        assert (split.shard_rows, split.s0, split.s1, split.pad) == (535, 256, 279, 2)
        assert pco.plan_oproj_any(4096, 4, 5120, stock_applies=True, max_chunk_bytes=big) is None
        assert pco.plan_oproj_any(1000, 4, 5120, stock_applies=False, max_chunk_bytes=big) is None
        assert pco.plan_moe_pipe(4096, 4, 5120, expert_parallel=False, max_chunk_bytes=big) is None


# ----------------------------------------------------------------------------
# A simulated TP group: one thread per rank, real data exchange
# ----------------------------------------------------------------------------
class Sim:
    """Rendezvous of the ranks' ring ops, in each rank's execution order."""

    def __init__(self, world: int):
        self.world = world
        self.cond = threading.Condition()
        self.ops: dict[int, dict[int, tuple]] = {}
        self.log: list[list[tuple]] = [[] for _ in range(world)]
        self.failed = False

    def exchange(self, seq: int, rank: int, kind: str, payload: torch.Tensor):
        with self.cond:
            self.ops.setdefault(seq, {})[rank] = (kind, payload)
            self.log[rank].append((kind, tuple(payload.shape)))
            self.cond.notify_all()
            ok = self.cond.wait_for(
                lambda: len(self.ops[seq]) == self.world or self.failed, timeout=60
            )
            if not ok or self.failed:
                self.failed = True
                self.cond.notify_all()
                raise RuntimeError(f"rank {rank}: ring op {seq} ({kind}) never met its peers")
            got = self.ops[seq]
        kinds = {k for k, _ in got.values()}
        shapes = {tuple(p.shape) for _, p in got.values()}
        assert len(kinds) == 1 and len(shapes) == 1, (seq, kinds, shapes)
        return [got[r][1] for r in range(self.world)]


class FakeEvent:
    def __init__(self):
        self.stream = None

    def record(self, stream):
        self.stream = stream
        stream.mark(self)


class FakeStream:
    """A CUDA stream: FIFO of ops. Eager streams run an op when it is
    enqueued; a lazy stream runs it as late as the program order allows."""

    def __init__(self, name: str, lazy: bool):
        self.name, self.lazy, self.queue = name, lazy, []

    def enqueue(self, fn, label=None):
        if self.lazy:
            self.queue.append(("op", fn, label))
        else:
            fn()

    def mark(self, event):
        if self.lazy:
            self.queue.append(("mark", event, None))

    def pending_ops(self):
        """Labels of the ops enqueued here that have not run yet."""
        return [label for kind, _, label in self.queue if kind == "op"]

    def flush(self, until=None):
        while self.queue:
            kind, item, _ = self.queue.pop(0)
            if kind == "op":
                item()
            elif item is until:
                return

    def wait_event(self, event):
        # Whoever waits for an event of a lazy stream forces that stream's
        # work up to the event. An event of an eager stream is already done.
        if event.stream is not None and event.stream is not self:
            event.stream.flush(until=event)


def int8_blk32_roundtrip(x: torch.Tensor) -> torch.Tensor:
    """Torch model of dma_quant_bf16_to_int8_blk32 + dequant: per 32 values an
    FP16 scale amax/127, values rounded to nearest-even int8 in +-127."""
    flat = x.float().reshape(-1, 32)
    amax = flat.abs().amax(dim=1, keepdim=True)
    scale = (amax / 127.0).half().float()
    tiny = torch.tensor(2.0**-24)
    scale = torch.where((amax > 0) & (scale == 0), tiny.half().float(), scale)
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    q = torch.clamp(torch.round(flat * inv), -127, 127)
    return (q * scale).to(torch.bfloat16).reshape(x.shape)


class FakeRing:
    """`PcieDmaRing` look-alike over `Sim` (canonical chunk ownership)."""

    def __init__(self, sim: Sim, rank: int, lazy_streams, int8: bool):
        self.sim, self.rank, self.world = sim, rank, sim.world
        self.lazy_streams = lazy_streams
        self.int8 = int8
        self.seq = 0
        self.rows_sent = 0  # rows this rank puts on the wire (BF16 rows)
        self.max_chunk_bytes = 1 << 40
        self.stream_log: list[tuple[str, str]] = []  # (op kind, caller stream)

    def _issue(self, stream, fn, kind):
        # The ring's own streams are FIFO in call order: an op issued now
        # runs after every op issued before it, whatever stream called it.
        for s in self.lazy_streams:
            if s is not stream:
                s.flush()
        self.stream_log.append((kind, stream.name))
        stream.enqueue(fn, kind)

    def _exchange(self, kind, payload):
        seq = self.seq
        self.seq += 1
        return self.sim.exchange(seq, self.rank, kind, payload.clone())

    def supports_full(self, x):
        return x.is_contiguous() and x.numel() % (self.world * 8) == 0

    def supports_shard(self, x):
        return x.is_contiguous() and x.numel() % 8 == 0

    def supports_shard_int8(self, x):
        return self.int8 and x.is_contiguous() and x.numel() % 32 == 0

    def reduce_scatter(self, inp, out, stream=None):
        assert inp.is_contiguous() and out.is_contiguous()
        assert inp.numel() == out.numel() * self.world

        def run():
            parts = self._exchange("rs", inp)
            chunk = inp.shape[0] // self.world
            lo = self.rank * chunk
            acc = sum(p[lo : lo + chunk].float() for p in parts)
            out.copy_(acc.to(out.dtype))
            self.rows_sent += (self.world - 1) * chunk

        self._issue(stream, run, "rs")

    def _gather(self, kind, shard, out, codec):
        assert shard.is_contiguous() and out.is_contiguous()
        assert out.numel() == shard.numel() * self.world

        def run():
            parts = self._exchange(kind, shard)
            rows = shard.shape[0]
            for j, p in enumerate(parts):
                out[j * rows : (j + 1) * rows].copy_(codec(p))
            self.rows_sent += (self.world - 1) * rows

        return run

    def all_gather(self, shard, out, stream=None):
        self._issue(stream, self._gather("ag", shard, out, lambda p: p), "ag")

    def all_gather_int8(self, shard, out, q_scratch, stream=None):
        packed = shard.numel() + (shard.numel() // 32) * 2
        assert q_scratch.dtype == torch.uint8 and q_scratch.is_contiguous()
        assert q_scratch.numel() >= packed, (q_scratch.numel(), packed)
        assert q_scratch.storage_offset() % 16 == 0, q_scratch.storage_offset()
        self._issue(stream, self._gather("ag8", shard, out, int8_blk32_roundtrip), "ag8")

    def all_reduce_inplace(self, buf, stream=None):
        def run():
            parts = self._exchange("ar", buf)
            buf.copy_(sum(p.float() for p in parts).to(buf.dtype))
            # ring all-reduce = reduce-scatter + all-gather of the chunks
            self.rows_sent += 2 * (self.world - 1) * (buf.shape[0] // self.world)

        self._issue(stream, run, "ar")


def _ffn_partial(rank: int):
    """A row-wise 'MoE': this rank's partial depends on the row's values, on
    its token id and on the rank. Integer valued, so sums are exact in BF16."""

    def ffn(x, ids):
        v = x.float().round()
        out = v * (rank + 1) + (ids.float() % 7).unsqueeze(1) * (rank + 2)
        return out.to(torch.bfloat16)

    return ffn


def _o_proj_partial(rank: int):
    def o_proj(rows, out):
        v = rows.float().reshape(rows.shape[0], -1)[:, : out.shape[1]]
        out.copy_((v * (rank + 2) - rank).to(out.dtype))

    return o_proj


def _run_ranks(world, body):
    """Run `body(rank)` on one thread per rank; re-raise the first failure."""
    errors: list = [None] * world
    results: list = [None] * world

    def target(rank):
        try:
            results[rank] = body(rank)
        except BaseException as exc:  # noqa: BLE001
            errors[rank] = exc

    threads = [threading.Thread(target=target, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    for exc in errors:
        if exc is not None:
            raise exc
    return results


def _moe_case(m: int, world: int, split_ag: bool, lazy: bool, int8: bool, layers: int = 2):
    split = pco.plan_shard_split(m, world)
    assert split is not None
    S, m_pad = split.shard_rows, split.m_pad
    gen = torch.Generator().manual_seed(1000 * m + world)
    ids = torch.randint(0, 50000, (m,), generator=gen)
    # MoE input rows per layer: small integers; padded rows carry junk that
    # must never reach a result.
    x_layers = [
        torch.randint(-3, 4, (m_pad, HIDDEN), generator=gen).to(torch.bfloat16)
        for _ in range(layers)
    ]
    sim = Sim(world)

    def body(rank):
        def_stream = FakeStream("def", lazy=False)
        comm_stream = FakeStream("comm", lazy=lazy)
        ring = FakeRing(sim, rank, [comm_stream], int8)
        events = [FakeEvent() for _ in range(8)]
        full_buf = torch.empty(m_pad, HIDDEN, dtype=torch.bfloat16)
        shard_buf = torch.empty(S, HIDDEN, dtype=torch.bfloat16)
        q_scratch = torch.empty(pco.int8_packed_bytes(S, HIDDEN), dtype=torch.uint8) if int8 else None
        ffn_rows = _ffn_partial(rank)
        pending_at_ffn: list[list[str]] = []

        def ffn(x, ids_):
            # what the comm stream still has to do while this microbatch computes
            pending_at_ffn.append(comm_stream.pending_ops())
            return ffn_rows(x, ids_)

        def ag_part(shard_part, out_part, part, stream):
            if q_scratch is not None and ring.supports_shard_int8(shard_part):
                n0 = pco.int8_packed_bytes(split.s0, HIDDEN)
                scratch = q_scratch[:n0] if part == 0 else q_scratch[n0:]
                ring.all_gather_int8(shard_part, out_part, scratch, stream=stream)
            else:
                ring.all_gather(shard_part, out_part, stream=stream)

        def rs_part(inp, out, stream):
            assert ring.supports_full(inp)
            ring.reduce_scatter(inp, out, stream=stream)

        outs = []
        part_ids = pco.split_ids(split, ids)  # once per batch, as the model does
        for layer_no, x_all in enumerate(x_layers):
            x_loc = x_all[rank * S : (rank + 1) * S].clone()
            full_buf.fill_(POISON)
            shard_buf.fill_(POISON)
            if not split_ag:
                # the stock whole gather on the compute stream
                if q_scratch is not None:
                    ring.all_gather_int8(x_loc, full_buf[:m_pad], q_scratch, stream=def_stream)
                else:
                    ring.all_gather(x_loc, full_buf[:m_pad], stream=def_stream)
            pco.run_moe_pipe(
                split=split,
                split_ag=split_ag,
                ffn=ffn,
                x_ffn_loc=x_loc,
                x_ffn_full=None if split_ag else full_buf,
                input_ids=ids,
                full_buf=full_buf,
                shard_buf=shard_buf,
                ag_part=ag_part,
                rs_part=rs_part,
                def_stream=def_stream,
                comm_stream=comm_stream,
                events=events,
                # layer 0 hands the ids in, layer 1 lets the call form them
                part_ids=part_ids if layer_no == 0 else None,
            )
            # After the call the caller may reuse every buffer at once.
            assert not comm_stream.queue, "comm stream still has work after the final waits"
            x_loc.fill_(POISON)
            outs.append(shard_buf.clone())
        return outs, ring.rows_sent, ring.stream_log, pending_at_ffn

    results = _run_ranks(world, body)
    assert all(sim.log[r] == sim.log[0] for r in range(world)), "ranks issued different ring ops"
    codec = int8_blk32_roundtrip if int8 else (lambda t: t)
    for layer, x_all in enumerate(x_layers):
        # what every rank's MoE sees: each rank's shard through the gather codec
        x_seen = torch.cat([codec(x_all[j * S : (j + 1) * S]) for j in range(world)])
        ids_pad = torch.cat([ids, torch.zeros(m_pad - m, dtype=ids.dtype)])
        want = sum(_ffn_partial(j)(x_seen, ids_pad).float() for j in range(world))
        want[m:] = 0  # padded rows reduce to zeros
        for rank in range(world):
            got = results[rank][0][layer].float()
            assert torch.equal(got, want[rank * S : (rank + 1) * S]), (m, world, split_ag, lazy, int8, layer, rank)
    assert all(results[r][2] == results[0][2] for r in range(world)), "ranks used different streams"
    return results[0][1], sim.log[0], results[0][2], results[0][3]


def test_moe_pipe_matches_the_reduced_moe():
    cases = 0
    for world in (3, 4, 8):
        for m in (1024, 1027, 2138, 4096):
            if pco.plan_shard_split(m, world) is None:
                continue
            for split_ag in (False, True):
                for lazy in (False, True):
                    for int8 in (False, True):
                        _moe_case(m, world, split_ag, lazy, int8)
                        cases += 1
    assert cases >= 80, cases


def test_moe_pipe_ring_ops_and_traffic():
    world, m = 4, 4096
    split = pco.plan_shard_split(m, world)
    rows1, log1, streams1, pending1 = _moe_case(m, world, split_ag=False, lazy=True, int8=True, layers=1)
    rows2, log2, streams2, pending2 = _moe_case(m, world, split_ag=True, lazy=True, int8=True, layers=1)
    h = HIDDEN
    assert log1 == [("ag8", (1024, h)), ("rs", (2048, h)), ("rs", (2048, h))]
    assert log2 == [("ag8", (512, h)), ("ag8", (512, h)), ("rs", (2048, h)), ("rs", (2048, h))]
    # Which stream carries what: only the gather of part 0 (mode 2) or the
    # whole gather (mode 1) is on the compute stream.
    assert streams1 == [("ag8", "def"), ("rs", "comm"), ("rs", "comm")]
    assert streams2 == [("ag8", "def"), ("ag8", "comm"), ("rs", "comm"), ("rs", "comm")]
    # The overlap itself: what the comm stream still has to do while each
    # microbatch computes. Mode 1 hides microbatch 0's reduce-scatter behind
    # microbatch 1; mode 2 also hides the gather of part 1 behind microbatch 0.
    assert pending1 == [[], ["rs"]]
    assert pending2 == [["ag8"], ["rs"]]
    # rows on the wire per rank and layer: gather 3/4 M + two RS of 3/4 * M/2
    assert rows1 == rows2 == 3 * 1024 + 2 * 3 * 512
    # The stock 2-microbatch MoE: whole gather + two ring all-reduces.
    sim = Sim(world)

    def stock(rank):
        stream = FakeStream("def", lazy=False)
        ring = FakeRing(sim, rank, [], int8=False)
        x = torch.zeros(m, h, dtype=torch.bfloat16)
        ring.all_gather(x[: split.shard_rows].clone(), x, stream=stream)
        for lo in (0, 2048):
            ring.all_reduce_inplace(x[lo : lo + 2048].clone(), stream=stream)
        return ring.rows_sent

    stock_rows = _run_ranks(world, stock)[0]
    assert stock_rows == 3 * 1024 + 2 * 6 * 512
    # MoE output traffic halves: 6144 -> 3072 rows per rank and layer.
    assert (stock_rows - 3 * 1024) == 2 * (rows1 - 3 * 1024)


def _oproj_case(m: int, world: int, lazy: bool):
    split = pco.plan_shard_split(m, world, row_align=16)
    assert split is not None
    S, m_pad = split.shard_rows, split.m_pad
    gen = torch.Generator().manual_seed(7 * m + world)
    attn = torch.randint(-3, 4, (m, 4, HIDDEN // 2), generator=gen).to(torch.bfloat16)
    sim = Sim(world)

    def body(rank):
        def_stream = FakeStream("def", lazy=False)
        comm_stream = FakeStream("comm", lazy=lazy)
        ring = FakeRing(sim, rank, [comm_stream], int8=False)
        events = [FakeEvent() for _ in range(8)]
        full_buf = torch.full((m_pad, HIDDEN), POISON, dtype=torch.bfloat16)
        shard_buf = torch.full((S, HIDDEN), POISON, dtype=torch.bfloat16)
        o_proj_rows = _o_proj_partial(rank)
        pending: list[list[str]] = []

        def o_proj(rows, out):
            pending.append(comm_stream.pending_ops())
            o_proj_rows(rows, out)

        pco.run_oproj_2mb(
            split=split,
            attn_out=attn.clone(),
            o_proj=o_proj,
            full_buf=full_buf,
            shard_buf=shard_buf,
            rs_part=lambda inp, out, stream: ring.reduce_scatter(inp, out, stream=stream),
            def_stream=def_stream,
            comm_stream=comm_stream,
            events=events,
            row_index=pco.split_row_index(split) if (m + rank) % 2 else None,
        )
        assert not comm_stream.queue
        assert ring.stream_log == [("rs", "comm"), ("rs", "comm")]
        if lazy:
            # part 0's reduce-scatter is still in flight while part 1 is projected
            assert pending == [[], ["rs"]], pending
        full_buf.fill_(POISON)
        return shard_buf.clone()

    results = _run_ranks(world, body)
    assert all(sim.log[r] == sim.log[0] for r in range(world))
    want = torch.zeros(m_pad, HIDDEN)
    for j in range(world):
        part = torch.empty(m, HIDDEN, dtype=torch.bfloat16)
        _o_proj_partial(j)(attn, part)
        want[:m] += part.float()
    for rank in range(world):
        assert torch.equal(results[rank].float(), want[rank * S : (rank + 1) * S]), (m, world, lazy, rank)


def test_oproj_2mb_any_matches_the_reduced_projection():
    for world in (2, 4, 8):
        for m in (1024, 1030, 2138, 2144, 4081):
            if pco.plan_shard_split(m, world, row_align=16) is None:
                continue
            for lazy in (False, True):
                _oproj_case(m, world, lazy)


def test_lazy_stream_model_catches_a_missing_wait():
    """The harness must be able to fail: read part 1 before its gather."""
    world, m = 4, 1024
    split = pco.plan_shard_split(m, world)
    sim = Sim(world)

    def body(rank):
        def_stream = FakeStream("def", lazy=False)
        comm_stream = FakeStream("comm", lazy=True)
        ring = FakeRing(sim, rank, [comm_stream], int8=False)
        ev = FakeEvent()
        x_loc = torch.ones(split.shard_rows, HIDDEN, dtype=torch.bfloat16)
        buf = torch.full((split.m_pad, HIDDEN), POISON, dtype=torch.bfloat16)
        ring.all_gather(x_loc[split.s0 :], buf[split.m0 :], stream=comm_stream)
        ev.record(comm_stream)
        early = buf[split.m0 :].clone()  # no wait: the gather has not run
        def_stream.wait_event(ev)
        late = buf[split.m0 :].clone()
        return bool((early == POISON).all()), bool((late == 1).all())

    assert _run_ranks(world, body) == [(True, True)] * world


def test_int8_gather_codec_is_row_split_invariant():
    gen = torch.Generator().manual_seed(5)
    x = (torch.randn(96, 5120, generator=gen) * 3).to(torch.bfloat16)
    x[3] = 0
    x[5, :40] = 1e-30
    whole = int8_blk32_roundtrip(x)
    for cut in (1, 32, 37, 64):
        parts = torch.cat([int8_blk32_roundtrip(x[:cut]), int8_blk32_roundtrip(x[cut:])])
        assert torch.equal(whole.view(torch.int16), parts.view(torch.int16)), cut
    err = (whole.float() - x.float()).abs()
    amax = x.float().reshape(-1, 32).abs().amax(1, keepdim=True)
    # half a quantization step of the block plus the BF16 rounding of the result
    bound = (amax / 127.0 * 0.51 + whole.float().reshape(-1, 32).abs() * 2**-8 + 1e-30)
    assert (err.reshape(-1, 32) <= bound).all()
    assert pco.int8_packed_bytes(512, 5120) % 16 == 0
    assert pco.int8_packed_bytes(512, 5120) + pco.int8_packed_bytes(512, 5120) == pco.int8_packed_bytes(1024, 5120)


def test_patcher_on_stock_model():
    model = _find("model.py", 2)
    patcher_path = HERE.parent / "apply_comm15.py"
    if not patcher_path.is_file():
        patcher_path = HERE / "apply_comm15.py"
    if model is None or not model.is_file() or not patcher_path.is_file():
        print("  (skipped: stock model.py or apply_comm15.py not given)")
        return
    patcher = _load(patcher_path, "apply_comm15")
    stock = model.read_text()
    if patcher.MARK in stock:
        print("  (model.py is already patched: checking that it compiles)")
        compile(stock, str(model), "exec")
        return
    patched = patcher.patch_text(stock)
    compile(patched, str(model), "exec")
    back = patched
    for _, old, new in patcher.EDITS:
        assert back.count(new) == 1
        back = back.replace(new, old)
    assert back == stock
    assert len(patched.splitlines()) - len(stock.splitlines()) > 100
    assert len(patcher.EDITS) == 4
    # the stock literal is gone from the dispatch and the default equals it
    assert "full_num_tokens >= 1024" not in patched
    assert "full_num_tokens >= _c15_row_shard_min_tokens()" in patched
    with _Env():
        assert pco.prefill_row_shard_min_tokens() == 1024
    try:
        patcher.patch_text(patched)
    except SystemExit:
        pass
    else:
        raise AssertionError("patching twice must be refused")


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed (torch {torch.__version__}, CPU)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
