

# ---------------------------------------------------------------------------
# uni1 (2026-12-15): store into the resident region of the host-KV slab.
# `CompressedRecord` with one more lookup: the slot's Indexer block id is
# translated through `res_of_block` (0 = not resident: the record is skipped).
# ---------------------------------------------------------------------------
class CompressedRecordUni:
    """NVFP4 compressed KV records into the resident region of a `gpu_slab`."""

    @cute.jit
    def __call__(
        self,
        latent: cute.Pointer,
        positions: cute.Pointer,
        slots: cute.Pointer,
        cos_sin: cute.Pointer,
        res_of_block: cute.Pointer,
        cache: Int64,
        tokens: Int32,
        cos_sin_stride: Int32,
        block_size: Int32,
        block_bytes: Int64,
        compress_ratio: Int32,
        num_blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            latent,
            positions,
            slots,
            cos_sin,
            res_of_block,
            cache,
            tokens,
            cos_sin_stride,
            block_size,
            block_bytes,
            compress_ratio,
            num_blocks,
        ).launch(
            grid=((tokens + WARPS - 1) // WARPS, 1, 1),
            block=[THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        latent: cute.Pointer,
        positions: cute.Pointer,
        slots: cute.Pointer,
        cos_sin: cute.Pointer,
        res_of_block: cute.Pointer,
        cache: Int64,
        tokens: Int32,
        cos_sin_stride: Int32,
        block_size: Int32,
        block_bytes: Int64,
        compress_ratio: Int32,
        num_blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane = tid % 32
        token = block * WARPS + tid // 32
        slot = Int64(-1)
        position = Int64(0)
        if token < tokens:
            slot = Int64(cute.make_tensor(slots, cute.make_layout(tokens))[token])
            position = Int64(
                cute.make_tensor(positions, cute.make_layout(tokens))[token]
            )
        res = Int32(0)
        if slot >= 0 and (position + 1) % compress_ratio == 0:
            host_blk = Int32(slot // block_size)
            if host_blk > 0 and host_blk < num_blocks:
                res = Int32(
                    cute.make_tensor(res_of_block, cute.make_layout(num_blocks))[
                        host_blk
                    ]
                )
        if res > 0:
            dim = lane * 16
            gLatent = cute.make_tensor(
                latent + Int64(token) * KV_DIM, cute.make_layout(KV_DIM)
            )
            x = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            for i in cutlass.range_constexpr(16):
                x[i] = Float32(gLatent[dim + i])
            if dim >= KV_ROPE_FIRST:
                first = position // compress_ratio * compress_ratio
                gCosSin = cute.make_tensor(
                    cos_sin + first * Int64(cos_sin_stride), cute.make_layout(64)
                )
                for i in cutlass.range_constexpr(8):
                    pair = (dim - KV_ROPE_FIRST) // 2 + i
                    _rope(x, i, gCosSin[pair], gCosSin[32 + pair])
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(16):
                amax = cute.arch.fmax(amax, cute.math.absf(x[i]))
            scaled = amax * Float32(ONE_SIXTH)
            scaled = cute.arch.fmax(scaled, Float32(MIN_NVFP4_SCALE))
            scaled = cute.arch.fmin(scaled, Float32(MAX_NVFP4_SCALE))
            scale_code = to_e4m3(scaled)
            scale = e4m3(scale_code)
            record = (
                cache
                + Int64(res) * block_bytes
                + (slot % block_size) * NVFP4_RECORD
            )
            for w in cutlass.range_constexpr(2):
                word = Uint32(0)
                for i in cutlass.range_constexpr(8):
                    word = word | (to_e2m1(x[8 * w + i] / scale) << (4 * i))
                store_u32(record + dim // 2 + 4 * w, word)
            store_u8(record + KV_DIM // 2 + lane, scale_code)


@cache
def _record_uni_kernel(device_index: int, slot_dtype: torch.dtype):
    """`CompressedRecordUni` compiled for a device and slot-mapping dtype."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CompressedRecordUni(),
            _fake(BFloat16, 2),
            _fake(cutlass.Int64, 8),
            _fake(_DTYPES[slot_dtype], 4),
            _fake(Float32, 4),
            _fake(Int32, 4),
            Int64(0),
            *(Int32(1),) * 3,
            Int64(1),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


def store_compressed_records_uni(
    latent: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    compress_ratio: int,
    gpu_slab: torch.Tensor,
    res_of_block: torch.Tensor,
) -> None:
    """`store_compressed_records` into the resident region of `gpu_slab`
    (`[blocks, block_size, 288]`); `slot_mapping` holds host-pool slots."""
    tokens = slot_mapping.numel()
    if tokens == 0:
        return
    assert latent.dtype == torch.bfloat16 and latent.is_contiguous()
    assert latent.shape[1] == KV_DIM and latent.shape[0] >= tokens
    assert positions.dtype == torch.int64 and positions.is_contiguous()
    assert slot_mapping.is_contiguous() and slot_mapping.dtype in _DTYPES
    assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.stride(1) == 1
    assert res_of_block.dtype == torch.int32 and res_of_block.is_contiguous()
    assert gpu_slab.shape[-1] == NVFP4_RECORD
    block_size, block_bytes = _cache_geometry(gpu_slab, NVFP4_RECORD)
    _record_uni_kernel(latent.device.index, slot_mapping.dtype)(
        _pointer(BFloat16, latent, 2),
        _pointer(cutlass.Int64, positions, 8),
        _pointer(_DTYPES[slot_mapping.dtype], slot_mapping, 4),
        _pointer(Float32, cos_sin_cache, 4),
        _pointer(Int32, res_of_block, 4),
        Int64(gpu_slab.data_ptr()),
        Int32(tokens),
        Int32(cos_sin_cache.stride(0)),
        Int32(block_size),
        Int64(block_bytes),
        Int32(compress_ratio),
        Int32(res_of_block.numel()),
        current_cu_stream(),
    )
