"""uni1 build self-test (CPU only, no GPU needed): compiles the new kernels and runs the allocator simulation."""
import importlib.util, os, sys, time, traceback
import torch
SP = "/usr/local/lib/python3.14/dist-packages"
AMP = SP + "/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere"
ok = True

# 1) CuTe DSL store kernel
try:
    import cutlass, cutlass.cute as cute
    from cutlass import Int32, Int64, Float32, BFloat16
    from cutlass.cute.runtime import make_fake_stream
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import quantize as q
    for dt in (cutlass.Int64, Int32):
        k = cute.compile(
            q.CompressedRecordUni(), q._fake(BFloat16, 2), q._fake(cutlass.Int64, 8), q._fake(dt, 4),
            q._fake(Float32, 4), q._fake(Int32, 4), Int64(0), *(Int32(1),) * 3, Int64(1), Int32(1), Int32(1),
            make_fake_stream(),
        )
        print("cute CompressedRecordUni compiled:", type(k).__name__, dt.__name__)
    # negative control: the same compile call with a wrong argument list must fail
    try:
        cute.compile(q.CompressedRecordUni(), q._fake(BFloat16, 2), make_fake_stream())
        print("FAIL: negative control compiled"); ok = False
    except Exception as e:
        print("cute negative control rejected:", type(e).__name__)
    # second control: an error inside the kernel body must be caught at compile time
    txt = open(AMP + "/quantize.py").read()
    a = txt.index("class CompressedRecordUni"); b = txt.index("@cache\ndef _record_uni_kernel")
    body = txt[a:b].replace("class CompressedRecordUni", "class BadUni")
    assert body.count("store_u8(record + KV_DIM // 2 + lane, scale_code)") == 1
    body = body.replace("store_u8(record + KV_DIM // 2 + lane, scale_code)", "store_u8(record + UNDEFINED_NAME_X, scale_code)")
    ns = dict(vars(q)); exec(compile(body, "bad_uni", "exec"), ns)
    try:
        cute.compile(
            ns["BadUni"](), q._fake(BFloat16, 2), q._fake(cutlass.Int64, 8), q._fake(cutlass.Int64, 4),
            q._fake(Float32, 4), q._fake(Int32, 4), Int64(0), *(Int32(1),) * 3, Int64(1), Int32(1), Int32(1),
            make_fake_stream(),
        )
        print("FAIL: broken kernel body compiled (body is not checked at compile time)"); ok = False
    except Exception as e:
        print("cute body control rejected:", type(e).__name__)
except Exception:
    traceback.print_exc(); ok = False

# 2) Triton translate kernel (real triton, cuda target, no device)
try:
    import triton as real_triton, triton.language as real_tl
    import vllm.triton_utils as tu
    tu.triton, tu.tl = real_triton, real_tl
    spec = importlib.util.spec_from_file_location("uni_resident_t", AMP + "/uni_resident.py")
    ur = importlib.util.module_from_spec(spec); spec.loader.exec_module(ur)
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    fn = ur._uni_topk_kernel
    names = fn.arg_names
    const = dict(global_topk_indices_stride=512, topk_indices_stride=512, topk=512, block_table_stride=2050,
                 block_size=256, TRITON_BLOCK_SIZE=1024)
    types = dict(global_topk_indices_ptr="*i32", topk_lens_ptr="*i32", topk_indices_ptr="*i32",
                 token_to_req_indices_ptr="*i32", block_table_ptr="*i32", is_valid_token_ptr="*i1",
                 res_of_block_ptr="*i32")
    sig = {n: ("constexpr" if n in const else types[n]) for n in names}
    src = ASTSource(fn=fn, signature=sig, constexprs=const)
    t0 = time.time()
    ck = real_triton.compile(src, target=GPUTarget("cuda", 80, 32))
    asm = ck.asm
    print("triton _uni_topk_kernel compiled: %.1fs keys=%s ptx_bytes=%d" % (time.time() - t0, sorted(asm.keys()), len(asm.get("ptx", ""))))
except Exception:
    traceback.print_exc(); ok = False

# 3) allocator simulation
try:
    sys.argv = ["sim", AMP + "/uni_resident.py", "2"]
    exec(compile(open(os.path.dirname(os.path.abspath(__file__)) + "/sim_uni.py").read(), "sim_uni.py", "exec"), {"__name__": "__main__"})
except Exception:
    traceback.print_exc(); ok = False
print("SELFTEST", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
