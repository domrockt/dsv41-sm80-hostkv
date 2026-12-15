#!/usr/bin/env python3
"""Static checks of 04_hostfunc.py on the installed package (stdlib only, no GPU, no torch).

  test_patch_static.py --installed <site-packages/vllm>
  * markers E1-E5 (engram.py) and E6 (model_runner.py) present, py_compile, AST order checks
  * a second run of the patcher says "already patched" (on a temporary copy)
  * ABI: the _Work mirror in engram_hostfunc.py has 5 fields (= 40 bytes), the library reports ABI 2 and the same size
"""
import argparse
import ast
import ctypes
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHER = HERE.parent / "04_hostfunc.py"
EG = Path("models/deepseek_v41/common/engram.py")
HF = Path("models/deepseek_v41/common/engram_hostfunc.py")
MR = Path("v1/worker/gpu/model_runner.py")

MARKERS = {
    "E1": "self._shm_segments: list[tuple[str, str, int, int, int]] | None = None",
    "E2": 'for sh, a, b, off in overlaps',
    "E3": "_ehf.HostFuncLookup.create(",
    "E4": "self._hostfunc_lookup.lookup_inline(indices, out)",
    "E5": "self._hostfunc.padding_mask(hash_ids.shape[0])",
}
MR_MARKER = "randomize_inputs=bool(_ehf_real)"
FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return f.read()


def run_patcher(root):
    return subprocess.run([sys.executable, str(PATCHER), str(root)], capture_output=True, text=True)


def method_src(tree, src, cls, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name == name:
                    return ast.get_source_segment(src, f)
    return None


def static_checks(root: Path, label: str):
    src = read(root / EG)
    for k, m in MARKERS.items():
        check(src.count(m) == 1, f"{label}: marker {k} present once")
    mr = read(root / MR)
    check(mr.count(MR_MARKER) == 1, f"{label}: marker E6 present once")
    prof = method_src(ast.parse(mr), mr, "GPUModelRunner", "profile_adaptive_verification") or ""
    check("profile_real_reads()" in prof and "_rig_sys.modules.get(" in prof and "import vllm.models" not in prof,
          f"{label}: E6 inside profile_adaptive_verification, via sys.modules (no DeepSeek import)")
    for p in (root / EG, root / HF, root / MR):
        try:
            py_compile.compile(str(p), doraise=True)
            check(True, f"{label}: py_compile {p.name}")
        except py_compile.PyCompileError as e:
            check(False, f"{label}: py_compile {p.name}: {e}")
    tree = ast.parse(src)
    sp = method_src(tree, src, "Engram", "_start_prefetch") or ""
    a, b = sp.find('getattr(self, "_hostfunc", None)'), sp.find("should_use_cpu_prefetch")
    check(0 <= a < b, f"{label}: _start_prefetch: hostfunc branch before should_use_cpu_prefetch")
    lk = method_src(tree, src, "ParallelEngramEmbedding", "lookup") or ""
    a, b = lk.find("_hostfunc_lookup"), lk.find("should_use_cpu_prefetch")
    check(0 <= a < b, f"{label}: lookup(): hostfunc guard before should_use_cpu_prefetch")
    init = method_src(tree, src, "Engram", "_init_staging") or ""
    check("HostFuncLookup.create" in init, f"{label}: _init_staging creates HostFuncLookup")
    al = method_src(tree, src, "ParallelEngramEmbedding", "_allocate_from_shm_dir") or ""
    i_seg, i_ro = al.find("self._shm_segments = ["), al.find("def _map_ro_slice")
    check(0 <= i_seg < i_ro, f"{label}: _shm_segments recorded at the CPU-only branch start")
    pi = method_src(tree, src, "ParallelEngramEmbedding", "__init__") or ""
    check(pi.find("self._hostfunc_lookup = None") < pi.find("self._allocate_weights()"),
          f"{label}: attributes initialised before _allocate_weights()")
    hf = ast.parse(read(root / HF))
    fields = None
    for node in ast.walk(hf):
        if isinstance(node, ast.ClassDef) and node.name == "_Work":
            for st in node.body:
                if isinstance(st, ast.Assign) and getattr(st.targets[0], "id", "") == "_fields_":
                    fields = [e.elts[0].value for e in st.value.elts]
    check(fields == ["store", "ids", "w_out", "s_out", "num_tokens"], f"{label}: _Work fields {fields}")
    again = run_patcher(root)
    check(again.returncode == 0 and "already patched" in again.stdout, f"{label}: second run idempotent")


def check_installed(a):
    inst = Path(a.installed)
    static_checks_copy = Path(tempfile.mkdtemp()) / "vllm"
    for rel in (EG, HF, MR):
        (static_checks_copy / rel.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy(inst / rel, static_checks_copy / rel)
    static_checks(static_checks_copy, "installed")
    so = inst / "models/deepseek_v41/common/_dsv41_engram_rowstore.so"
    L = ctypes.CDLL(str(so))
    check(L.ers_work_size() == 40 and L.ers_abi_version() == 2, "installed library ABI 2, sizeof(ers_work) == 40")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--installed", required=True)
    check_installed(ap.parse_args())
    if FAILS:
        print(f"\n{len(FAILS)} FAILURE(S)")
        sys.exit(1)
    print("\nALL STATIC PATCH CHECKS PASSED")


if __name__ == "__main__":
    main()
