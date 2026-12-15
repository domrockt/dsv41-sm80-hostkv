#!/usr/bin/env bash
# selftest.sh <site-packages> - CPU-only checks of an installed, patched tree. No GPU, no model files.
# Runs at the end of the image build; can be repeated at any time:
#   docker run --rm --entrypoint bash dsv41-sm80-hostkv /opt/dsv41-sm80-hostkv/patches/selftest.sh
set -euo pipefail

SP=${1:-/usr/local/lib/python3.14/dist-packages}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
V=$SP/vllm
COMMON=$V/models/deepseek_v41/common
NV=$V/models/deepseek_v41/nvidia
AMPERE=$NV/specialized_decode/ampere
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} PYTHONDONTWRITEBYTECODE=1

step() { printf '\n== %s\n' "$*"; }

step "engram: library ABI, static checks, row store, host function, lookahead"
python3 - "$COMMON/_dsv41_engram_rowstore.so" <<'PY'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
got = [getattr(lib, n)() for n in ("ers_abi_version", "ers_work_size", "ers_num_stats", "ers_la_version", "ers_la_num_stats")]
assert got == [2, 40, 15, 2, 5], got
print("row store ABI ok", got)
PY
python3 "$HERE/engram/tests/test_patch_static.py" --installed "$V"
ERS_LIB=$COMMON/_dsv41_engram_rowstore.so python3 "$HERE/engram/tests/test_rowstore.py" --quick
python3 "$HERE/engram/tests/test_hostfunc_cpu.py" --module "$COMMON/engram_hostfunc.py"
python3 "$HERE/engram/tests/test_engram_lookahead.py"

step "prefill communication"
python3 "$HERE/prefill-comm/tests/test_prefill_comm_opt.py" "$AMPERE/prefill_comm_opt.py" "$NV/model.py"

step "nvmekv and tier integration"
python3 -c 'import nvmekv, nvmekv.tier; from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec; print("nvmekv", nvmekv.__version__)'
python3 "$HERE/tier/tests/selftest_tier.py"

step "host KV pool: imports and gates"
python3 - <<'PY'
import dataclasses
import vllm.v1.core.sched.output as o
import vllm.v1.worker.gpu.cudagraph_utils as c
import vllm.distributed.kv_transfer.kv_connector.v1.offloading.config as oc
import vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker as ow
import vllm.v1.kv_offload.cpu.gpu_worker as gw

assert "uni_now" in {x.name for x in dataclasses.fields(o.SchedulerOutput)}
assert c.UNI_VARIANT_CAPTURE is False
assert oc._uni_tier_row_bytes() == 0 and ow._uni_tier_host_tensors(None, 3) == ([], [])
assert hasattr(gw.SingleDirectionOffloadingHandler, "_uni_copy_rows") and gw._UNI_TIER_STORE_BATCH and callable(gw._uni_mgr)
print("imports ok, everything off without the environment switches")
PY
VLLM_DSV41_HOST_KV_OFFLOAD=1 VLLM_DSV41_UNI_SUBBLOCK_HITS=128 python3 - <<'PY'
import types
import vllm.v1.core.block_pool as bp
import vllm.v1.core.kv_cache_utils as u
import vllm.v1.core.single_type_kv_cache_manager as sm

F, S = sm.FullAttentionManager, sm.SingleTypeKVCacheManager
assert F.cache_blocks_on_free is not S.cache_blocks_on_free and hasattr(F, "_uni_cache_fine")
assert bp._uni_keep_partial() and sm._uni_subblock_hits()
g = types.SimpleNamespace(prefix_cacheable=True, manager_cls=F, block_size=512, kv_cache_specs={})
assert u._uni_subblock_group([g], 128, 1) and not u._uni_subblock_group([g], 512, 1)
print("sub-block gate ok")
PY

step "host KV pool: kernels, allocator rules, simulation, end-to-end on CPU"
T=$HERE/host-kv-pool/tests
UR=$AMPERE/uni_resident.py
python3 "$T/selftest_uni1.py"
python3 "$T/test_hit_rule.py" "$UR"
python3 "$T/test_promote_rule.py" "$UR"
python3 "$T/test_tier_rule.py" "$UR"
python3 "$T/sim_uni.py" "$UR" 3 | tail -1
SIM_CLOCK=1 python3 "$T/sim_uni.py" "$UR" 3 | tail -1
SIM_COW=1 SIM_CLOCK=1 python3 "$T/sim_uni.py" "$UR" 4 | tail -1
python3 "$T/e2e_uni_cpu.py" 16 60 5
python3 "$T/e2e_uni_cpu.py" 40 60 6

printf '\nALL CPU SELF-TESTS PASSED\n'
