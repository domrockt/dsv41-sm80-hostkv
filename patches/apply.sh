#!/usr/bin/env bash
# apply.sh <site-packages> - apply all patch groups to an installed vLLM tree, in dependency order.
#
# 1. base.sha256      every file that will be changed (and three files the patches rely on) must be the expected base
# 2. patch scripts    exact-text edits; each anchor must match the expected number of times, otherwise the script stops
# 3. expected.sha256  the result must be byte-identical to the tree the published numbers were measured with
#
# SKIP_EXPECTED=1 skips step 3 (for development on the patches themselves).
set -euo pipefail

SP=${1:?usage: apply.sh <site-packages directory that contains vllm/>}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
V=$SP/vllm
COMMON=$V/models/deepseek_v41/common
NV=$V/models/deepseek_v41/nvidia
AMPERE=$NV/specialized_decode/ampere
PY=${PYTHON:-python3}

step() { printf '\n== %s\n' "$*"; }

step "base check"
(cd "$V" && sha256sum --quiet -c "$HERE/base.sha256")
for f in "$COMMON/engram_hostfunc.py" "$COMMON/engram_lookahead.py" "$AMPERE/prefill_comm_opt.py" "$AMPERE/uni_resident.py"; do
  [ ! -e "$f" ] || { echo "apply.sh: $f already exists - the tree is already patched" >&2; exit 1; }
done

step "engram: shared tables, host-function row reader, lookahead"
"$PY" "$HERE/engram/01_shm_capture.py" "$COMMON/engram.py"
"$PY" "$HERE/engram/02_capture_worker_sync.py" "$V"
"$PY" "$HERE/engram/03_madvise_random.py" "$V"
install -m 0644 "$HERE/engram/src/engram_hostfunc.py" "$HERE/engram/src/engram_lookahead.py" "$COMMON/"
"${CXX:-g++}" -O2 -g -Wall -Wextra -Werror -std=c++17 -D_GNU_SOURCE -shared -fPIC -pthread \
  "$HERE/engram/src/engram_rowstore.cpp" -o "$COMMON/_dsv41_engram_rowstore.so"
"$PY" "$HERE/engram/04_hostfunc.py" "$V"
"$PY" "$HERE/engram/05_lookahead_hooks.py" "$NV/model_state.py"

step "prefill communication"
# The unit tests also check the patcher itself against the unpatched model.py (needs torch; skipped without it).
if "$PY" -c "import torch" 2>/dev/null; then
  "$PY" "$HERE/prefill-comm/tests/test_prefill_comm_opt.py" "$HERE/prefill-comm/src/prefill_comm_opt.py" "$NV/model.py"
fi
"$PY" "$HERE/prefill-comm/apply_comm15.py" "$V"

step "host KV pool: prerequisites"
"$PY" "$HERE/host-kv-pool/01_prefill_local_gather.py" "$AMPERE/host_kv_offload.py"
"$PY" "$HERE/host-kv-pool/02_stats_gather_rows.py" "$AMPERE/host_kv_offload.py"
"$PY" "$HERE/host-kv-pool/03_swa_block_size.py" "$V/models/deepseek_v41/attention.py"
"$PY" "$HERE/host-kv-pool/04_prefill_shard_gather.py" "$AMPERE/host_kv_offload.py"

step "tier integration"
"$PY" "$HERE/tier/01_single_writer.py" "$V/v1/kv_offload/cpu/gpu_worker.py"
"$PY" "$HERE/tier/02_tiering_writer.py" "$V/v1/kv_offload/tiering/spec.py"

step "host KV pool: resident region"
"$PY" "$HERE/host-kv-pool/05_resident_region.py" "$V" "$HERE/host-kv-pool/src"

step "compile and compare"
awk '{print $2}' "$HERE/expected.sha256" | (cd "$V" && xargs "$PY" -m py_compile)
if [ "${SKIP_EXPECTED:-0}" = 1 ]; then
  echo "expected.sha256 check skipped"
else
  (cd "$V" && sha256sum --quiet -c "$HERE/expected.sha256")
  echo "all $(wc -l < "$HERE/expected.sha256") files match expected.sha256"
fi
