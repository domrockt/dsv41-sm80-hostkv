#!/usr/bin/env bash
# host-tests.sh - all tests that need neither a GPU nor the container image.
#
# Needs bash, g++, python3 (3.10+) with numpy; with torch (CPU build) two more test files run. Used by the CI workflow.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
step() { printf '\n== %s\n' "$*"; }

step "shell syntax and Python compile"
while read -r f; do bash -n "$f"; done < <(find "$REPO" -name '*.sh' -not -path '*/.git/*')
find "$REPO" -name '*.py' -not -path '*/.git/*' -print0 | xargs -0 "$PY" -c '
import sys
for f in sys.argv[1:]:
    compile(open(f, encoding="utf-8").read(), f, "exec")
print(len(sys.argv) - 1, "Python files compile")'

step "engram: row store and lookahead"
E=$REPO/patches/engram
"${CXX:-g++}" -O2 -Wall -Wextra -Werror -std=c++17 -D_GNU_SOURCE -shared -fPIC -pthread "$E/src/engram_rowstore.cpp" -o "$TMP/rowstore.so"
ERS_LIB=$TMP/rowstore.so "$PY" "$E/tests/test_rowstore.py" --quick
LA_PY_DIR=$E/src LA_SO=$TMP/rowstore.so "$PY" "$E/tests/test_engram_lookahead.py"

step "host KV pool: allocator rules and simulation"
T=$REPO/patches/host-kv-pool/tests
UR=$REPO/patches/host-kv-pool/src/uni_resident.py
if "$PY" -c 'import torch' 2>/dev/null; then
  for t in test_hit_rule test_promote_rule test_tier_rule; do "$PY" "$T/$t.py" "$UR"; done
  "$PY" "$T/sim_uni.py" "$UR" 3 | tail -1
  SIM_COW=1 SIM_CLOCK=1 "$PY" "$T/sim_uni.py" "$UR" 4 | tail -1
  step "engram host function and prefill communication"
  "$PY" "$E/tests/test_hostfunc_cpu.py" --module "$E/src/engram_hostfunc.py"
  "$PY" "$REPO/patches/prefill-comm/tests/test_prefill_comm_opt.py" "$REPO/patches/prefill-comm/src/prefill_comm_opt.py"
else
  echo "SKIPPED: torch is not installed"
fi

step "nvmekv"
for t in fast layout faults; do
  echo "-- test_$t"
  "$PY" "$REPO/nvmekv/tests/test_$t.py" >"$TMP/$t.log" 2>&1 || { tail -40 "$TMP/$t.log"; echo "test_$t FAILED"; exit 1; }
  tail -2 "$TMP/$t.log"
done

step "scripts"
bash "$REPO/tests/script-tests.sh"
"$PY" "$REPO/tests/bench_smoke.py"

printf '\nALL HOST TESTS PASSED\n'
