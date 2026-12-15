#!/usr/bin/env bash
# verify-image.sh [IMAGE] - check an image without a GPU.
#
# Compares the installed vLLM files with patches/expected.sha256 and the installed nvmekv with the source in this
# repository, then runs all CPU self-tests and the nvmekv test suite. CPUS=4 limits the CPU use.
set -euo pipefail
# shellcheck source=scripts/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
case "${1:-}" in -*) usage "${BASH_SOURCE[0]}"; exit 2 ;; esac
need docker
IMAGE=${1:-dsv41-sm80-hostkv:latest}
SP=/usr/local/lib/python3.14/dist-packages
IN=/opt/dsv41-sm80-hostkv
run=(docker run --rm --network none --cpus "${CPUS:-4}" -v "$REPO_DIR:/repo:ro" --entrypoint bash "$IMAGE" -euc)

"${run[@]}" "cd $SP/vllm; sha256sum --quiet -c /repo/patches/expected.sha256; echo 'vllm: all patched files match'
for f in /repo/nvmekv/nvmekv/*.py; do cmp \"\$f\" \"$SP/nvmekv/\${f##*/}\"; done; echo 'nvmekv: installed files match the source'"
"${run[@]}" "bash $IN/patches/selftest.sh $SP"
"${run[@]}" "cd $IN/nvmekv; export NVMEKV_REQUIRE_VLLM=1
for t in fast layout faults; do echo \"== nvmekv test_\$t\"; python3 tests/test_\$t.py | tail -3; done"
echo "image $IMAGE: all checks passed"
