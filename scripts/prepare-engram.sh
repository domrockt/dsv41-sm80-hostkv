#!/usr/bin/env bash
# prepare-engram.sh [--dry-run] [--force] - split the Engram tables of the checkpoint into page-aligned shard files.
#
# Reads MODEL_PATH, ENGRAM_DIR and GPU_DEVICES from .env. Writes about 190 GiB; a valid existing copy is kept.
# One shard per GPU. Needs only python3 on the host.
set -euo pipefail
# shellcheck source=scripts/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
case "${1:-}" in -h | --help) usage "${BASH_SOURCE[0]}"; exit 0 ;; esac
need python3
load_settings
[ -f "${MODEL_PATH:-}/config.json" ] || die "MODEL_PATH='${MODEL_PATH:-}' has no config.json"
[ -n "${ENGRAM_DIR:-}" ] || die "ENGRAM_DIR is not set"

parent=$ENGRAM_DIR
while [ ! -e "$parent" ]; do parent=$(dirname "$parent"); done
free=$(df -BG --output=avail "$parent" | tail -1 | tr -dc 0-9)
if [ ! -f "$ENGRAM_DIR/manifest.json" ] && [ "$free" -lt 195 ]; then
  msg="only $free GiB free in $parent, about 190 GiB are written"
  case " $* " in *" --dry-run "*) warn "$msg" ;; *) die "$msg" ;; esac
fi
exec python3 "$REPO_DIR/third_party/canoziia-vllm-sm80/prepare-engram-shm.py" \
  --model-dir "$MODEL_PATH" --out-dir "$ENGRAM_DIR" --num-shards "$(gpu_count)" "$@"
