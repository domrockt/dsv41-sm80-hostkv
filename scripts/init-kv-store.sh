#!/usr/bin/env bash
# init-kv-store.sh [DIR] - prepare a directory for the NVMe KV tier. DIR defaults to KV_STORE_DIR from .env.
#
# DIR can be a plain directory or a mounted disk. The script writes a sentinel file with a random volume id. The launcher and
# the engine only use the tier when they find it, so a disk that is not mounted never fills the root file system.
# Nothing is written when a valid sentinel is already there.
set -euo pipefail
# shellcheck source=scripts/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
case "${1:-}" in -*) usage "${BASH_SOURCE[0]}"; exit 2 ;; esac
need python3
DIR=${1:-}
if [ -z "$DIR" ]; then load_settings; DIR=${KV_STORE_DIR:-}; fi
[ -n "$DIR" ] || die "no directory given and KV_STORE_DIR is not set"
TOOL=$REPO_DIR/nvmekv/tools/nvmekv-init.py

if python3 "$TOOL" show --root "$DIR" 2>/dev/null; then
  echo "valid sentinel found in $DIR, nothing changed"
  exit 0
fi
if [ -d "$DIR" ] && [ -n "$(find "$DIR" -mindepth 1 -maxdepth 1 ! -name 'lost+found' -print -quit)" ]; then
  die "$DIR is not empty and has no valid sentinel; use an empty directory"
fi
python3 "$TOOL" init --root "$DIR" --create-root
df -h "$DIR" | awk 'END {print "file system " $1 ": " $4 " free of " $2}'
fstype=$(df --output=fstype "$DIR" | tail -1)
case "$fstype" in
  tmpfs | overlay | nfs* | cifs | fuse*) warn "$DIR is on $fstype; the tier was only tested on a local NVMe disk" ;;
esac
echo "note: KV blocks are derived from prompts. Protect this directory like the prompts themselves (docs/tuning.md)."
