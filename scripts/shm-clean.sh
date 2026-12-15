#!/usr/bin/env bash
# shm-clean.sh [--dry-run] [--wait] - remove shared-memory files of engines that are gone.
#
#   /dev/shm/vllm_dsv41_host_kv_<pid>.bin   host KV pool (5.4 GiB); removed when process <pid> no longer exists
#   /dev/shm/vllm_offload_<uuid>.mmap*      RAM tier (RAM_TIER_GIB); removed when no process maps any part of it
#
# An engine that is killed leaves both behind, and the next start then needs the memory a second time.
# --wait gives the owner processes up to 60 s to disappear first (after a container stop).
# The container must run with --pid host, otherwise the process ids in the file names mean nothing here.
set -euo pipefail
# shellcheck source=scripts/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

DRY=0
WAIT=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --wait) WAIT=1 ;;
    *) usage "${BASH_SOURCE[0]}"; exit 2 ;;
  esac
done
shopt -s nullglob

remove() {
  local mib=$(($(stat -c %s "$1") / 1048576))
  if [ "$DRY" = 1 ]; then
    echo "would remove $1 ($mib MiB, $2)"
  else
    as_root rm -f -- "$1"
    echo "removed $1 ($mib MiB, $2)"
  fi
}
kept() { if [ "$DRY" = 1 ]; then echo "in use, kept: $1"; fi; }

# process id from the file name of a pool; fails when the name has another form
owner() {
  local p=${1##*_}
  p=${p%.bin}
  [[ $p =~ ^[0-9]+$ ]] && echo "$p"
}

pools=(/dev/shm/vllm_dsv41_host_kv_*.bin)
if [ "$WAIT" = 1 ]; then
  for ((i = 0; i < 60; i++)); do
    alive=0
    for f in "${pools[@]}"; do
      if p=$(owner "$f") && [ -d "/proc/$p" ]; then alive=1; fi
    done
    [ "$alive" = 1 ] || break
    sleep 1
  done
fi

segments=(/dev/shm/vllm_offload_*.mmap*)
[ $((${#pools[@]} + ${#segments[@]})) -gt 0 ] || exit 0
have_root || die "root (or sudo without a password) is needed to see which files are in use; nothing was removed"

for f in "${pools[@]}"; do
  p=$(owner "$f") || continue
  if [ -d "/proc/$p" ]; then kept "$f"; else remove "$f" "process $p is gone"; fi
done

if [ ${#segments[@]} -gt 0 ]; then
  mapped=$(as_root sh -c 'cat /proc/[0-9]*/maps 2>/dev/null' | grep -oE '/dev/shm/vllm_offload_[0-9a-f-]+\.mmap' | sort -u) || true
  for f in "${segments[@]}"; do
    if grep -qxF -- "${f%%.mmap*}.mmap" <<<"$mapped"; then kept "$f"; else remove "$f" "not mapped by any process"; fi
  done
fi
