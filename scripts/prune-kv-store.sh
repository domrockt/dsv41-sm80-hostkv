#!/usr/bin/env bash
# prune-kv-store.sh [--max-gib N] [--high PCT] [--low PCT] [--min-age MIN] [--dry-run] [DIR]
#
# nvmekv has no size limit of its own. This script deletes the oldest KV block files:
#   --max-gib N          when the blocks use more than N GiB, down to 90 % of N      (plain directory)
#   --high 80 --low 70   when the file system is 80 % full, down to 70 %             (dedicated disk; the default)
# Files younger than --min-age minutes (60) are never deleted. Safe while the engine runs: a missing block is a cache miss.
# Run it regularly, for example every 30 minutes. DIR defaults to KV_STORE_DIR from .env.
set -euo pipefail
# shellcheck source=scripts/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

MAX_GIB=""
HIGH=80
LOW=70
AGE=60
DRY=0
DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --max-gib) MAX_GIB=${2:?--max-gib needs a value}; shift ;;
    --high) HIGH=${2:?--high needs a value}; shift ;;
    --low) LOW=${2:?--low needs a value}; shift ;;
    --min-age) AGE=${2:?--min-age needs a value}; shift ;;
    --dry-run) DRY=1 ;;
    -*) usage "${BASH_SOURCE[0]}"; exit 2 ;;
    *) DIR=$1 ;;
  esac
  shift
done
if [ -z "$DIR" ]; then load_settings; DIR=${KV_STORE_DIR:-}; fi
[ -n "$DIR" ] || die "no directory given and KV_STORE_DIR is not set"
for v in HIGH LOW AGE; do [[ ${!v} =~ ^[0-9]+$ ]] || die "$v must be a whole number"; done
[ "$LOW" -lt "$HIGH" ] || die "--low must be smaller than --high"

# The engine writes as root. With sudo the listing is complete; without it, unreadable directories would be missed.
run=(env)
if [ "$(id -u)" != 0 ] && have_root; then run=(sudo -n); fi
"${run[@]}" test -f "$DIR/.nvmekv-sentinel.json" || die "$DIR has no readable nvmekv sentinel (not mounted or not initialised?)"

list() { "${run[@]}" find "$DIR" -mindepth 2 -path '*/_models_*' -type f -name '*.bin' "$@"; }

if [ -n "$MAX_GIB" ]; then
  [[ $MAX_GIB =~ ^[0-9]+$ ]] || die "--max-gib must be a whole number"
  used=$(list -printf '%s\n' | awk '{s += $1} END {printf "%d", s}')
  limit=$((MAX_GIB * 1073741824))
  if [ "$used" -le "$limit" ]; then echo "$((used / 1048576)) MiB used, limit $MAX_GIB GiB, nothing to do"; exit 0; fi
  target=$((used - limit * 9 / 10))
else
  read -r size used < <(df -B1 --output=size,used "$DIR" | tail -1)
  pct=$((used * 100 / size))
  if [ "$pct" -lt "$HIGH" ]; then echo "file system $pct % full, limit $HIGH %, nothing to do"; exit 0; fi
  target=$((used - size * LOW / 100))
fi

# oldest first, until the target is reached
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
list -mmin "+$AGE" -printf '%T@ %s %p\n' | sort -n |
  awk -v t="$target" 'freed < t {freed += $2; sub(/^[^ ]+ [^ ]+ /, ""); print}' >"$tmp"
n=$(wc -l <"$tmp")
if [ "$DRY" = 1 ]; then
  echo "would delete $n files to free $((target / 1048576)) MiB"
elif [ "$n" -gt 0 ]; then
  "${run[@]}" xargs -d '\n' rm -f -- <"$tmp"
  echo "deleted $n files to free $((target / 1048576)) MiB"
else
  echo "over the limit, but no file is older than $AGE minutes"
fi
