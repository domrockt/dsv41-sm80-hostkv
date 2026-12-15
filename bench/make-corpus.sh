#!/usr/bin/env bash
# make-corpus.sh DIR [IMAGE] - write the fixed prompt text for comparable benchmark runs to DIR.
#
# Copies the Python files (2 KiB and larger) of the installed packages out of the container image, without vllm and nvmekv.
# The base image is pinned by digest, so everyone gets the same files. Then checks them against bench/corpus.sha256.
# Needs docker and about 600 MB. Starts no engine and uses no GPU. DIR must be empty or new.
set -euo pipefail
# shellcheck source=scripts/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib.sh"
case "${1:-}" in '' | -*) usage "${BASH_SOURCE[0]}"; exit 2 ;; esac
need docker
need sha256sum
DIR=$1
IMAGE=${2:-dsv41-sm80-hostkv:latest}
SP=/usr/local/lib/python3.14/dist-packages

mkdir -p "$DIR"
[ -z "$(ls -A "$DIR")" ] || die "$DIR is not empty"
docker run --rm --network none --entrypoint bash "$IMAGE" -euo pipefail -c "cd $SP
find . -type f -name '*.py' -size +2047c -not -path './vllm/*' -not -path './nvmekv/*' -print0 |
  LC_ALL=C sort -z | tar --null --no-recursion --owner=0 --group=0 --mode=u=rw,go=r -T - -cf -" | tar -xf - -C "$DIR" --no-same-owner

sum=$(cd "$DIR" && find . -type f -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
echo "$(find "$DIR" -type f | wc -l) files, $(du -sm --apparent-size "$DIR" | cut -f1) MB, fingerprint $sum"
want=$(cut -d' ' -f1 "$REPO_DIR/bench/corpus.sha256")
[ "$sum" = "$want" ] || die "this is not the reference text (expected $want): results are not comparable with other runs"
echo "reference text complete. Use it with: export BENCH_TEXT_DIR=$(cd "$DIR" && pwd)"
