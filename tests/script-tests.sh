#!/usr/bin/env bash
# script-tests.sh - tests of the scripts/ directory with stand-ins for docker and nvidia-smi. Starts no container.
# shellcheck disable=SC2015,SC2016  # ok() never fails, so "test && ok || fail" is safe here
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
FAILED=0
ok()   { echo "ok   $1"; }
fail() { echo "FAIL $1"; FAILED=1; }
has()  { if grep -qF -- "$2" <<<"$1"; then ok "$3"; else fail "$3 (missing: $2)"; fi; }
hasnt() { if grep -qF -- "$2" <<<"$1"; then fail "$3 (unexpected: $2)"; else ok "$3"; fi; }

# --- stand-ins: they answer queries and refuse everything that would change something
mkdir -p "$TMP/bin" "$TMP/model dir" "$TMP/engram" "$TMP/cache"
cat >"$TMP/bin/docker" <<'EOF'
#!/usr/bin/env bash
case "$1 $2" in
  "image inspect") [[ "$*" == *"{{.Id}}"* ]] && echo "sha256:feedface"; exit 0 ;;
  "container inspect" | "inspect "*) exit 1 ;;
  *) echo "unexpected docker call: $*" >&2; exit 99 ;;
esac
EOF
cat >"$TMP/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
printf '81920\n81920\n81920\n81920\n'
EOF
chmod +x "$TMP"/bin/*
export PATH=$TMP/bin:$PATH
echo '{}' >"$TMP/model dir/config.json"
echo x >"$TMP/model dir/model-00001-of-00001.safetensors"
echo '{"num_shards": 4}' >"$TMP/engram/manifest.json"
cat >"$TMP/env" <<EOF
MODEL_PATH="$TMP/model dir"
ENGRAM_DIR=$TMP/engram
CACHE_DIR=$TMP/cache
EOF
export ENV_FILE=$TMP/env
L=$REPO/scripts/launch.sh
kvt() { sed -n "s/.*--kv-transfer-config=\\(.*\\)' *\\\\*\$/\\1/p" <<<"$1"; }

echo "-- launch.sh dry-run"
out=$("$L" dry-run 2>/dev/null)
has "$out" '--tensor-parallel-size=4' "four GPUs"
has "$out" '"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,20]' "graph sizes for 20 requests"
has "$out" 'VLLM_DSV41_SUBWIDTH_GRAPHS=1,2,4,8,16,20:2-5' "sub-width graphs"
has "$out" 'VLLM_DSV41_UNI_VARIANT_GRAPHS=4,12,20:2-6' "variant graphs"
has "$out" 'VLLM_DSV41_UNI_TIER_ROW_BYTES=368640' "tier row size"
has "$out" '--kv-cache-memory=2854400000' "KV bytes with the host pool"
has "$out" '"spec_name":"CPUOffloadingSpec","cpu_bytes_to_use":51539607552' "RAM tier without NVMe"
hasnt "$out" ':/nvmekv' "no NVMe mount"
kvt "$out" | python3 -c 'import json, sys; json.load(sys.stdin)' && ok "transfer config is valid JSON" || fail "transfer config is valid JSON"
bash -n <<<"$out" && ok "the printed command is valid shell" || fail "the printed command is valid shell"

out=$(HOST_KV=0 RAM_TIER_GIB=0 "$L" dry-run 2>/dev/null)
hasnt "$out" 'VLLM_DSV41_UNI' "HOST_KV=0: no pool variables"
hasnt "$out" 'kv-transfer-config' "RAM_TIER_GIB=0: no connector"
has "$out" '--kv-cache-memory=3000000000' "HOST_KV=0: KV bytes"

out=$(RAM_TIER_GIB=0 "$L" dry-run 2>/dev/null)
has "$out" 'VLLM_DSV41_UNI_RESIDENT_TOKENS=1800000' "pool without a tier"
hasnt "$out" 'VLLM_DSV41_UNI_TIER_ROW_BYTES' "pool without a tier: no row size"

echo secret-value >"$TMP/key"
out=$(API_KEY_FILE=$TMP/key API_PORT=8001 MAX_NUM_SEQS=16 EXTRA_ENV="A=1 B=2" EXTRA_ARGS="--foo bar" "$L" dry-run 2>/dev/null)
has "$out" '--port=8001' "the environment wins over the file"
has "$out" '-e VLLM_API_KEY' "API key by name"
hasnt "$out" 'secret-value' "API key value is not printed"
has "$out" '[1,2,4,8,16]' "graph sizes for 16 requests"
has "$out" '-e B=2' "EXTRA_ENV"
has "$out" '--foo bar' "EXTRA_ARGS"

if RAM_TIER_GIB=0 KV_STORE_DIR=$TMP/kv "$L" dry-run >/dev/null 2>&1; then fail "NVMe without RAM tier is refused"; else ok "NVMe without RAM tier is refused"; fi
if API_PORT=80x "$L" dry-run >/dev/null 2>&1; then fail "a bad number is refused"; else ok "a bad number is refused"; fi
if "$L" nonsense >/dev/null 2>&1; then fail "an unknown command is refused"; else ok "an unknown command is refused"; fi
err=$(KV_STORE_DIR=$TMP/kv "$L" dry-run 2>&1 >/dev/null)
has "$err" 'check failed: no valid sentinel' "a missing sentinel is a failed check"

echo "-- NVMe store"
S=$TMP/kv
"$REPO/scripts/init-kv-store.sh" "$S" >/dev/null 2>&1 && ok "init a new directory" || fail "init a new directory"
id1=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["volume_id"])' "$S/.nvmekv-sentinel.json")
"$REPO/scripts/init-kv-store.sh" "$S" >/dev/null 2>&1
id2=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["volume_id"])' "$S/.nvmekv-sentinel.json")
[ "$id1" = "$id2" ] && ok "a second init changes nothing" || fail "a second init changes nothing"
mkdir "$TMP/full"; touch "$TMP/full/file"
if "$REPO/scripts/init-kv-store.sh" "$TMP/full" >/dev/null 2>&1; then fail "a directory in use is refused"; else ok "a directory in use is refused"; fi
out=$(KV_STORE_DIR=$S "$L" dry-run 2>/dev/null)
has "$out" '"spec_name":"TieringOffloadingSpec"' "NVMe tier behind the RAM tier"
has "$out" "\"nvmekv_expect_volume_id\":\"$id1\"" "volume id from the sentinel"
has "$out" '"nvmekv_image_id":"sha256:feedface"' "image id"
has "$out" '-uni512"' "fingerprint carries the row format"
has "$out" "$S:/nvmekv" "NVMe mount"

echo "-- prune-kv-store.sh"
B=$S/cpu-tier/_models_x/aa
mkdir -p "$B"
for i in 1 2 3 4; do head -c 400M /dev/zero >"$B/$i.bin" 2>/dev/null || truncate -s 400M "$B/$i.bin"; touch -d "$((10 - i)) hours ago" "$B/$i.bin"; done
P=$REPO/scripts/prune-kv-store.sh
has "$("$P" --max-gib 2 "$S")" 'nothing to do' "below the limit"
has "$("$P" --max-gib 1 --dry-run "$S")" 'would delete 2 files' "dry run"
[ "$(find "$B" -name '*.bin' | wc -l)" = 4 ] && ok "dry run deletes nothing" || fail "dry run deletes nothing"
"$P" --max-gib 1 "$S" >/dev/null
[ ! -e "$B/1.bin" ] && [ ! -e "$B/2.bin" ] && [ -e "$B/3.bin" ] && [ -e "$B/4.bin" ] && ok "the oldest files go first" || fail "the oldest files go first"
[ -f "$S/.nvmekv-sentinel.json" ] && ok "the sentinel stays" || fail "the sentinel stays"
has "$("$P" --max-gib 0 --min-age 100000 "$S")" 'no file is older' "minimum age"
if "$P" --max-gib 1 "$TMP/full" >/dev/null 2>&1; then fail "a directory without sentinel is refused"; else ok "a directory without sentinel is refused"; fi

echo "-- model-fingerprint.py"
F=$REPO/scripts/model-fingerprint.py
a=$(python3 "$F" "$TMP/model dir"); b=$(python3 "$F" "$TMP/model dir" --full)
touch -d "1 hour ago" "$TMP/model dir/model-00001-of-00001.safetensors"
[ "$a" != "$(python3 "$F" "$TMP/model dir")" ] && ok "a new file time gives a new id" || fail "a new file time gives a new id"
[ "$b" = "$(python3 "$F" "$TMP/model dir" --full)" ] && ok "--full depends on the contents only" || fail "--full depends on the contents only"

echo "-- shm-clean.sh"
if [ -w /dev/shm ] && { [ "$(id -u)" = 0 ] || sudo -n true 2>/dev/null; }; then
  # a process id that does not exist, and one that does
  dead=$(($(cat /proc/sys/kernel/pid_max) + 1))
  touch "/dev/shm/vllm_dsv41_host_kv_$dead.bin" "/dev/shm/vllm_dsv41_host_kv_$$.bin"
  out=$("$REPO/scripts/shm-clean.sh" --dry-run)
  has "$out" "would remove /dev/shm/vllm_dsv41_host_kv_$dead.bin" "pool of a dead process"
  has "$out" "in use, kept: /dev/shm/vllm_dsv41_host_kv_$$.bin" "pool of a live process"
  [ -e "/dev/shm/vllm_dsv41_host_kv_$dead.bin" ] && ok "dry run deletes nothing" || fail "dry run deletes nothing"
  rm -f "/dev/shm/vllm_dsv41_host_kv_$dead.bin" "/dev/shm/vllm_dsv41_host_kv_$$.bin"
else
  echo "SKIPPED: needs root or sudo without a password"
fi

[ "$FAILED" = 0 ] && echo "ALL SCRIPT TESTS PASSED"
exit "$FAILED"
