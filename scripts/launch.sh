#!/usr/bin/env bash
# launch.sh - run the engine in a container.
#
#   scripts/launch.sh start      check the prerequisites, start the container, wait for /health
#   scripts/launch.sh stop       graceful stop (the NVMe tier needs it), keep the log, clean up /dev/shm
#   scripts/launch.sh restart    stop, then start
#   scripts/launch.sh status     container state and /health
#   scripts/launch.sh logs       follow the engine log
#   scripts/launch.sh dry-run    print the docker command, start nothing; failed checks are only reported
#
# Settings: .env in the repository root (see .env.example), another file via ENV_FILE=..., or exported variables.
set -euo pipefail
# shellcheck source=scripts/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

CMD=${1:-}
case "$CMD" in
  start | stop | restart | status | logs | dry-run) ;;
  *) usage "${BASH_SOURCE[0]}"; exit 2 ;;
esac

load_settings
IMAGE=${IMAGE:-dsv41-sm80-hostkv:latest}
CONTAINER_NAME=${CONTAINER_NAME:-dsv41-vllm}
PRIVILEGED=${PRIVILEGED:-1}
GPU_DEVICES=${GPU_DEVICES:-0,1,2,3}
API_HOST=${API_HOST:-127.0.0.1}
API_PORT=${API_PORT:-8000}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-deepseek-v4.1-flash}
API_KEY_FILE=${API_KEY_FILE:-}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-20}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-4096}
HOST_KV=${HOST_KV:-1}
RESIDENT_TOKENS=${RESIDENT_TOKENS:-1800000}
RAM_TIER_GIB=${RAM_TIER_GIB:-48}
KV_STORE_DIR=${KV_STORE_DIR:-}
KV_STORE_OPTIONAL=${KV_STORE_OPTIONAL:-0}
WEIGHTS_FP=${WEIGHTS_FP:-}
PREFILL_SCHEDULE_INTERVAL=${PREFILL_SCHEDULE_INTERVAL:-4}
LONG_PREFILL_TOKEN_THRESHOLD=${LONG_PREFILL_TOKEN_THRESHOLD:-2048}
ENGRAM_LOOKAHEAD=${ENGRAM_LOOKAHEAD:-1}
STATS_INTERVAL=${STATS_INTERVAL:-60}
START_TIMEOUT_MIN=${START_TIMEOUT_MIN:-60}
LOG_DIR=${LOG_DIR:-$REPO_DIR/logs}
if [ "$HOST_KV" = 1 ]; then KV_CACHE_BYTES=${KV_CACHE_BYTES:-2854400000}; else KV_CACHE_BYTES=${KV_CACHE_BYTES:-3000000000}; fi

# Fixed by the tested design; see docs/architecture.md before changing them.
BLOCK_TOKENS=512        # tokens per Indexer block = unit of the host pool and of the tiers
SUBBLOCK_TOKENS=128     # granularity of prefix-cache hits inside a block
ROW_BYTES_PER_TOKEN=720 # compressed KV of all source layers; the engine refuses to start when this is wrong

N_GPUS=$(gpu_count)
PROBLEMS=0
VOLUME_ID=""
KVT_CONFIG=""
RUN=()

problem() { PROBLEMS=$((PROBLEMS + 1)); echo "check failed: $*" >&2; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" = true ]; }
exists()  { docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; }
health()  { curl -sf -m 5 "http://127.0.0.1:$API_PORT/health" >/dev/null; }

# 1,2,4,... below the limit, then the limit itself: 20 -> 1,2,4,8,16,20
capture_sizes() {
  local n=1 out=""
  while [ "$n" -lt "$1" ]; do out+="$n,"; n=$((n * 2)); done
  echo "$out$1"
}

# 1/5, 3/5 and all of the request slots: 20 -> 4,12,20
variant_sizes() {
  printf '%s\n' $(($1 / 5)) $(($1 * 3 / 5)) "$1" | awk '$1 > 0' | sort -nu | paste -sd, -
}

require_numbers() {
  local v
  for v in "$@"; do [[ ${!v} =~ ^[0-9]+$ ]] || die "$v must be a whole number, got '${!v}'"; done
}

preflight() {
  local n mib avail shm need_gib=0
  need docker; need python3; need curl
  require_numbers API_PORT MAX_MODEL_LEN MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS KV_CACHE_BYTES RESIDENT_TOKENS RAM_TIER_GIB \
    PREFILL_SCHEDULE_INTERVAL LONG_PREFILL_TOKEN_THRESHOLD ENGRAM_LOOKAHEAD STATS_INTERVAL START_TIMEOUT_MIN
  [ "$MAX_NUM_SEQS" -ge 1 ] || die "MAX_NUM_SEQS must be at least 1"
  if [ -n "$KV_STORE_DIR" ] && [ "$RAM_TIER_GIB" = 0 ]; then
    die "KV_STORE_DIR needs the RAM tier in front of it (RAM_TIER_GIB > 0)"
  fi

  [ -f "${MODEL_PATH:-}/config.json" ] || problem "MODEL_PATH='${MODEL_PATH:-}' has no config.json"
  [ -n "${CACHE_DIR:-}" ] || problem "CACHE_DIR is not set"
  if [ -f "${ENGRAM_DIR:-}/manifest.json" ]; then
    n=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["num_shards"])' "$ENGRAM_DIR/manifest.json") || n="?"
    [ "$n" = "$N_GPUS" ] || warn "the Engram tables have $n shards, $N_GPUS GPUs are configured"
  else
    problem "ENGRAM_DIR='${ENGRAM_DIR:-}' has no manifest.json (scripts/prepare-engram.sh)"
  fi
  docker image inspect "$IMAGE" >/dev/null 2>&1 || problem "image $IMAGE not found (docker build -t $IMAGE .)"
  if [ -n "$API_KEY_FILE" ]; then
    [ -r "$API_KEY_FILE" ] || problem "API_KEY_FILE=$API_KEY_FILE is not readable"
  elif [ "$API_HOST" != 127.0.0.1 ] && [ "$API_HOST" != localhost ]; then
    warn "the API will listen on $API_HOST without a key"
  fi

  [ "$N_GPUS" = 4 ] || warn "$N_GPUS GPUs configured; only 4 were ever tested"
  [ "$MAX_NUM_SEQS" = 20 ] || warn "MAX_NUM_SEQS=$MAX_NUM_SEQS; the defaults were tested with 20"
  if command -v nvidia-smi >/dev/null 2>&1; then
    while read -r mib; do
      if ! [[ $mib =~ ^[0-9]+$ ]] || [ "$mib" -lt 80000 ]; then
        warn "a selected GPU reports '$mib' MiB; the defaults need 80 GB per GPU"
      fi
    done < <(nvidia-smi -i "$GPU_DEVICES" --query-gpu=memory.total --format=csv,noheader,nounits 2>&1)
  else
    problem "nvidia-smi not found"
  fi

  if [ "$HOST_KV" = 1 ]; then need_gib=6; fi
  need_gib=$((need_gib + RAM_TIER_GIB))
  shm=$(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9)
  avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  [ "$shm" -ge "$need_gib" ] ||
    problem "/dev/shm has $shm GiB free, the host pool and the RAM tier need $need_gib GiB (scripts/shm-clean.sh, or a larger tmpfs)"
  # The engine processes need about 36 GiB on top of the shared memory (89-97 GB in use in total with the defaults).
  [ "$avail" -ge $((need_gib + 36)) ] || problem "$avail GiB RAM available, about $((need_gib + 36)) GiB needed"
}

# Sets VOLUME_ID; it stays empty when the NVMe tier is off.
check_store() {
  [ -n "$KV_STORE_DIR" ] || return 0
  local f=$KV_STORE_DIR/.nvmekv-sentinel.json text
  if [ -r "$f" ]; then text=$(cat "$f"); else text=$(as_root cat "$f" 2>/dev/null) || text=""; fi
  VOLUME_ID=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["volume_id"])' <<<"$text" 2>/dev/null) || VOLUME_ID=""
  [ -z "$VOLUME_ID" ] || return 0
  if [ "$KV_STORE_OPTIONAL" = 1 ]; then
    warn "no valid sentinel in $KV_STORE_DIR - continuing WITHOUT the NVMe tier"
  else
    problem "no valid sentinel in $KV_STORE_DIR (disk not mounted? scripts/init-kv-store.sh creates one; KV_STORE_OPTIONAL=1 starts without the tier)"
  fi
}

# Sets KVT_CONFIG: the --kv-transfer-config JSON for the RAM tier, with the NVMe tier behind it when VOLUME_ID is set.
transfer_config() {
  local image_id="" fp=$WEIGHTS_FP
  if [ -n "$VOLUME_ID" ]; then
    image_id=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null) || image_id=unknown
    if [ -z "$fp" ]; then
      fp=$(python3 "$REPO_DIR/scripts/model-fingerprint.py" "${MODEL_PATH:-}") || { problem "could not derive WEIGHTS_FP"; fp=unknown; }
    fi
    # The row format depends on the pool: files written with and without it must never be mixed.
    if [ "$HOST_KV" = 1 ]; then fp="$fp-uni$BLOCK_TOKENS"; fi
  fi
  KVT_CONFIG=$(T_VOLUME=$VOLUME_ID T_FP=$fp T_IMAGE=$image_id T_GIB=$RAM_TIER_GIB python3 - <<'PY'
import json
import os

e = os.environ
extra = {"spec_name": "CPUOffloadingSpec", "cpu_bytes_to_use": int(e["T_GIB"]) << 30, "eviction_policy": "lru"}
if e["T_VOLUME"]:
    extra["spec_name"] = "TieringOffloadingSpec"
    extra["secondary_tiers"] = [{
        "type": "NvmekvTier", "module_path": "nvmekv.tier", "root_dir": "/nvmekv", "subdir": "cpu-tier",
        "io_threads": 8, "negative_index": True,
        "nvmekv_expect_volume_id": e["T_VOLUME"], "nvmekv_weights_fp": e["T_FP"], "nvmekv_image_id": e["T_IMAGE"],
        "nvmekv_checksum": "blake3", "nvmekv_file_fsync": False, "nvmekv_dir_fsync": "none",
        "nvmekv_single_read": True, "nvmekv_enospc": "skip",
    }]
print(json.dumps({"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_load_failure_policy": "recompute",
                  "kv_connector_extra_config": extra}, separators=(",", ":")))
PY
  )
}

# Fills the array RUN with the complete docker command.
build_command() {
  local graphs variants model e
  graphs=$(capture_sizes "$MAX_NUM_SEQS")
  variants=$(variant_sizes "$MAX_NUM_SEQS")
  model=$(basename "${MODEL_PATH:-MODEL_PATH}")

  local env=(
    CUDA_DEVICE_ORDER=PCI_BUS_ID "NVIDIA_DRIVER_CAPABILITIES=compute,utility" CUDA_DISABLE_PERF_BOOST=1
    HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TMPDIR=/root/.cache/tmp
    TRITON_CACHE_DIR=/root/.cache/triton TILELANG_CACHE_DIR=/root/.cache/tilelang CUDA_CACHE_PATH=/root/.cache/nv
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False NCCL_IB_DISABLE=1
    VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32 VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=192 VLLM_DSPARK_DRAFT_HEAD_FP8=0
    VLLM_DSV41_OPT_PROFILE=auto VLLM_DSV41_OFFLOAD_VISION_EMBED=1
    VLLM_USE_BREAKABLE_CUDAGRAPH=1 "VLLM_DSV41_SUBWIDTH_GRAPHS=$graphs:2-5"
    # Engram tables: read-only files, rows read by a CUDA host function, rows of the next chunks read ahead
    VLLM_DSV41_ENGRAM_SHM_DIR=/engram-shm VLLM_DSV41_ENGRAM_SHM_REGISTER=0 VLLM_DSV41_ENGRAM_HOSTFUNC=1
    VLLM_DSV41_ENGRAM_MADV=random "VLLM_DSV41_ENGRAM_LOOKAHEAD=$ENGRAM_LOOKAHEAD"
    "VLLM_DSV41_ENGRAM_HOSTFUNC_STATS=$STATS_INTERVAL"
    # prefill communication
    VLLM_DSV41_PREFILL_MOE_PIPE=2 VLLM_DSV41_PREFILL_2MB_OPROJ_ANY=1
  )
  local args=(
    "/models/$model" "--host=$API_HOST" "--port=$API_PORT" --sse-keep-alive-interval=15
    "--served-model-name=$SERVED_MODEL_NAME" --trust-remote-code --disable-custom-all-reduce --dtype=bfloat16
    "--tensor-parallel-size=$N_GPUS" --decode-context-parallel-size=1 --pipeline-parallel-size=1
    "--max-model-len=$MAX_MODEL_LEN" "--max-num-seqs=$MAX_NUM_SEQS" "--max-num-batched-tokens=$MAX_NUM_BATCHED_TOKENS"
    "--compilation-config={\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[$graphs],\"max_decode_cudagraph_capture_requests\":$MAX_NUM_SEQS}"
    --kv-cache-dtype=auto "--kv-cache-memory=$KV_CACHE_BYTES" --prefix-cache-retention-interval=1024
    --enable-prefix-caching --enable-prompt-tokens-details '--engram-config={"cpu_offload":true}'
    '--speculative-config={"method":"dspark","num_speculative_tokens":5,"use_local_argmax_reduction":true,"enable_adaptive_verification":true,"adaptive_verification_decay":0.95}'
    --tokenizer-mode=deepseek_v41 --enable-auto-tool-choice --tool-call-parser=deepseek_v41 --reasoning-parser=deepseek_v41
    '--structured-outputs-config={"backend":"auto","disable_any_whitespace":false}'
    "--long-prefill-token-threshold=$LONG_PREFILL_TOKEN_THRESHOLD" "--prefill-schedule-interval=$PREFILL_SCHEDULE_INTERVAL"
  )
  local volumes=(
    -v "${MODEL_PATH:-MODEL_PATH}:/models/$model:ro"
    -v "${CACHE_DIR:-CACHE_DIR}:/root/.cache"
    -v "${ENGRAM_DIR:-ENGRAM_DIR}:/engram-shm:ro"
  )

  if [ "$HOST_KV" = 1 ]; then
    env+=(
      VLLM_DSV41_HOST_KV_OFFLOAD=1 "VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE=$BLOCK_TOKENS"
      "VLLM_DSV41_UNI_SUBBLOCK_HITS=$SUBBLOCK_TOKENS" "VLLM_DSV41_UNI_RESIDENT_TOKENS=$RESIDENT_TOKENS"
      "VLLM_DSV41_UNI_VARIANT_GRAPHS=$variants:2-6" "VLLM_DSV41_HOST_KV_STATS=$STATS_INTERVAL"
    )
  fi
  if [ "$RAM_TIER_GIB" -gt 0 ]; then
    transfer_config
    env+=(VLLM_KV_OFFLOAD_REPLICATED_WRITER_RANK=0)
    if [ "$HOST_KV" = 1 ]; then env+=("VLLM_DSV41_UNI_TIER_ROW_BYTES=$((ROW_BYTES_PER_TOKEN * BLOCK_TOKENS))"); fi
    args+=("--kv-transfer-config=$KVT_CONFIG")
    if [ -n "$VOLUME_ID" ]; then volumes+=(-v "$KV_STORE_DIR:/nvmekv"); fi
  fi
  local -a extra_env=() extra_args=()
  read -ra extra_env <<<"${EXTRA_ENV:-}"
  read -ra extra_args <<<"${EXTRA_ARGS:-}"
  env+=("${extra_env[@]}")
  args+=("${extra_args[@]}")

  RUN=(
    docker run -d --name "$CONTAINER_NAME" --network host --ipc host --pid host
    --gpus "\"device=$GPU_DEVICES\"" --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
  )
  if [ "$PRIVILEGED" = 1 ]; then RUN+=(--privileged); fi
  for e in "${env[@]}"; do RUN+=(-e "$e"); done
  # Only the name: docker takes the value from this script's environment, so it never shows up in a command line.
  if [ -n "$API_KEY_FILE" ]; then RUN+=(-e VLLM_API_KEY); fi
  RUN+=("${volumes[@]}" "$IMAGE" "${args[@]}")
}

# One option per line, quoted so that the output can be pasted into a shell.
print_command() {
  local a line="" sep=$' \\\n  '
  for a in "${RUN[@]}"; do
    case "$a" in -* | "$IMAGE") line+="$sep" ;; *) line+=" " ;; esac
    if [[ $a =~ ^[A-Za-z0-9_./:=,@%+-]+$ ]]; then line+=$a; else line+="'${a//\'/\'\\\'\'}'"; fi
  done
  echo "${line# }"
}

do_stop() {
  need docker
  if exists; then
    mkdir -p "$LOG_DIR"
    # A graceful stop lets nvmekv write its "clean" marker. After a kill, the files of that run are never trusted again.
    docker stop -t 60 "$CONTAINER_NAME" >/dev/null || true
    docker logs "$CONTAINER_NAME" >"$LOG_DIR/$CONTAINER_NAME-$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
    docker rm -f "$CONTAINER_NAME" >/dev/null
    echo "stopped, log in $LOG_DIR"
  else
    echo "container $CONTAINER_NAME does not exist"
  fi
  "$REPO_DIR/scripts/shm-clean.sh" --wait || warn "/dev/shm was not cleaned up"
}

do_start() {
  local i
  need docker
  if exists; then die "container $CONTAINER_NAME exists already (scripts/launch.sh stop)"; fi
  "$REPO_DIR/scripts/shm-clean.sh" || warn "/dev/shm was not cleaned up"
  preflight
  check_store
  build_command
  [ "$PROBLEMS" = 0 ] || die "$PROBLEMS check(s) failed, nothing was started"
  mkdir -p "$CACHE_DIR/tmp"
  if [ -n "$API_KEY_FILE" ]; then
    VLLM_API_KEY=$(head -n 1 "$API_KEY_FILE")
    [ -n "$VLLM_API_KEY" ] || die "API_KEY_FILE is empty"
    export VLLM_API_KEY
  fi
  "${RUN[@]}" >/dev/null
  echo "started $CONTAINER_NAME, waiting up to $START_TIMEOUT_MIN min for port $API_PORT (the first start compiles kernels)"
  for ((i = 0; i < START_TIMEOUT_MIN * 12; i++)); do
    if health; then echo "ready"; return 0; fi
    running || { docker logs --tail 60 "$CONTAINER_NAME" >&2 || true; die "the container exited"; }
    sleep 5
  done
  die "not ready after $START_TIMEOUT_MIN minutes; the container is still running (scripts/launch.sh logs)"
}

case "$CMD" in
  start) do_start ;;
  stop) do_stop ;;
  restart) do_stop; do_start ;;
  logs) exec docker logs -f --tail 200 "$CONTAINER_NAME" ;;
  status)
    if running; then echo "container: running"; else echo "container: not running"; fi
    if health; then echo "health: ok"; else echo "health: no answer on port $API_PORT"; exit 1; fi
    ;;
  dry-run)
    preflight
    check_store
    build_command
    print_command
    echo "dry run: nothing was started, $PROBLEMS check(s) failed" >&2
    ;;
esac
