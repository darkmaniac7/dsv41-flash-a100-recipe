#!/usr/bin/env bash
# serve.sh - DeepSeek-V4.1-Flash-1214 on 4x A100 80GB: one TP4 replica of the dsv41-sm80-hostkv engine, 1M context.
#            With 8 GPUs, a second replica (r2) runs on the other four.
#
#   serve.sh start   [r1|r2]   (re)start a replica (default r1): warm the Engram tables, docker run, wait for /health,
#                              warm again
#   serve.sh stop    [r1|r2]   graceful stop, the engine log is saved in $LOG_DIR
#   serve.sh status  [r1|r2]
#   serve.sh warm              read the Engram tables into the page cache
#   serve.sh dry-run [r1|r2]   print the docker command, start nothing
#
# Profiles (see CHANGELOG.md). Patched engine files are built once by ./build_engine_patches.sh, mounted read-only and
# checked against their MANIFEST.sha256 at every start:
#   SPEC_PROFILE=f4 (default)     F4 drafter upgrade: 7-token drafts, two-tier width policy, prefix-causal draft block
#               =k5               the engine as shipped, 5-token drafts
#   ROUTER_PROFILE=m16 (default)  router fix for 9-16 rows per step (exact)
#                 =stock          the engine's router as shipped
#   PREFILL_PROFILE=pg1 (default) NCCL P2P across the PCIe root complex, pairwise Engram all-to-all, 32 Engram reader
#                                 threads (one patch set)
#                  =x1            the NCCL settings and 16 reader threads only, no patched files
#                  =stock         the engine as shipped
#
# Settings come from the environment, or from the file named by SERVE_ENV (default: serve.env next to this script).
# See serve.env.example. The engine command line follows build_command() in the engine's scripts/launch.sh with
# HOST_KV=0 and these differences:
#   - no --privileged, no host network/IPC/PID: bridge network, port published on PUBLISH_ADDR (default 127.0.0.1; any
#     other address requires API_KEY_FILE), private IPC with --shm-size sized for the RAM tier; --cap-drop ALL and
#     no-new-privileges (HARDEN=1, the default)
#   - GPU device nodes passed explicitly with --device (PIN_DEVICES=1, the default; see the README, troubleshooting)
#   - usage statistics off; image URLs restricted to data: (no server-side fetching of URLs, no redirects)
#   - RAM tier 24 GiB per replica (the engine's default is 48), so that on 8 GPUs two replicas plus the Engram tables
#     fit in the page cache of a 377 GB host
#   - Engram tables read into the page cache before docker run and again after /health
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
SERVE_ENV=${SERVE_ENV:-$HERE/serve.env}
# shellcheck disable=SC1090
[ -f "$SERVE_ENV" ] && . "$SERVE_ENV"

IMAGE=${IMAGE:-dsv41-sm80-hostkv:d79c4c9}
MODEL_DIR=${MODEL_DIR:-}
ENGRAM_DIR=${ENGRAM_DIR:-}
CACHE_ROOT=${CACHE_ROOT:-}
STATE_DIR=${STATE_DIR:-${CACHE_ROOT:+$CACHE_ROOT/state}}
LOG_DIR=${LOG_DIR:-${CACHE_ROOT:+$CACHE_ROOT/logs}}
CONTAINER_PREFIX=${CONTAINER_PREFIX:-dsv41}
R1_GPUS=${R1_GPUS:-0,1,2,3}; R1_PORT=${R1_PORT:-8001}
R2_GPUS=${R2_GPUS:-4,5,6,7}; R2_PORT=${R2_PORT:-8002}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-deepseek-v4.1-flash}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-20}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-4096}
KV_CACHE_BYTES=${KV_CACHE_BYTES:-3000000000}
RAM_TIER_GIB=${RAM_TIER_GIB:-24}
HARDEN=${HARDEN:-1}
PIN_DEVICES=${PIN_DEVICES:-1}
API_KEY_FILE=${API_KEY_FILE:-}
PUBLISH_ADDR=${PUBLISH_ADDR:-127.0.0.1}
SPEC_PROFILE=${SPEC_PROFILE:-f4}
ROUTER_PROFILE=${ROUTER_PROFILE:-m16}
PREFILL_PROFILE=${PREFILL_PROFILE:-pg1}
F4_DIR=${F4_DIR:-$HERE/f4/out}
M16_DIR=${M16_DIR:-$HERE/m16/out}
PG1_DIR=${PG1_DIR:-$HERE/pg1/out}
[ "$PUBLISH_ADDR" = localhost ] && PUBLISH_ADDR=127.0.0.1
START_TIMEOUT_S=${START_TIMEOUT_S:-3600}
EXTRA_ENV=${EXTRA_ENV:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

CMD=${1:-}; R=${2:-}
case $CMD in start | stop | dry-run) R=${R:-r1} ;; esac
die() { echo "serve.sh: $*" >&2; exit 1; }
log() {
  local l; l="$(date '+%F %T') [${R:-all}] $*"; echo "$l"
  if [ -n "$LOG_DIR" ]; then mkdir -p "$LOG_DIR" && echo "$l" >>"$LOG_DIR/serve.log"; fi
}

replica() {
  case $1 in
    r1) GPUS=$R1_GPUS; PORT=$R1_PORT ;;
    r2) GPUS=$R2_GPUS; PORT=$R2_PORT ;;
    *) die "replica must be r1 or r2" ;;
  esac
  NAME=$CONTAINER_PREFIX-$1
  CACHE=$CACHE_ROOT/cache-$1
}

check_settings() {
  [ -n "$CACHE_ROOT" ] || die "CACHE_ROOT is not set"
  [ -f "$MODEL_DIR/config.json" ] || die "MODEL_DIR='$MODEL_DIR' has no config.json"
  [ -f "$MODEL_DIR/model.safetensors.index.json" ] || die "MODEL_DIR='$MODEL_DIR' has no model.safetensors.index.json"
  [ -f "$ENGRAM_DIR/manifest.json" ] || die "ENGRAM_DIR='$ENGRAM_DIR' has no manifest.json (run the engine's scripts/prepare-engram.sh)"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE not found (build it from the engine repository)"
  [ -z "$API_KEY_FILE" ] || [ -r "$API_KEY_FILE" ] || die "API_KEY_FILE=$API_KEY_FILE is not readable"
  case $SPEC_PROFILE in
    f4) need_set "$F4_DIR" f4 SPEC_PROFILE=k5 ;;
    k5) ;;
    *) die "SPEC_PROFILE must be f4 or k5" ;;
  esac
  case $ROUTER_PROFILE in
    m16) need_set "$M16_DIR" m16 ROUTER_PROFILE=stock ;;
    stock) ;;
    *) die "ROUTER_PROFILE must be m16 or stock" ;;
  esac
  case $PREFILL_PROFILE in
    pg1) need_set "$PG1_DIR" pg1 PREFILL_PROFILE=x1 ;;
    x1 | stock) ;;
    *) die "PREFILL_PROFILE must be pg1, x1 or stock" ;;
  esac
  case $PUBLISH_ADDR in
    127.0.0.1) ;;
    *) [ -n "$API_KEY_FILE" ] || die "PUBLISH_ADDR=$PUBLISH_ADDR makes the API reachable from the network: set API_KEY_FILE, or keep 127.0.0.1 and put HAProxy in front" ;;
  esac
}

# address to reach the published port from this host
local_addr() {
  if [ "$PUBLISH_ADDR" = 0.0.0.0 ]; then echo 127.0.0.1; else echo "$PUBLISH_ADDR"; fi
}

# 1, 2, 4, ... below MAX_NUM_SEQS, then MAX_NUM_SEQS itself (20 -> 1,2,4,8,16,20), as in the engine's launcher
capture_sizes() {
  local n=1 out=""
  while [ "$n" -lt "$1" ]; do out+="$n,"; n=$((n * 2)); done
  echo "$out$1"
}

# Directories the model dir's symlinks point into (an OU view links to the official checkpoint and to the overlay).
# Each one is mounted read-only at the same path, so the links resolve inside the container.
link_roots() {
  local m; m=$(readlink -f "$MODEL_DIR")
  find "$m/" -maxdepth 1 -type l -print0 | xargs -0 -r -n1 readlink -f | xargs -r -n1 dirname | sort -u | grep -vxF "$m"
}

# --device for each GPU of the replica plus the control nodes. The /dev/nvidiaN number is the GPU's minor number,
# which is often NOT its nvidia-smi index, so it is read from nvidia-smi.
device_args() {
  local i m d
  for i in ${GPUS//,/ }; do
    m=$(nvidia-smi -q -i "$i" 2>/dev/null | awk -F': *' '/Minor Number/ {print $2; exit}')
    [[ $m =~ ^[0-9]+$ ]] || die "could not read the minor number of GPU $i"
    [ -e "/dev/nvidia$m" ] || die "/dev/nvidia$m (GPU $i) does not exist"
    printf '%s\n' --device "/dev/nvidia$m"
  done
  for d in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset; do
    [ -e "$d" ] && printf '%s\n' --device "$d"
  done
}

# Patched engine files: check them against their MANIFEST and mount them read-only over the image's copies
PATCH_SITE=/usr/local/lib/python3.14/dist-packages
need_set() {   # DIR SET FALLBACK
  [ -f "$1/MANIFEST.sha256" ] ||
    die "the $2 profile needs its engine files in $1: run ./build_engine_patches.sh once (or set $3)"
}
patch_mounts() {   # DIR SET
  local _sha name _arrow rel
  ( cd "$1" && grep -v '^#' MANIFEST.sha256 | awk 'NF {print $1"  "$2}' | sha256sum --quiet -c - ) ||
    die "the $2 engine files in $1 do not match their MANIFEST.sha256 (rebuild with ./build_engine_patches.sh $2)"
  while read -r _sha name _arrow rel _; do
    [ -n "$rel" ] && printf '%s\n' -v "$(readlink -f "$1/$name"):$PATCH_SITE/$rel:ro"
  done < <(grep -v '^#' "$1/MANIFEST.sha256")
}

build_command() {
  local m G shm=8 e root nspec=5 penv=()
  m=$(readlink -f "$MODEL_DIR")
  G=$(capture_sizes "$MAX_NUM_SEQS")
  if [ "$SPEC_PROFILE" = f4 ]; then nspec=7; penv=(VLLM_DSV41_EXT_K=7 VLLM_DSPARK_CAUSAL_PREFIX=5); fi
  if [ "$ROUTER_PROFILE" = m16 ]; then penv+=(VLLM_DSV41_ROUTER_M16_NOALIGN=1); fi
  case $PREFILL_PROFILE in
    pg1) penv+=(NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4 VLLM_DSV41_ENGRAM_HOSTFUNC_THREADS=32
           VLLM_DSV41_PG_ENGRAM_A2A=pairwise) ;;
    x1) penv+=(NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4 VLLM_DSV41_ENGRAM_HOSTFUNC_THREADS=16) ;;
  esac
  local args=("/models/$(basename "$m")" --host=0.0.0.0 "--port=$PORT" --sse-keep-alive-interval=15
    "--served-model-name=$SERVED_MODEL_NAME" --trust-remote-code --disable-custom-all-reduce --dtype=bfloat16
    --tensor-parallel-size=4 --decode-context-parallel-size=1 --pipeline-parallel-size=1
    "--max-model-len=$MAX_MODEL_LEN" "--max-num-seqs=$MAX_NUM_SEQS" "--max-num-batched-tokens=$MAX_NUM_BATCHED_TOKENS"
    "--compilation-config={\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[$G],\"max_decode_cudagraph_capture_requests\":$MAX_NUM_SEQS}"
    --kv-cache-dtype=auto "--kv-cache-memory=$KV_CACHE_BYTES" --prefix-cache-retention-interval=1024
    --enable-prefix-caching --enable-prompt-tokens-details '--engram-config={"cpu_offload":true}'
    "--speculative-config={\"method\":\"dspark\",\"num_speculative_tokens\":$nspec,\"use_local_argmax_reduction\":true,\"enable_adaptive_verification\":true,\"adaptive_verification_decay\":0.95}"
    --tokenizer-mode=deepseek_v41 --enable-auto-tool-choice --tool-call-parser=deepseek_v41 --reasoning-parser=deepseek_v41
    '--structured-outputs-config={"backend":"auto","disable_any_whitespace":false}'
    --long-prefill-token-threshold=2048 --prefill-schedule-interval=4
    --allowed-media-domains=example.invalid)
  local env=(CUDA_DEVICE_ORDER=PCI_BUS_ID "NVIDIA_DRIVER_CAPABILITIES=compute,utility" CUDA_DISABLE_PERF_BOOST=1
    HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TMPDIR=/root/.cache/tmp
    TRITON_CACHE_DIR=/root/.cache/triton TILELANG_CACHE_DIR=/root/.cache/tilelang CUDA_CACHE_PATH=/root/.cache/nv
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False NCCL_IB_DISABLE=1
    VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32 VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=192 VLLM_DSPARK_DRAFT_HEAD_FP8=0
    VLLM_DSV41_OPT_PROFILE=auto VLLM_DSV41_OFFLOAD_VISION_EMBED=1
    VLLM_USE_BREAKABLE_CUDAGRAPH=1 "VLLM_DSV41_SUBWIDTH_GRAPHS=$G:2-$nspec" "${penv[@]}"
    VLLM_DSV41_ENGRAM_SHM_DIR=/engram-shm VLLM_DSV41_ENGRAM_SHM_REGISTER=0 VLLM_DSV41_ENGRAM_HOSTFUNC=1
    VLLM_DSV41_ENGRAM_MADV=random VLLM_DSV41_ENGRAM_LOOKAHEAD=1 VLLM_DSV41_ENGRAM_HOSTFUNC_STATS=60
    VLLM_DSV41_PREFILL_MOE_PIPE=2 VLLM_DSV41_PREFILL_2MB_OPROJ_ANY=1
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_MEDIA_URL_ALLOW_REDIRECTS=0)
  if [ "$RAM_TIER_GIB" -gt 0 ]; then
    env+=(VLLM_KV_OFFLOAD_REPLICATED_WRITER_RANK=0)
    args+=("--kv-transfer-config={\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"spec_name\":\"CPUOffloadingSpec\",\"cpu_bytes_to_use\":$((RAM_TIER_GIB << 30)),\"eviction_policy\":\"lru\"}}")
    shm=$((RAM_TIER_GIB + 16))
  fi
  RUN=(docker run -d --name "$NAME" --restart no -p "$PUBLISH_ADDR:$PORT:$PORT" --ipc private "--shm-size=${shm}g"
    --gpus "\"device=$GPUS\"" --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576)
  if [ "$HARDEN" = 1 ]; then RUN+=(--cap-drop ALL --security-opt no-new-privileges); fi
  if [ "$PIN_DEVICES" = 1 ]; then
    local devs; devs=$(device_args) || exit 1
    [ -n "$devs" ] && mapfile -t -O "${#RUN[@]}" RUN <<<"$devs"
  fi
  local xe=() xa=()
  read -ra xe <<<"$EXTRA_ENV"; env+=("${xe[@]}")
  read -ra xa <<<"$EXTRA_ARGS"; args+=("${xa[@]}")
  for e in "${env[@]}"; do RUN+=(-e "$e"); done
  # Only the variable name: docker takes the value from this script's environment, so the key never shows up in
  # a command line or in `docker inspect` output of this script's process.
  if [ -n "$API_KEY_FILE" ]; then RUN+=(-e VLLM_API_KEY); fi
  while read -r root; do
    [ -n "$root" ] && RUN+=(-v "$root:$root:ro")
  done < <(link_roots)
  local pset dir mnts
  for pset in f4 m16 pg1; do
    case $pset in
      f4) [ "$SPEC_PROFILE" = f4 ] || continue; dir=$F4_DIR ;;
      m16) [ "$ROUTER_PROFILE" = m16 ] || continue; dir=$M16_DIR ;;
      pg1) [ "$PREFILL_PROFILE" = pg1 ] || continue; dir=$PG1_DIR ;;
    esac
    mnts=$(patch_mounts "$dir" "$pset") || exit 1
    [ -n "$mnts" ] && mapfile -t -O "${#RUN[@]}" RUN <<<"$mnts"
  done
  RUN+=(-v "$m:/models/$(basename "$m"):ro" -v "$CACHE:/root/.cache" -v "$(readlink -f "$ENGRAM_DIR"):/engram-shm:ro"
    "$IMAGE" "${args[@]}")
}

warm() {
  local t0; t0=$(date +%s)
  [ -f "$ENGRAM_DIR/manifest.json" ] || die "ENGRAM_DIR='$ENGRAM_DIR' has no manifest.json"
  ( cd "$ENGRAM_DIR" && for f in *.bin; do dd if="$f" of=/dev/null bs=16M status=none & done; wait )
  log "Engram tables read into the page cache in $(($(date +%s) - t0)) s"
}

stop() {
  if docker container inspect "$NAME" >/dev/null 2>&1; then
    log "stopping $NAME"
    docker stop -t 90 "$NAME" >/dev/null
    docker logs "$NAME" >"$LOG_DIR/$NAME-$(date +%Y%m%d-%H%M%S).log" 2>&1
    docker rm "$NAME" >/dev/null
  fi
  rm -f "$STATE_DIR/$R.ready"
}

start() {
  check_settings
  mkdir -p "$STATE_DIR" "$LOG_DIR" "$CACHE/tmp"
  stop
  warm
  build_command
  printf '%q ' "${RUN[@]}" >"$STATE_DIR/$R.docker_run.txt"; echo >>"$STATE_DIR/$R.docker_run.txt"
  if [ -n "$API_KEY_FILE" ]; then
    VLLM_API_KEY=$(head -n 1 "$API_KEY_FILE"); [ -n "$VLLM_API_KEY" ] || die "API_KEY_FILE is empty"; export VLLM_API_KEY
  fi
  log "power limit of GPUs $GPUS: $(nvidia-smi -i "$GPUS" --query-gpu=power.limit --format=csv,noheader,nounits | tr '\n' ' ')"
  "${RUN[@]}" >/dev/null || { log "FAIL: docker run"; exit 1; }
  log "started $NAME ($MODEL_DIR, $IMAGE, spec=$SPEC_PROFILE, router=$ROUTER_PROFILE, prefill=$PREFILL_PROFILE) on GPUs $GPUS, $PUBLISH_ADDR:$PORT (harden=$HARDEN, pin_devices=$PIN_DEVICES)"
  local t0 url; t0=$(date +%s); url="http://$(local_addr):$PORT/health"
  until curl -sf -m 5 "$url" >/dev/null; do
    [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ] || { log "FAIL: container exited (docker logs $NAME)"; exit 1; }
    [ $(($(date +%s) - t0)) -gt "$START_TIMEOUT_S" ] && { log "FAIL: no /health after $START_TIMEOUT_S s"; exit 1; }
    sleep 10
  done
  log "/health OK after $(($(date +%s) - t0)) s"
  warm   # the checkpoint load streamed ~476 GB through the page cache and pushed the tables out
  date '+%F %T' >"$STATE_DIR/$R.ready"
  log "READY $NAME on $PUBLISH_ADDR:$PORT"
}

status() {
  local r s list=${1:-r1}
  # r2 is listed only when asked for or when its container exists (8-GPU servers)
  [ -z "${1:-}" ] && docker container inspect "$CONTAINER_PREFIX-r2" >/dev/null 2>&1 && list="r1 r2"
  for r in $list; do
    replica "$r"
    s=$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null | head -1)
    printf '%s GPUs %s port %s container %s health %s ready %s\n' "$r" "$GPUS" "$PORT" "${s:-none}" \
      "$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://$(local_addr):$PORT/health")" \
      "$(cat "$STATE_DIR/$r.ready" 2>/dev/null || echo no)"
  done
}

case $CMD in
  start) replica "$R"; start ;;
  stop) [ -n "$CACHE_ROOT" ] || die "CACHE_ROOT is not set"; replica "$R"; stop ;;
  status) status "$R" ;;
  warm) warm ;;
  dry-run) replica "$R"; check_settings; build_command; printf '%q ' "${RUN[@]}"; echo ;;
  *) sed -n 2,23p "$0"; exit 2 ;;
esac
