#!/usr/bin/env bash
# serve.sh - DeepSeek-V4.1-Flash-1214 on 4x A100 80GB: one TP4 replica of the dsv41-sm80-hostkv engine, 1M context.
#            With 8 GPUs, a second replica (r2) runs on the other four.
#
#   serve.sh start   [r1|r2]   (re)start a replica (default r1): warm the Engram tables, docker run, wait for /health,
#                              warm again (set DRY_RUN=1 to print the docker command without starting)
#   serve.sh stop    [r1|r2]   graceful stop, the engine log is saved in $LOG_DIR
#   serve.sh status  [r1|r2]
#   serve.sh warm              read the Engram tables into the page cache
#   serve.sh dry-run [r1|r2]   print the docker command, start nothing
#
# Profiles (see CHANGELOG.md). Patched engine files and native extensions are built once by ./build_engine_patches.sh,
# mounted read-only and checked against their MANIFEST.sha256 at every start:
#   SPEC_PROFILE=v4 (default)     v4 stack: v3 decode stack + Tree-DSpark (sampled-only T>0, KS=5,7,9, per-request T=0
#                                 and penalty linear bypass) + Prompt-Lookup Copy Drafts (PLD k=32) + static ratio-2
#                                 compressor rings preserving full 2.61M-token GPU KV cache (pair with S4b overlay)
#               =v3               prior v3 decode stack + dynamic K=7/9 draft block (byte-identical rollback, S4b overlay)
#               =v3-stock         v3 decode stack tuned for stock drafter weights (K=7, zero drafter overlay)
#               =v3-k7            v3 decode stack with fixed K=7 draft block (with S4b drafter overlay)
#               =f4               F4 drafter upgrade (7-token drafts, prior release rollback)
#               =k5               the engine as shipped, 5-token drafts
#   ROUTER_PROFILE=m16 (default)  router fix for 9-16 rows per step (included in v3/v4)
#                 =stock          the engine's router as shipped
#   PREFILL_PROFILE=pg1 (default) NCCL P2P across the PCIe root complex, pairwise Engram all-to-all, 32 Engram reader
#                                 threads
#                  =x1            the NCCL settings and 16 reader threads only, no patched files
#                  =stock         the engine as shipped
#   CHERRY_PROFILE=auto (default) hybrid AVX2/OpenMP Engram eager-prefill + stability pack (on for v4/v3*, off for f4/k5)
#                 =on | off       force the pack on or off
#
# Optional v4 toggles (default on for SPEC_PROFILE=v4, off for v3/f4/k5):
#   TREE_SPEC=1 | 0, TREE_SAMPLED_ONLY=1 | 0, TREE_KS=5,7,9
#   PLD_PROFILE=k32 | k24 | k16 | off, STATIC_COMP_RING=1 | 0
#   GEN_TOP_P=0.95 | off (sets --override-generation-config={"temperature":1.0,"top_p":...} on v4; off on v3/f4/k5)
#   WARM_PTE=1 | 0 (default 1: run one 64K warmup prefill after /health to populate /engram-shm PTEs)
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
SPEC_PROFILE=${SPEC_PROFILE:-v4}
ROUTER_PROFILE=${ROUTER_PROFILE:-m16}
PREFILL_PROFILE=${PREFILL_PROFILE:-pg1}
CHERRY_PROFILE=${CHERRY_PROFILE:-auto}
V4_DIR=${V4_DIR:-$HERE/v4/out}
V3_DIR=${V3_DIR:-$HERE/v3/out}
CHERRY_DIR=${CHERRY_DIR:-$HERE/cherry/out}
F4_DIR=${F4_DIR:-$HERE/f4/out}
M16_DIR=${M16_DIR:-$HERE/m16/out}
PG1_DIR=${PG1_DIR:-$HERE/pg1/out}
WARM_PTE=${WARM_PTE:-1}
DRY_RUN=${DRY_RUN:-0}
[ "$PUBLISH_ADDR" = localhost ] && PUBLISH_ADDR=127.0.0.1
START_TIMEOUT_S=${START_TIMEOUT_S:-3600}
EXTRA_ENV=${EXTRA_ENV:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

CMD=${1:-}; R=${2:-}
case $CMD in start | stop | dry-run) R=${R:-r1} ;; esac
die() { echo "serve.sh: $*" >&2; exit 1; }
log() {
  local l; l="$(date '+%F %T') [${R:-all}] $*"
  if [ "$DRY_RUN" = 1 ] || [ "$CMD" = dry-run ]; then
    echo "$l" >&2
  else
    echo "$l"
    if [ -n "$LOG_DIR" ]; then mkdir -p "$LOG_DIR" && echo "$l" >>"$LOG_DIR/serve.log"; fi
  fi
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

eff_cherry() {
  case $CHERRY_PROFILE in
    auto)
      case $SPEC_PROFILE in
        v4 | v3 | v3-stock | v3-k7) echo on ;;
        *) echo off ;;
      esac ;;
    on | off) echo "$CHERRY_PROFILE" ;;
    *) die "CHERRY_PROFILE must be auto, on or off" ;;
  esac
}

eff_tree() {
  if [ "$SPEC_PROFILE" = v4 ]; then
    echo "${TREE_SPEC:-1}"
  else
    echo 0
  fi
}

eff_pld() {
  if [ "$SPEC_PROFILE" = v4 ]; then
    echo "${PLD_PROFILE:-k32}"
  else
    echo off
  fi
}

eff_gen_top_p() {
  if [ "$SPEC_PROFILE" = v4 ]; then
    echo "${GEN_TOP_P:-0.95}"
  else
    echo "${GEN_TOP_P:-off}"
  fi
}

is_v3_plus() {
  case $SPEC_PROFILE in v4 | v3 | v3-stock | v3-k7) return 0 ;; *) return 1 ;; esac
}

check_settings() {
  local cprof tprof pprof
  [ -n "$CACHE_ROOT" ] || die "CACHE_ROOT is not set"
  [ -f "$MODEL_DIR/config.json" ] || die "MODEL_DIR='$MODEL_DIR' has no config.json"
  [ -f "$MODEL_DIR/model.safetensors.index.json" ] || die "MODEL_DIR='$MODEL_DIR' has no model.safetensors.index.json"
  [ -f "$ENGRAM_DIR/manifest.json" ] || die "ENGRAM_DIR='$ENGRAM_DIR' has no manifest.json (run the engine's scripts/prepare-engram.sh)"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE not found (build it from the engine repository)"
  [ -z "$API_KEY_FILE" ] || [ -r "$API_KEY_FILE" ] || die "API_KEY_FILE=$API_KEY_FILE is not readable"
  case $SPEC_PROFILE in
    v4)
      need_set "$V3_DIR" v3 SPEC_PROFILE=f4 _dsv41_kopt.so _dsv41_densew4.so
      tprof=$(eff_tree); pprof=$(eff_pld)
      case $tprof in 0|1) ;; *) die "TREE_SPEC must be 0 or 1" ;; esac
      case $pprof in off|k16|k24|k32) ;; *) die "PLD_PROFILE must be off, k16, k24 or k32" ;; esac
      if [ "$tprof" = 1 ] || [ "$pprof" != off ]; then
        local reqs=()
        [ "$tprof" = 1 ] && reqs+=(_dsv41_tree.so)
        [ "$pprof" != off ] && reqs+=(_dsv41_pld.so)
        need_set "$V4_DIR" v4 SPEC_PROFILE=v3 "${reqs[@]}"
      fi ;;
    v3 | v3-stock | v3-k7)
      need_set "$V3_DIR" v3 SPEC_PROFILE=f4 _dsv41_kopt.so _dsv41_densew4.so ;;
    f4) need_set "$F4_DIR" f4 SPEC_PROFILE=k5 ;;
    k5) ;;
    *) die "SPEC_PROFILE must be v4, v3, v3-stock, v3-k7, f4 or k5" ;;
  esac
  case $ROUTER_PROFILE in
    m16)
      if ! is_v3_plus; then need_set "$M16_DIR" m16 ROUTER_PROFILE=stock; fi ;;
    stock) ;;
    *) die "ROUTER_PROFILE must be m16 or stock" ;;
  esac
  case $PREFILL_PROFILE in
    pg1) need_set "$PG1_DIR" pg1 PREFILL_PROFILE=x1 ;;
    x1 | stock) ;;
    *) die "PREFILL_PROFILE must be pg1, x1 or stock" ;;
  esac
  cprof=$(eff_cherry) || exit 1
  if [ "$cprof" = on ]; then
    need_set "$CHERRY_DIR" cherry CHERRY_PROFILE=off _dsv41_engram_cpu.so
  fi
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

# Build dynamic K=7/9 subwidth graph spec from capture sizes (20 -> "1,2:2-9;4,8,16,20:2-7")
v3_subwidth_spec() {
  local g=$1 lo="" hi="" s
  local IFS=,
  for s in $g; do
    if [ "$s" -le 2 ]; then lo+="${lo:+,}$s"; else hi+="${hi:+,}$s"; fi
  done
  if [ -n "$lo" ] && [ -n "$hi" ]; then echo "$lo:2-9;$hi:2-7"
  elif [ -n "$lo" ]; then echo "$lo:2-9"
  else echo "$hi:2-7"
  fi
}

# Build PLD subwidth graph spec from capture sizes + PLD widths (20, k32 -> "1,2:2-10;4,8,16,20:2-8;1:17")
v4_pld_subwidth_spec() {
  local g=$1 pld_k=$2 widths=$3 lo="" hi="" s out="" pw
  local IFS=,
  for s in $g; do
    if [ "$s" -le 2 ]; then lo+="${lo:+,}$s"; else hi+="${hi:+,}$s"; fi
  done
  if [ -n "$lo" ] && [ -n "$hi" ]; then out="$lo:2-10;$hi:2-8"
  elif [ -n "$lo" ]; then out="$lo:2-10"
  else out="$hi:2-8"
  fi
  for pw in $widths; do
    if [ "$pw" -gt 9 ] && [ "$pw" -lt "$pld_k" ]; then
      out+=";1:$((pw + 1))"
    fi
  done
  echo "$out"
}

# Directories the model dir's symlinks point into (a view links to the base checkpoint and overlay files).
# Each one is mounted read-only at the same path, so the links resolve inside the container.
link_roots() {
  local m; m=$(readlink -f "$MODEL_DIR")
  find "$m/" -maxdepth 1 -type l -print0 | xargs -0 -r -n1 readlink -f | xargs -r -n1 dirname | sort -u | grep -vxF "$m" || true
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

# Patched engine files and native extensions: check them against their MANIFEST and mount them read-only.
# Destinations starting with / mount directly; relative destinations mount under $PATCH_SITE.
PATCH_SITE=/usr/local/lib/python3.14/dist-packages
need_set() {   # DIR SET FALLBACK [REQUIRED_FILE ...]
  local dir=$1 set=$2 fallback=$3 req
  shift 3
  [ -f "$dir/MANIFEST.sha256" ] ||
    die "the $set profile needs its engine files in $dir: run ./build_engine_patches.sh once (or set $fallback)"
  for req in "$@"; do
    grep -Eq "^[0-9a-f]{64}  ${req}  ->" "$dir/MANIFEST.sha256" && [ -f "$dir/$req" ] ||
      die "the $set profile is missing native library $req in $dir: rebuild without --skip-native (./build_engine_patches.sh $set)"
  done
}
patch_mounts() {   # DIR SET [EXCLUDE_CSV]
  local dir=$1 set=$2 excl=${3:-} _sha name _arrow rel dst
  ( cd "$dir" && grep -v '^#' MANIFEST.sha256 | awk 'NF {print $1"  "$2}' | sha256sum --quiet -c - ) ||
    die "the $set engine files in $dir do not match their MANIFEST.sha256 (rebuild with ./build_engine_patches.sh $set)"
  while read -r _sha name _arrow rel _; do
    [ -n "$rel" ] || continue
    case ",$excl," in *",$name,"*) continue ;; esac
    case $rel in
      /*) dst=$rel ;;
      *) dst="$PATCH_SITE/$rel" ;;
    esac
    printf '%s\n' -v "$(readlink -f "$dir/$name"):$dst:ro"
  done < <(grep -v '^#' "$dir/MANIFEST.sha256")
}

build_command() {
  local m G shm=8 e root nspec=5 subw penv=() cargs=() cprof tprof pprof gtopp idx_logits_mb=32 long_prefill_thr=2048
  m=$(readlink -f "$MODEL_DIR")
  G=$(capture_sizes "$MAX_NUM_SEQS")
  cprof=$(eff_cherry) || exit 1
  tprof=$(eff_tree)
  pprof=$(eff_pld)
  gtopp=$(eff_gen_top_p)
  case $SPEC_PROFILE in
    v4 | v3 | v3-stock | v3-k7)
      penv=(VLLM_DSPARK_CAUSAL_PREFIX=5
            VLLM_DSV41_KOPT_LIB=/kopt/_dsv41_kopt.so
            VLLM_DSV41_MARKOV_CUDA=1 VLLM_DSV41_MARKOV_NBLK=512
            VLLM_DSV41_CTX_KV_FUSED=1 VLLM_DSV41_SWA_META_FUSED=1
            VLLM_DSV41_DENSE_TP4_M64=1 VLLM_DSV41_DENSE_TP4_M64_DECODE_ONLY=1
            VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES=4096 VLLM_DSV41_AMPERE_AG_MAX_ROWS=16
            VLLM_DSV41_DENSEW4_LIB=/dw4/_dsv41_densew4.so
            VLLM_DSV41_LMHEAD_INT8=both VLLM_DSV41_LMHEAD_INT8_GS=128
            VLLM_DSV41_LMHEAD_INT8_MAX_M=4096 VLLM_DSV41_LMHEAD_INT8_FREE_BF16=1
            VLLM_DSV41_MOE_W2_DYN=1 VLLM_DSV41_MOE_W2_DYN_THRESH=22)
      if [ "$SPEC_PROFILE" = v4 ] || [ "$SPEC_PROFILE" = v3 ]; then
        nspec=9
        subw=$(v3_subwidth_spec "$G")
        penv+=(VLLM_DSV41_EXT_K=9 VLLM_DSV41_EXT_MAX_CONC=2
               VLLM_DSV41_DYN_DRAFT_BLOCK=1 VLLM_DSV41_DYN_DRAFT_BASE_K=7
               VLLM_DSV41_EXT_COST_FILE=/dsp/ext_cost_9_c12.json
               VLLM_DSV41_CONF_VERIFY_GATE=1 VLLM_DSV41_CONF_ONLINE_CAL=0
               VLLM_DSV41_CONF_MASK_MAX_REQS=1 VLLM_DSV41_CONF_MASK_SAVE_MS=0.18 VLLM_DSV41_CONF_MASK_SLOPE_SCALE=0.75)
      elif [ "$SPEC_PROFILE" = v3-k7 ]; then
        nspec=7
        subw="$G:2-7"
        penv+=(VLLM_DSV41_EXT_K=7
               VLLM_DSV41_CONF_VERIFY_GATE=1 VLLM_DSV41_CONF_ONLINE_CAL=0
               VLLM_DSV41_CONF_MASK_MAX_REQS=1 VLLM_DSV41_CONF_MASK_SAVE_MS=0.18 VLLM_DSV41_CONF_MASK_SLOPE_SCALE=0.75)
      else
        nspec=7
        subw="$G:2-7"
        penv+=(VLLM_DSV41_EXT_K=7
               VLLM_DSV41_CONF_VERIFY_GATE=1 VLLM_DSV41_CONF_ONLINE_CAL=0
               VLLM_DSV41_CONF_MASK_MAX_REQS=1 VLLM_DSV41_CONF_MASK_SAVE_MS=0.16 VLLM_DSV41_CONF_MASK_SLOPE_SCALE=0.65)
      fi ;;
    f4)
      nspec=7; subw="$G:2-7"; penv=(VLLM_DSV41_EXT_K=7 VLLM_DSPARK_CAUSAL_PREFIX=5) ;;
    k5)
      nspec=5; subw="$G:2-5" ;;
  esac
  if [ "$tprof" = 1 ]; then
    penv+=(VLLM_DSV41_TREE_SPEC=1
           "VLLM_DSV41_TREE_SAMPLED_ONLY=${TREE_SAMPLED_ONLY:-1}"
           VLLM_DSV41_TREE_LIB=/tree/_dsv41_tree.so
           "VLLM_DSV41_TREE_TEMP=${TREE_TEMP:-1.15}"
           "VLLM_DSV41_TREE_ALT_PEN=${TREE_ALT_PEN:-0.25}"
           "VLLM_DSV41_TREE_KS=${TREE_KS:-5,7,9}"
           "VLLM_DSV41_TREE_SAMPLED_MIN_K=${TREE_SAMPLED_MIN_K:-5}"
           "VLLM_DSV41_TREE_MIN_LIVE=${TREE_MIN_LIVE:-4}"
           "VLLM_DSV41_TREE_MASK_SAVE_MS=${TREE_MASK_SAVE_MS:-0.15}")
  fi
  if [ "$pprof" != off ]; then
    local pld_k pld_w eff_w
    case $pprof in
      k16) pld_k=16; pld_w=16 ;;
      k24) pld_k=24; pld_w=16,24 ;;
      k32) pld_k=32; pld_w=16,32 ;;
    esac
    eff_w=${PLD_WIDTHS:-$pld_w}
    nspec=$pld_k
    subw=$(v4_pld_subwidth_spec "$G" "$pld_k" "$eff_w")
    penv+=(VLLM_DSV41_PLD_HYBRID=1
           "VLLM_DSV41_STATIC_COMP_RING=${STATIC_COMP_RING:-1}"
           VLLM_DSV41_DSPARK_MAX_K=9
           "VLLM_DSV41_PLD_MAX_K=$pld_k"
           "VLLM_DSV41_PLD_WIDTHS=$eff_w"
           "VLLM_DSV41_PLD_MIN_PROMPT_LEN=${PLD_MIN_PROMPT_LEN:-128}"
           "VLLM_DSV41_PLD_MIN_N=${PLD_MIN_N:-6}"
           "VLLM_DSV41_PLD_ENTRY_MIN_N=${PLD_ENTRY_MIN_N:-18}"
           "VLLM_DSV41_PLD_CONSEC_HITS=${PLD_CONSEC_HITS:-2}"
           "VLLM_DSV41_PLD_HIGH_RATE_THR=${PLD_HIGH_RATE_THR:-0.77}"
           "VLLM_DSV41_PLD_HIGH_RATE_EXTRA_N=${PLD_HIGH_RATE_EXTRA_N:-14}"
           "VLLM_DSV41_PLD_RATE_MARGIN=${PLD_RATE_MARGIN:-1.08}"
           "VLLM_DSV41_PLD_MIN_ACC_ABS=${PLD_MIN_ACC_ABS:-12}"
           "VLLM_DSV41_PLD_MIN_AVAIL=${PLD_MIN_AVAIL:-16}"
           "VLLM_DSV41_PLD_GPU_WINDOW=${PLD_GPU_WINDOW:-65536}"
           "VLLM_DSV41_PLD_BYPASS_DSPARK=${PLD_BYPASS_DSPARK:-0}"
           VLLM_DSV41_PLD_LIB=/pld/_dsv41_pld.so)
  fi
  if [ "$ROUTER_PROFILE" = m16 ]; then penv+=(VLLM_DSV41_ROUTER_M16_NOALIGN=1); fi
  case $PREFILL_PROFILE in
    pg1) penv+=(NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4 VLLM_DSV41_ENGRAM_HOSTFUNC_THREADS=32
           VLLM_DSV41_PG_ENGRAM_A2A=pairwise) ;;
    x1) penv+=(NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4 VLLM_DSV41_ENGRAM_HOSTFUNC_THREADS=16) ;;
  esac
  if [ "$cprof" = on ]; then
    penv+=(VLLM_DSV41_CHERRY_KV_ABORT_FIX=1
           VLLM_DSV41_CHERRY_PARSER_RECOVERY=1
           VLLM_DSV41_CHERRY_API_GUARDS=1
           VLLM_DSV41_CHERRY_ENGRAM_VL_GUARD=1
           VLLM_DSV41_CHERRY_MOE_PREFILL_FIX=1
           VLLM_DSV41_CHERRY_ENGRAM_MMAP_PREFILL=1
           VLLM_DSV41_CHERRY_ENGRAM_CPU_LIB=/cherry/_dsv41_engram_cpu.so
           VLLM_DSV41_CHERRY_ENGRAM_MMAP_MIN_T=256
           VLLM_DSV41_CHERRY_ENGRAM_MMAP_THREADS=8)
    idx_logits_mb=64
    long_prefill_thr=1536
    cargs=(--long-prefill-token-threshold-adaptive)
  fi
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
    "--long-prefill-token-threshold=$long_prefill_thr" "${cargs[@]}" --prefill-schedule-interval=4
    --allowed-media-domains=example.invalid)
  local env=(CUDA_DEVICE_ORDER=PCI_BUS_ID "NVIDIA_DRIVER_CAPABILITIES=compute,utility" CUDA_DISABLE_PERF_BOOST=1
    HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TMPDIR=/root/.cache/tmp
    TRITON_CACHE_DIR=/root/.cache/triton TILELANG_CACHE_DIR=/root/.cache/tilelang CUDA_CACHE_PATH=/root/.cache/nv
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False NCCL_IB_DISABLE=1
    VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=$idx_logits_mb" VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=192 VLLM_DSPARK_DRAFT_HEAD_FP8=0
    VLLM_DSV41_OPT_PROFILE=auto VLLM_DSV41_OFFLOAD_VISION_EMBED=1
    VLLM_USE_BREAKABLE_CUDAGRAPH=1 "VLLM_DSV41_SUBWIDTH_GRAPHS=$subw" "${penv[@]}"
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
  if [ "$gtopp" != off ]; then
    args+=("--override-generation-config={\"temperature\":1.0,\"top_p\":$gtopp}")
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
  local use_v4=0
  if [ "$SPEC_PROFILE" = v4 ] && { [ "$tprof" = 1 ] || [ "$pprof" != off ]; }; then use_v4=1; fi
  local pset dir mnts excl
  for pset in v3 v4 f4 m16 pg1 cherry; do
    excl=""
    case $pset in
      v3)
        is_v3_plus || continue
        dir=$V3_DIR
        if [ "$use_v4" = 1 ]; then
          excl="config_vllm.py,dflash_speculator.py,dspark_speculator.py,dsv41_fixed_policy.py,gpu_model_runner.py,rejection_sampler.py,sparse_swa.py"
        fi
        if [ "$SPEC_PROFILE" != v4 ] && [ "$SPEC_PROFILE" != v3 ]; then
          excl="${excl:+$excl,}ext_cost_9_c12.json"
        fi ;;
      v4)
        [ "$use_v4" = 1 ] || continue
        dir=$V4_DIR
        if [ "$tprof" != 1 ]; then
          excl="_dsv41_tree.so,dsv41_tree_runtime.py,fused_compress_quant_cache.py,sparse_mla.py,indexer_metadata.py,indexer.py,dsv41_attention.py,ampere_attention.py,runtime_model_state.py,engram.py"
        fi
        if [ "$pprof" = off ]; then
          excl="${excl:+$excl,}dsv41_pld.py,_dsv41_pld.so,compressor.py"
        fi ;;
      f4)
        [ "$SPEC_PROFILE" = f4 ] || continue
        dir=$F4_DIR ;;
      m16)
        [ "$ROUTER_PROFILE" = m16 ] && ! is_v3_plus || continue
        dir=$M16_DIR ;;
      pg1)
        [ "$PREFILL_PROFILE" = pg1 ] || continue
        dir=$PG1_DIR
        [ "$cprof" = on ] && excl="engram_hostfunc.py" ;;
      cherry)
        [ "$cprof" = on ] || continue
        dir=$CHERRY_DIR
        [ "$use_v4" = 1 ] && [ "$tprof" = 1 ] && excl="engram.py" ;;
    esac
    mnts=$(patch_mounts "$dir" "$pset" "$excl") || exit 1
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

warm_pte() {
  [ "$WARM_PTE" = 1 ] || return 0
  local addr res
  addr=$(local_addr)
  res=$(python3 - "$addr" "$PORT" "$SERVED_MODEL_NAME" <<'PYEOF'
import json, os, sys, time, urllib.request
addr, port, model = sys.argv[1], sys.argv[2], sys.argv[3]
chunk = "DeepSeek Engram PTE warmup sequence alpha beta gamma delta epsilon zeta eta theta. "
prompt = (chunk * 3600) + "Reply OK."
body = {
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 1,
    "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
}
headers = {"Content-Type": "application/json"}
api_key = os.environ.get("VLLM_API_KEY", "")
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"
t0 = time.perf_counter()
req = urllib.request.Request(
    f"http://{addr}:{port}/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers=headers,
)
with urllib.request.urlopen(req, timeout=180) as r:
    dt = time.perf_counter() - t0
    d = json.loads(r.read().decode())
    pt = d.get("usage", {}).get("prompt_tokens", 0)
    print(f"HTTP {r.status} prompt_tokens={pt} in {dt:.2f}s ({pt/max(dt,1e-6):.0f} tok/s)")
PYEOF
  ) || { log "WARN: warm_pte failed (continuing)"; return 0; }
  log "PTE warmed (64K): $res"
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
  local cprof tprof pprof
  check_settings
  cprof=$(eff_cherry) || exit 1
  tprof=$(eff_tree)
  pprof=$(eff_pld)
  if [ "$DRY_RUN" = 1 ]; then
    build_command
    printf '%q ' "${RUN[@]}"; echo
    return 0
  fi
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
  log "started $NAME ($MODEL_DIR, $IMAGE, spec=$SPEC_PROFILE, tree=$tprof, pld=$pprof, router=$ROUTER_PROFILE, prefill=$PREFILL_PROFILE, cherry=$cprof) on GPUs $GPUS, $PUBLISH_ADDR:$PORT (harden=$HARDEN, pin_devices=$PIN_DEVICES)"
  local t0 url; t0=$(date +%s); url="http://$(local_addr):$PORT/health"
  until curl -sf -m 5 "$url" >/dev/null; do
    [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ] || { log "FAIL: container exited (docker logs $NAME)"; exit 1; }
    [ $(($(date +%s) - t0)) -gt "$START_TIMEOUT_S" ] && { log "FAIL: no /health after $START_TIMEOUT_S s"; exit 1; }
    sleep 10
  done
  log "/health OK after $(($(date +%s) - t0)) s"
  warm   # the checkpoint load streamed ~476 GB through the page cache and pushed the tables out
  warm_pte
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
  *) sed -n 2,34p "$0"; exit 2 ;;
esac
