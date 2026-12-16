#!/usr/bin/env bash
# Build _dsv41_kopt.so and _dsv41_densew4.so from source inside a CPU-only container of the engine image.
# Usage: ./build_native.sh [--image IMAGE] [--out DIR]
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=dsv41-sm80-hostkv:d79c4c9
OUT="$HERE/../out"
while [ $# -gt 0 ]; do
  case $1 in
    --image) IMAGE=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    -h|--help) sed -n 2,3p "$0"; exit 0 ;;
    *) echo "build_native.sh: unknown option: $1" >&2; exit 2 ;;
  esac
done

command -v docker >/dev/null || { echo "build_native.sh: docker is required" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "build_native.sh: image $IMAGE not found" >&2; exit 1; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

docker run --rm --network none --entrypoint bash \
  -v "$HERE:/src:ro" \
  -v "$OUT:/out" \
  "$IMAGE" -lc '
    set -euo pipefail
    CUDA_HOME=/usr/local/cuda
    NV_INC=$(python3 -c "import glob, nvidia; print(next(iter(sorted(p for b in nvidia.__path__ for p in glob.glob(b + \"/cu*/include\"))), \"\"))" 2>/dev/null || true)
    SHIM=$(mktemp -d /tmp/dsv41-nv-inc.XXXXXX)
    trap "rm -rf $SHIM" EXIT
    dirs=("$CUDA_HOME/include")
    [[ -d "$CUDA_HOME/targets/x86_64-linux/include" ]] && dirs+=("$CUDA_HOME/targets/x86_64-linux/include")
    if [[ -n "$NV_INC" && -d "$NV_INC" ]]; then
      for entry in "$NV_INC"/*; do
        [[ -f "$entry" ]] || continue
        name=$(basename "$entry"); present=0
        for d in "${dirs[@]}"; do [[ -e "$d/$name" ]] && { present=1; break; }; done
        [[ $present == 1 ]] || ln -s "$entry" "$SHIM/$name"
      done
    fi
    PYINC=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"include\"))")
    TORCH=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")

    echo "v3/native: compiling _dsv41_kopt.so (sm_80)..."
    nvcc -O3 -std=c++20 --use_fast_math \
      -gencode arch=compute_80,code=sm_80 \
      -Xcompiler -fPIC -shared \
      -I"$SHIM" -I"$PYINC" -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
      -L"$TORCH/lib" -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda \
      -DTORCH_API_INCLUDE_EXTENSION_H \
      -o /out/_dsv41_kopt.so.part /src/kopt_kernels.cu
    chmod 555 /out/_dsv41_kopt.so.part
    mv -f /out/_dsv41_kopt.so.part /out/_dsv41_kopt.so

    echo "v3/native: compiling _dsv41_densew4.so (sm_80)..."
    nvcc -O3 -std=c++20 --expt-relaxed-constexpr \
      -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ \
      -U__CUDA_NO_BFLOAT16_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ \
      -gencode arch=compute_80,code=sm_80 \
      -Xcompiler -fPIC -shared \
      -I"$SHIM" -I"$PYINC" -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
      -L"$TORCH/lib" -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda \
      -DTORCH_API_INCLUDE_EXTENSION_H \
      -o /out/_dsv41_densew4.so.part /src/densew4_v5.cu
    chmod 555 /out/_dsv41_densew4.so.part
    mv -f /out/_dsv41_densew4.so.part /out/_dsv41_densew4.so
  '
echo "v3/native: built _dsv41_kopt.so and _dsv41_densew4.so in $OUT"
