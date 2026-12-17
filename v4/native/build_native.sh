#!/usr/bin/env bash
# Build _dsv41_tree.so (sm_80 CUDA) and _dsv41_pld.so (C++17) from source inside a CPU-only container of the engine image.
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
    SHIM=$(mktemp -d /tmp/dsv41-v4-inc.XXXXXX)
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

    echo "v4/native: compiling _dsv41_tree.so (sm_80)..."
    nvcc -O3 -std=c++17 \
      -gencode arch=compute_80,code=sm_80 \
      -Xcompiler -fPIC -shared \
      -I"$SHIM" \
      -o /out/_dsv41_tree.so.part /src/dsv41_tree_kernels.cu
    chmod 555 /out/_dsv41_tree.so.part
    mv -f /out/_dsv41_tree.so.part /out/_dsv41_tree.so

    echo "v4/native: compiling _dsv41_pld.so (C++17)..."
    g++ -O3 -std=c++17 -shared -fPIC \
      /src/dsv41_pld.cpp -o /out/_dsv41_pld.so.part
    chmod 555 /out/_dsv41_pld.so.part
    mv -f /out/_dsv41_pld.so.part /out/_dsv41_pld.so
  '
echo "v4/native: built _dsv41_tree.so and _dsv41_pld.so in $OUT"
