#!/usr/bin/env bash
# Build _dsv41_engram_cpu.so from source inside a CPU-only container of the engine image.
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
    echo "cherry/native: compiling _dsv41_engram_cpu.so (OpenMP + AVX2 runtime dispatch)..."
    g++ -O3 -std=c++17 -fopenmp -shared -fPIC \
      /src/engram_cpu_gather.cpp -o /out/_dsv41_engram_cpu.so.part
    chmod 555 /out/_dsv41_engram_cpu.so.part
    mv -f /out/_dsv41_engram_cpu.so.part /out/_dsv41_engram_cpu.so
  '
echo "cherry/native: built _dsv41_engram_cpu.so in $OUT"
