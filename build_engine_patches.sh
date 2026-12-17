#!/usr/bin/env bash
# build_engine_patches.sh - build the patched engine files and native extensions of one or more patch sets.
#
#   ./build_engine_patches.sh [--image IMAGE] [--from DIR] [--out DIR] [--skip-native] [SET ...]
#
#   SET            f4 (F4 drafter), m16 (router fix for 9-16 rows), pg1 (prefill profile),
#                  v3 (v3 decode stack + native CUDA kernels), cherry (hybrid Engram prefill + stability pack),
#                  v4 (Tree-DSpark sampled-only + PLD k32 + static compressor rings + _dsv41_tree.so/_dsv41_pld.so);
#                  default: all six (f4 m16 pg1 v3 cherry v4).
#                  Each set is a directory next to this script with a MANIFEST and diffs/.
#   --image IMAGE  engine image to take the original files from and compile native extensions inside
#                  (default dsv41-sm80-hostkv:d79c4c9). Originals are extracted via `docker create` + `docker cp`;
#                  native extensions are compiled inside a CPU-only `--network none` throwaway container (no GPUs).
#   --from DIR     take the originals from DIR instead, a directory laid out like the image's site-packages
#                  (DIR/vllm/config/vllm.py, ...). Combine with --skip-native if Docker is not available.
#   --out DIR      output directory, only with a single SET (default: SET/out).
#   --skip-native  skip compiling native .so extensions (for dry testing; v3, v4 and cherry require native .so at runtime).
#
# Every original is checked against the sha256 in the set's MANIFEST before patching, and every patched or extra file
# after; on any mismatch the script stops and that set's output is not written. serve.sh bind-mounts the files from
# SET/out read-only into the container and checks them against SET/out/MANIFEST.sha256 at every start.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=dsv41-sm80-hostkv:d79c4c9
FROM=""
OUT=""
SKIP_NATIVE=0
SETS=()
SITE=/usr/local/lib/python3.14/dist-packages
while [ $# -gt 0 ]; do
  case $1 in
    --image) IMAGE=$2; shift 2 ;;
    --from) FROM=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --skip-native) SKIP_NATIVE=1; shift ;;
    -h | --help) sed -n 2,23p "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) SETS+=("$1"); shift ;;
  esac
done
[ ${#SETS[@]} -gt 0 ] || SETS=(f4 m16 pg1 v3 cherry v4)
die() { echo "build_engine_patches.sh: $*" >&2; exit 1; }
[ -z "$OUT" ] || [ ${#SETS[@]} = 1 ] || die "--out works with a single set only"
command -v patch >/dev/null || die "the 'patch' program is required"
command -v sha256sum >/dev/null || die "sha256sum is required"
for s in "${SETS[@]}"; do [ -f "$HERE/$s/MANIFEST" ] || die "unknown patch set '$s' (no $s/MANIFEST)"; done

need_docker=0
[ -z "$FROM" ] && need_docker=1
if [ "$SKIP_NATIVE" = 0 ]; then
  for s in "${SETS[@]}"; do
    [ -x "$HERE/$s/native/build_native.sh" ] && need_docker=1
  done
fi

TMP=$(mktemp -d)
CID=""
cleanup() { if [ -n "$CID" ]; then docker rm -f "$CID" >/dev/null 2>&1 || true; fi; rm -rf "$TMP"; }
trap cleanup EXIT

if [ "$need_docker" = 1 ]; then
  command -v docker >/dev/null || die "docker is required (or use --from DIR --skip-native)"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE not found"
fi
if [ -z "$FROM" ]; then
  CID=$(docker create "$IMAGE")
fi

for s in "${SETS[@]}"; do
  mapfile -t ROWS < <(grep -v '^#' "$HERE/$s/MANIFEST" | awk 'NF == 4')
  [ "${#ROWS[@]}" -gt 0 ] || die "$s/MANIFEST lists no files"
  rm -rf "$TMP/a" "$TMP/b"
  # 1. originals
  for row in "${ROWS[@]}"; do
    read -r name rel osha nsha <<<"$row"
    mkdir -p "$TMP/a/$(dirname "$rel")"
    if [ -n "$FROM" ]; then
      cp "$FROM/$rel" "$TMP/a/$rel"
    else
      docker cp "$CID:$SITE/$rel" "$TMP/a/$rel" >/dev/null
    fi
    got=$(sha256sum "$TMP/a/$rel" | cut -d' ' -f1)
    [ "$got" = "$osha" ] || die "$s: original $rel has sha256 $got, expected $osha (is this the d79c4c9 engine image?)"
  done
  # 2. patch a copy
  cp -a "$TMP/a" "$TMP/b"
  for row in "${ROWS[@]}"; do
    read -r name rel osha nsha <<<"$row"
    patch -s -p1 -d "$TMP/b" --forward --no-backup-if-mismatch -r - <"$HERE/$s/diffs/$name.diff" || die "$s: $name.diff does not apply"
    got=$(sha256sum "$TMP/b/$rel" | cut -d' ' -f1)
    [ "$got" = "$nsha" ] || die "$s: patched $rel has sha256 $got, expected $nsha"
  done
  # 3. extra files (new modules/configs shipped in SET/extra/)
  EXTRA_ROWS=()
  if [ -f "$HERE/$s/extra/MANIFEST" ]; then
    mapfile -t EXTRA_ROWS < <(grep -v '^#' "$HERE/$s/extra/MANIFEST" | awk 'NF == 3')
    for row in "${EXTRA_ROWS[@]}"; do
      read -r name dest esha <<<"$row"
      [ -f "$HERE/$s/extra/$name" ] || die "$s: missing extra/$name"
      got=$(sha256sum "$HERE/$s/extra/$name" | cut -d' ' -f1)
      [ "$got" = "$esha" ] || die "$s: extra/$name has sha256 $got, expected $esha"
    done
  fi
  # 4. write patched + extra files
  out=${OUT:-$HERE/$s/out}
  mkdir -p "$out"
  # 5. compile native extensions if present
  NATIVE_ROWS=()
  if [ -x "$HERE/$s/native/build_native.sh" ] && [ -f "$HERE/$s/native/MANIFEST" ]; then
    if [ "$SKIP_NATIVE" = 0 ]; then
      "$HERE/$s/native/build_native.sh" --image "$IMAGE" --out "$out"
      mapfile -t NATIVE_ROWS < <(grep -v '^#' "$HERE/$s/native/MANIFEST" | awk 'NF == 3')
      for row in "${NATIVE_ROWS[@]}"; do
        read -r name dest _src <<<"$row"
        [ -f "$out/$name" ] || die "$s: native build did not produce $out/$name"
      done
    else
      echo "$s: skipping native build (--skip-native)"
    fi
  fi
  # 6. write final MANIFEST.sha256 atomically
  {
    echo "# $s engine files built $(date -u +%FT%TZ) from ${FROM:-$IMAGE} by build_engine_patches.sh"
    for row in "${ROWS[@]}"; do
      read -r name rel osha nsha <<<"$row"
      install -m 444 "$TMP/b/$rel" "$out/$name.part" && mv -f "$out/$name.part" "$out/$name"
      echo "$nsha  $name  -> $rel"
    done
    for row in "${EXTRA_ROWS[@]}"; do
      read -r name dest esha <<<"$row"
      install -m 444 "$HERE/$s/extra/$name" "$out/$name.part" && mv -f "$out/$name.part" "$out/$name"
      echo "$esha  $name  -> $dest"
    done
    for row in "${NATIVE_ROWS[@]}"; do
      read -r name dest _src <<<"$row"
      nso_sha=$(sha256sum "$out/$name" | cut -d' ' -f1)
      echo "$nso_sha  $name  -> $dest"
    done
  } >"$out/MANIFEST.sha256.part"
  mv -f "$out/MANIFEST.sha256.part" "$out/MANIFEST.sha256"
  echo "$s: ${#ROWS[@]} patched + ${#EXTRA_ROWS[@]} extra + ${#NATIVE_ROWS[@]} native file(s) verified and written to $out"
done
