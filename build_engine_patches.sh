#!/usr/bin/env bash
# build_engine_patches.sh - build the patched engine files of one or more patch sets from the engine image.
#
#   ./build_engine_patches.sh [--image IMAGE] [--from DIR] [--out DIR] [SET ...]
#
#   SET            f4 (drafter upgrade), m16 (router fix for 9-16 rows), pg1 (prefill profile); default: all three.
#                  Each set is a directory next to this script with a MANIFEST and diffs/.
#   --image IMAGE  engine image to take the original files from (default dsv41-sm80-hostkv:d79c4c9). The script runs
#                  `docker create` (the container is never started), copies the files out with `docker cp`, and removes
#                  the container again.
#   --from DIR     take the originals from DIR instead, a directory laid out like the image's site-packages
#                  (DIR/vllm/config/vllm.py, ...)
#   --out DIR      output directory, only with a single SET (default: SET/out)
#
# Every original is checked against the sha256 in the set's MANIFEST before patching, and every result after; on any
# mismatch the script stops and that set's output is not written. serve.sh bind-mounts the files from SET/out read-only
# into the container and checks them against SET/out/MANIFEST.sha256 at every start.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=dsv41-sm80-hostkv:d79c4c9
FROM=""
OUT=""
SETS=()
SITE=/usr/local/lib/python3.14/dist-packages
while [ $# -gt 0 ]; do
  case $1 in
    --image) IMAGE=$2; shift 2 ;;
    --from) FROM=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    -h | --help) sed -n 2,19p "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) SETS+=("$1"); shift ;;
  esac
done
[ ${#SETS[@]} -gt 0 ] || SETS=(f4 m16 pg1)
die() { echo "build_engine_patches.sh: $*" >&2; exit 1; }
[ -z "$OUT" ] || [ ${#SETS[@]} = 1 ] || die "--out works with a single set only"
command -v patch >/dev/null || die "the 'patch' program is required"
command -v sha256sum >/dev/null || die "sha256sum is required"
for s in "${SETS[@]}"; do [ -f "$HERE/$s/MANIFEST" ] || die "unknown patch set '$s' (no $s/MANIFEST)"; done

TMP=$(mktemp -d)
CID=""
cleanup() { if [ -n "$CID" ]; then docker rm -f "$CID" >/dev/null 2>&1 || true; fi; rm -rf "$TMP"; }
trap cleanup EXIT

if [ -z "$FROM" ]; then
  command -v docker >/dev/null || die "docker is required (or use --from)"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE not found"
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
  # 3. write the output
  out=${OUT:-$HERE/$s/out}
  mkdir -p "$out"
  {
    echo "# $s engine files built $(date -u +%FT%TZ) from ${FROM:-$IMAGE} by build_engine_patches.sh"
    for row in "${ROWS[@]}"; do
      read -r name rel osha nsha <<<"$row"
      install -m 444 "$TMP/b/$rel" "$out/$name.part" && mv -f "$out/$name.part" "$out/$name"
      echo "$nsha  $name  -> $rel"
    done
  } >"$out/MANIFEST.sha256.part"
  mv -f "$out/MANIFEST.sha256.part" "$out/MANIFEST.sha256"
  echo "$s: ${#ROWS[@]} file(s) verified, patched and written to $out"
done
