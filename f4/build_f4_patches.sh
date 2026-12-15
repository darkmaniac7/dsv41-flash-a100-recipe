#!/usr/bin/env bash
# build_f4_patches.sh - build the four F4 engine files from the engine image and the diffs in diffs/.
#
#   f4/build_f4_patches.sh [--image IMAGE] [--from DIR] [--out DIR]
#
#   --image IMAGE  engine image to take the original files from (default dsv41-sm80-hostkv:d79c4c9). The script runs
#                  `docker create` (the container is never started), copies the four files out with `docker cp`, and
#                  removes the container again.
#   --from DIR     take the originals from DIR instead, a directory laid out like the image's site-packages
#                  (DIR/vllm/config/vllm.py, ...)
#   --out DIR      where to write the patched files and their MANIFEST.sha256 (default: f4/out next to this script)
#
# Every original is checked against the sha256 in MANIFEST before patching, and every result after; any mismatch stops
# the script and writes nothing. serve.sh (SPEC_PROFILE=f4) bind-mounts the files from --out read-only into the
# container and checks them against out/MANIFEST.sha256 at every start.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=dsv41-sm80-hostkv:d79c4c9
FROM=""
OUT=$HERE/out
SITE=/usr/local/lib/python3.14/dist-packages
while [ $# -gt 0 ]; do
  case $1 in
    --image) IMAGE=$2; shift 2 ;;
    --from) FROM=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    -h | --help) sed -n 2,17p "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
die() { echo "build_f4_patches.sh: $*" >&2; exit 1; }
command -v patch >/dev/null || die "the 'patch' program is required"
command -v sha256sum >/dev/null || die "sha256sum is required"

mapfile -t ROWS < <(grep -v '^#' "$HERE/MANIFEST" | awk 'NF == 4')
[ "${#ROWS[@]}" = 4 ] || die "MANIFEST should list 4 files"

TMP=$(mktemp -d)
CID=""
cleanup() { if [ -n "$CID" ]; then docker rm -f "$CID" >/dev/null 2>&1 || true; fi; rm -rf "$TMP"; }
trap cleanup EXIT

# 1. originals
if [ -z "$FROM" ]; then
  command -v docker >/dev/null || die "docker is required (or use --from)"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE not found"
  CID=$(docker create "$IMAGE")
fi
for row in "${ROWS[@]}"; do
  read -r name rel osha nsha <<<"$row"
  mkdir -p "$TMP/a/$(dirname "$rel")"
  if [ -n "$FROM" ]; then
    cp "$FROM/$rel" "$TMP/a/$rel"
  else
    docker cp "$CID:$SITE/$rel" "$TMP/a/$rel" >/dev/null
  fi
  got=$(sha256sum "$TMP/a/$rel" | cut -d' ' -f1)
  [ "$got" = "$osha" ] || die "original $rel has sha256 $got, expected $osha (is this the d79c4c9 engine image?)"
done
echo "originals: 4 files match MANIFEST"

# 2. patch a copy
cp -a "$TMP/a" "$TMP/b"
for row in "${ROWS[@]}"; do
  read -r name rel osha nsha <<<"$row"
  patch -s -p1 -d "$TMP/b" --forward --no-backup-if-mismatch -r - <"$HERE/diffs/$name.diff" || die "$name.diff does not apply"
  got=$(sha256sum "$TMP/b/$rel" | cut -d' ' -f1)
  [ "$got" = "$nsha" ] || die "patched $rel has sha256 $got, expected $nsha"
done
echo "patched: 4 files match MANIFEST"

# 3. write the output
mkdir -p "$OUT"
{
  echo "# F4 engine files built $(date -u +%FT%TZ) from ${FROM:-$IMAGE} by build_f4_patches.sh"
  for row in "${ROWS[@]}"; do
    read -r name rel osha nsha <<<"$row"
    install -m 444 "$TMP/b/$rel" "$OUT/$name.part" && mv -f "$OUT/$name.part" "$OUT/$name"
    echo "$nsha  $name  -> $rel"
  done
} >"$OUT/MANIFEST.sha256.part"
mv -f "$OUT/MANIFEST.sha256.part" "$OUT/MANIFEST.sha256"
echo "wrote $OUT (4 files + MANIFEST.sha256)"
