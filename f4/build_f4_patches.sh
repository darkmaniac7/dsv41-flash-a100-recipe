#!/usr/bin/env bash
# build_f4_patches.sh [--image IMAGE] [--from DIR] [--out DIR] - build the F4 engine files only.
# Kept for compatibility; it runs ../build_engine_patches.sh for the f4 set. See that script for the options.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec "$HERE/../build_engine_patches.sh" "$@" f4
