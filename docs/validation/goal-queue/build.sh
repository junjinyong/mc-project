#!/usr/bin/env bash
set -euo pipefail
for tag in "$@"; do
    d="$PWD/obj/validation/round-four/$tag"
    make -C "$d" -j6 > "$d/build.log" 2>&1
    sha256sum "$d/main"
done
