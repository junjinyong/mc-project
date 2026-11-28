#!/usr/bin/env bash
# Create a fresh source snapshot for the matched cap-16 control or a 24-row treatment.
set -euo pipefail
out=${1:?new snapshot directory}
label=${2:?snapshot label}
release=b38deb8
evidence="$PWD/docs/validation"
test ! -e "$out"
mkdir -p "$out"
git archive "$release" Makefile src include run.sh | tar -x -C "$out"
apply() { patch --quiet -d "$out" -p1 -i "$evidence/$1"; }
apply expert-padding/backlog-cap.patch
apply expert-padding/grouped-qkv24.patch
apply width24/join-prefill.patch
apply width24/real-row24.patch
case "$label" in
    starting24) exit 0 ;;
    gatek4|oreuse|head) apply "width24-decision/w24-$label.patch"; exit 0 ;;
    normal) apply width24-decision/w24-normal.patch; exit 0 ;;
    qkvmerge) apply width24-decision/w24-qkvmerge.patch; exit 0 ;;
    matched16|normal-qkv|length|short-extra|cta|length-head) ;;
    *) echo "Unknown variant: $label" >&2; exit 2 ;;
esac
apply width24-decision/w24-qkvmerge.patch
if [[ "$label" == matched16 ]]; then
    git archive "$release" src/model.cu include/model.h | tar -x -C "$out"
    exit 0
fi
apply width24-decision/w24-normal.patch
if [[ "$label" != normal-qkv ]]; then apply width24-decision/w24-length.patch; fi
case "$label" in
    short-extra|cta) apply "width24-decision/w24-$label.patch" ;;
    length-head) apply width24-decision/w24-head.patch ;;
esac
