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
apply() { patch --no-backup-if-mismatch --quiet -d "$out" -p1 -i "$evidence/$1"; }
apply expert-padding/backlog-cap.patch
apply expert-padding/grouped-qkv24.patch
apply width24/join-prefill.patch
apply width24/real-row24.patch
case "$label" in
    starting24) exit 0 ;;
    gatek4|oreuse|head) apply "width24-decision/w24-$label.patch"; exit 0 ;;
    normal) apply width24-decision/w24-normal.patch; exit 0 ;;
    qkvmerge) apply width24-decision/w24-qkvmerge.patch; exit 0 ;;
    matched16|matched16-cta|matched16-head|normal-qkv|length|short-extra|cta|cta-head|length-head|scatter|matched16-scatter) ;;
    *) echo "Unknown variant: $label" >&2; exit 2 ;;
esac
apply width24-decision/w24-qkvmerge.patch
if [[ "$label" == matched16* ]]; then
    git archive "$release" src/model.cu include/model.h | tar -x -C "$out"
    case "$label" in
        matched16-cta) apply width24-decision/w24-cta.patch ;;
        matched16-head|matched16-scatter) apply width24-decision/w24-head.patch ;;
    esac
    if [[ "$label" == matched16-scatter ]]; then apply width24-decision/host-scatter.patch; fi
    exit 0
fi
apply width24-decision/w24-normal.patch
if [[ "$label" != normal-qkv ]]; then apply width24-decision/w24-length.patch; fi
case "$label" in
    short-extra|cta) apply "width24-decision/w24-$label.patch" ;;
    length-head) apply width24-decision/w24-head.patch ;;
    cta-head) apply width24-decision/w24-cta.patch; apply width24-decision/w24-head.patch ;;
    scatter) apply width24-decision/w24-head.patch; apply width24-decision/host-scatter.patch ;;
esac
