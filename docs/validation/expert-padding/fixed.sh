#!/usr/bin/env bash
# Keep both executables on the same GPU. Alternate complete projection timings.
set -euo pipefail
r="$PWD/obj/validation/expert-padding"
base=${1:?baseline fixed-route executable}
masked=${2:?masked fixed-route executable}
test "$(sha256sum "$base" | cut -d' ' -f1)" != "$(sha256sum "$masked" | cut -d' ' -f1)"
export MC_TEST_LAYER=15
out="$r/counters-$SLURM_JOB_ID"
mkdir -p "$out"
sha256sum "$base" "$masked" > "$out/hashes"
echo "$SLURM_JOB_NODELIST" > "$out/nodes"
bash docs/validation/expert-padding/counters.sh base "$base"
bash docs/validation/expert-padding/counters.sh masked "$masked"
for m in 1 4 16; do
    cmp "$out/base-$m.bin" "$out/masked-$m.bin"
    for label in base masked masked base base masked masked base; do
        exe="$base"
        if [[ $label == masked ]]; then exe="$masked"; fi
        printf '%s ' "$label"
        "$exe" "$m" /dev/null
    done
done
