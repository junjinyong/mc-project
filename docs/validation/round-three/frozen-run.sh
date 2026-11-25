#!/usr/bin/env bash
# Run one frozen default-launcher trial per seed, preserving each attempt and its binary fingerprint.
set -euo pipefail
if (( $# == 0 )); then set -- 42 73 1352393831 1491460648 1834304344; fi
git diff --exit-code HEAD -- Makefile src include run.sh
revision=$(git rev-parse HEAD)
out="$PWD/obj/validation/round-three/frozen/$revision"
mkdir -p "$out"
unset NODES PARTITION GPUS_PER_NODE RANKS_PER_NODE MC_BATCH_SIZE MC_PREFILL_BATCH MC_PREFIX_CACHE
unset UCX_TLS UCX_NET_DEVICES UCX_MEMTYPE_CACHE
interrupted=0
for seed in "$@"; do
    while [[ -n $(squeue --me -h -p mc -t R,PD) ]] || (( $(squeue -h -p mc -t PD | wc -l) >= 3 )); do sleep 15; done
    squeue -p mc
    squeue --me -p mc
    log=$(mktemp "$out/$seed-XXXXXX.log")
    {
        echo "Revision $revision"
        sha256sum main
        echo "./run.sh -v -n 1024 --seed $seed -o /dev/null"
    } > "$log"
    if ./run.sh -v -n 1024 --seed "$seed" -o /dev/null >> "$log" 2>&1; then
        rg '^salloc: Granted|^Weighted E2E latency|^Grading E2E latency|^Mismatched requests' "$log"
    else
        echo "Launcher interrupted, see $log" >&2
        interrupted=1
        continue
    fi
    rg -q '^Validation: PASSED!' "$log" && rg -q '^Mismatched requests: 0/1024$' "$log" || exit 1
done
exit "$interrupted"
