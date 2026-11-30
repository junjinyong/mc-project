#!/usr/bin/env bash
# Build a lightweight tracing snapshot and compare with the retained b38deb8 host tracer.
set -euo pipefail
tag=${1:?plain scorer snapshot}
seed=${2:-42}
r="$PWD/obj/validation/goal-cycle"
d="$r/trace-$SLURM_JOB_ID"
base="$PWD/obj/validation/round-four/$tag"
mkdir -p "$d/candidate" "$d/original" "$d/runs"
cp -pr "$base/src" "$base/include" "$base/Makefile" "$base/obj" "$d/candidate/"
python3 docs/validation/seed42-phases/prepare.py "$d/candidate"
make -C "$d/candidate" -j8 > "$d/build.log" 2>&1
ln -s "$PWD/obj/validation/burst-prefill/base-host/main" "$d/original/main"
export MC_COMPARE_BIN_ROOT="$d" MC_COMPARE_ROOT="$d/runs"
bash docs/validation/decode-first/compare.sh "$seed/original" "$seed/candidate"
python3 -B docs/validation/goal-cycle/trace.py "$seed" "$d/runs/$SLURM_JOB_ID" > "$d/phases.tsv"
cat "$d/phases.tsv"
