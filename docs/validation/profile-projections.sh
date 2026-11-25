#!/usr/bin/env bash
set -euo pipefail

# Run as a single MPI rank on a Slurm compute node from the repository root.
: "${SLURM_JOB_ID:?A compute-node allocation is required}"
work=obj/validation/projections
run="$work/$SLURM_JOB_ID"
mkdir -p "$run"
export TMPDIR="$PWD/$run"
export MC_BATCH_SIZE=${MC_BATCH_SIZE:-16} MC_PREFILL_BATCH=${MC_PREFILL_BATCH:-${MC_BATCH_SIZE:-16}}

output=$(mktemp "$run/evaluator-XXXXXX.bin")
trap 'rm -f -- "$output"' EXIT

requests=${MC_PROFILE_REQUESTS:-32}
for action in "$@"; do
    case "$action" in
        build)
            source_dir=${MC_PROFILE_SOURCE:-.}
            cp -R "$source_dir/Makefile" "$source_dir/src" "$source_dir/include" "$work/"
            python3 docs/validation/profile-forward.py "$work/src/model.cu"
            patch --batch --fuzz=0 -d "$work" -p1 < docs/validation/projection-ranges.patch
            make -C "$work" -f Makefile -f - -j6 NVCC="/usr/local/cuda/bin/nvcc -lineinfo" all <<< 'LDFLAGS += -ldl'
            ;;
        systems)
            /usr/local/cuda/bin/nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none \
                --capture-range=cudaProfilerApi --capture-range-end=stop -o "$run/systems" \
                "$work/main" -v -n "$requests" --seed 73 -o "$output"
            /usr/local/cuda/bin/nsys export --type sqlite -o "$run/systems.sqlite" "$run/systems.nsys-rep"
            ;;
        compute)
            /usr/local/cuda/bin/ncu --profile-from-start off --nvtx --nvtx-include 'counter_sample/' \
                --clock-control none --cache-control all --section SpeedOfLight --section MemoryWorkloadAnalysis \
                --section SchedulerStats --section WarpStateStats --section Occupancy --section LaunchStats \
                -o "$run/compute" "$work/main" -v -n "$requests" --seed 73 -o "$output"
            /usr/local/cuda/bin/ncu --import "$run/compute.ncu-rep" --page raw --csv > "$run/counters.csv"
            ;;
        prefill-dense|decode-expert)
            phase=${action%-*}
            mode=0
            if [[ "$phase" == decode ]]; then mode=1; fi
            /usr/local/cuda/bin/ncu --profile-from-start off --nvtx --nvtx-include "$phase/" \
                --kernel-name-base demangled --kernel-name "regex:tensor_core_projection.*Projection.${mode}>" \
                --launch-count 1 --clock-control none --cache-control all --section SpeedOfLight \
                --section MemoryWorkloadAnalysis --section SchedulerStats --section LaunchStats \
                -o "$run/$action" "$work/main" -v -n "$requests" --seed 73 -o "$output"
            /usr/local/cuda/bin/ncu --import "$run/$action.ncu-rep" --page raw --csv > "$run/$action.csv"
            ;;
        *)
            echo "Usage: $0 build|systems|compute|prefill-dense|decode-expert [...]" >&2
            exit 2
            ;;
    esac
done
