#!/usr/bin/env bash
# Run under a one-GPU Slurm allocation with a profile-forward annotated build.
set -euo pipefail
: "${SLURM_JOB_ID:?requires Slurm}"
build=$1
shift
out="$PWD/obj/validation/round-three/profiles/$SLURM_JOB_ID"
mkdir -p "$out"
export TMPDIR="$out" UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
srun -N1 -n1 -c6 make -C "$build" -j6 > "$out/build.log" 2>&1
ncu=/usr/local/cuda/bin/ncu
for name in "$@"; do
    skip=0
    requests=128
    phase=prefill
    filter='regex:tensor_core_projection.*Projection.0>'
    export MC_BATCH_SIZE=16
    case "$name" in
        q) ;;
        o) skip=3 ;;
        attention)
            phase=decode
            filter='regex:short_attention'
            ;;
        small[124]|full16)
            MC_BATCH_SIZE=${name//[!0-9]/}
            if [[ $name == small* ]]; then requests=32; fi
            phase=decode
            filter=${MC_EXPERT_PROFILE_KERNEL:-'regex:tensor_core_projection.*Projection.1>'}
            ;;
        *) echo "Unknown counter target $name" >&2; exit 2 ;;
    esac
    if [[ $phase == prefill && -n ${MC_DENSE_PROFILE_KERNEL:-} ]]; then
        filter="regex:${MC_DENSE_PROFILE_KERNEL}"
        if [[ $name == o ]]; then skip=1; fi
    fi
    export MC_PREFILL_BATCH=$MC_BATCH_SIZE
    metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,lts__t_sectors.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,smsp__inst_executed_pipe_tensor.sum,smsp__inst_executed_pipe_lsu.sum
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 \
        -x TMPDIR -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE -x MC_BATCH_SIZE -x MC_PREFILL_BATCH \
        "$ncu" --profile-from-start off --graph-profiling node --nvtx --nvtx-include "$phase/" \
        --kernel-name-base demangled --kernel-name "$filter" --launch-skip "$skip" --launch-count 1 \
        --clock-control none --cache-control none --section SchedulerStats --section WarpStateStats \
        --section InstructionStats --section LaunchStats --metrics "$metrics" \
        -o "$out/$name" "$build/main" -v -n "$requests" --seed 73 -o /dev/null > "$out/$name.log" 2>&1
    srun -N1 -n1 "$ncu" --import "$out/$name.ncu-rep" --page raw --print-units base --csv > "$out/$name.csv"
    rg 'captured step=0|captured step=1|Mismatched requests' "$out/$name.log"
done
