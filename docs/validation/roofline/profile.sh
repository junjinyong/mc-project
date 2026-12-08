#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?use a compute node}"
root=$PWD/obj/validation/roofline
arm=$1
shift
src=$root/$arm
if [[ $arm == base ]]; then src=${RF_BASE_SNAPSHOT:-$PWD/obj/validation/five-dec8/three}; fi
out=$root/$SLURM_JOB_ID-$arm
mkdir -p "$out/tmp"
export TMPDIR=$out/tmp
nv=/usr/local/cuda/bin
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp "-I$src/include")
objects=("$src/obj/tensor.o" "$src/obj/model_loader.o")
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,smsp__inst_executed_pipe_tensor.sum,launch__registers_per_thread,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,sm__cycles_elapsed.avg.per_second
for task; do
    case $task in
        expert)
            fixture=docs/validation/expert-layout/shape.cu
            extra=(-DEXPERT_ALL_PACKED -DEXPERT_REGISTER_PACKING)
            match=native_expert; select=(--profile-from-start off --launch-count 2); args=(16 /dev/null);;
        qkv|output)
            fixture=docs/validation/dec7-dense/fixed.cu
            extra=("$src/obj/layer.o")
            if [[ $task == qkv ]]; then match=decode_qkv_product; else match=fused_decode_output; fi
            select=(--launch-skip 320 --launch-count 1); args=(/dev/null);;
        prefill)
            fixture=docs/validation/discovery-qo.cu
            extra=()
            match=prefill_qo_projection; select=(--launch-skip 2 --launch-count 1); args=(241);;
        *) echo "Unknown fixture $task" >&2; exit 2;;
    esac
    "$nv/nvcc" "${flags[@]}" "$fixture" "${extra[@]}" "${objects[@]}" -o "$out/$task"
    "$nv/ncu" --kernel-name-base function --kernel-name "regex:$match" "${select[@]}" --clock-control "${RF_CLOCK:-none}" --cache-control none --metrics "$metrics" -o "$out/$task" "$out/$task" "${args[@]}" > "$out/$task.log" 2>&1 || { cat "$out/$task.log"; exit 1; }
    "$nv/ncu" --import "$out/$task.ncu-rep" --page raw --print-units base --csv > "$out/$task.csv"
done
