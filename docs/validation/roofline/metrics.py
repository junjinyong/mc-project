"""Summarize Nsight Compute raw CSVs exported with base units."""
import argparse
import csv
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("csv_files", nargs="+", type=Path)
args = parser.parse_args()
writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
writer.writerow("job arm kernel us read_MB write_MB GBps bw_pct useful_AI issued_AI useful_TFps issued_TFps tensor_pct occ_pct eligible long_wait_pct sectors_per_request bank_load bank_store regs sm_GHz".split())
for path in args.csv_files:
    job, arm = path.parent.name.split("-", 1)
    with path.open() as raw:
        rows = csv.DictReader(raw)
        next(rows)  # Nsight exports units immediately below the header.
        for row in rows:
            def metric(key):
                return float(row[key].replace(",", ""))
            name = path.stem
            if name == "expert":
                name = "gate" if "native_expert<1," in row["Kernel Name"] else "down"
            m, k, n = {"gate": (32,4096,896), "down": (32,448,4096),
                       "qkv": (16,4096,3072), "output": (16,2048,4096),
                       "prefill": (241,4096,2048)}[name]
            useful = 2*m*k*n
            issued = 4096*metric("smsp__inst_executed_pipe_tensor.sum")
            issued_rows = 192 if name in ("gate","down") else 256 if name == "prefill" else 16
            assert issued == 4*issued_rows*k*n, (name, issued)
            ns = metric("gpu__time_duration.sum")
            read, write = (metric(f"dram__bytes_{op}.sum") for op in ("read","write"))
            volume = read+write
            bw = volume/ns
            tf = issued/ns/1000
            values = (ns/1000,read/1e6,write/1e6,bw,bw/936*100,useful/volume,issued/volume,
                      useful/ns/1000,tf,tf/71*100,metric("sm__warps_active.avg.pct_of_peak_sustained_active"),
                      metric("smsp__warps_eligible.avg.per_cycle_active"),
                      metric("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
                      metric("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")/
                      metric("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"),
                      metric("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"),
                      metric("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"),
                      metric("launch__registers_per_thread"),metric("sm__cycles_elapsed.avg.per_second")/1e9)
            writer.writerow((job,arm,name,*(round(v,3) for v in values)))
