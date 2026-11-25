"""Extract selected per-kernel counters and microbenchmark times into compact TSVs."""
import argparse
import csv
import re
import sqlite3
from pathlib import Path

METRICS = {
    "time_ns":"gpu__time_duration.sum", "read_B":"dram__bytes_read.sum", "write_B":"dram__bytes_write.sum",
    "DRAM_pct":"dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "tensor_pct":"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "active_warps":"smsp__warps_active.avg.per_cycle_active",
    "eligible_warps":"smsp__warps_eligible.avg.per_cycle_active",
    "issue_pct":"smsp__issue_active.avg.pct_of_peak_sustained_active",
    "long_scoreboard":"smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "short_scoreboard":"smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "math_throttle":"smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
    "L1_global_read_sectors":"l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "L2_sectors":"lts__t_sectors.sum", "instructions":"smsp__inst_executed.sum",
    "LSU_instructions":"smsp__inst_executed_pipe_lsu.sum","tensor_instructions":"smsp__inst_executed_pipe_tensor.sum",
}
root=Path("obj/validation/round-three")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("output",type=Path)
args=parser.parse_args()
with (args.output/"counters.tsv").open("w") as out:
    w=csv.writer(out,delimiter="\t",lineterminator="\n")
    w.writerow(["job","target","kernel",*METRICS])
    for p in sorted((root/"profiles").glob("*/*.csv")):
        rows=list(csv.DictReader(p.open()))
        if not rows: continue
        r=rows[-1]
        if "Kernel Name" not in r or not r.get("gpu__time_duration.sum","").isdigit(): continue
        if not p.with_suffix(".log").is_file(): continue
        log=p.with_suffix(".log").read_text()
        if not re.search(r"Mismatched requests: 0/",log): continue
        w.writerow([p.parent.name,p.stem,r["Kernel Name"],*[r.get(metric) or "NA" for metric in METRICS.values()]])
with (args.output/"qo-opcodes.tsv").open("w") as out:
    w=csv.writer(out,delimiter="\t",lineterminator="\n")
    w.writerow(["job","target","opcode","warp_instructions"])
    for p in sorted((root/"profiles").glob("*/*-opcodes.csv")):
        metric=list(csv.DictReader(p.open()))[-1]["sass__inst_executed_per_opcode"]
        for op,count in re.findall(r"(\w+): (\d+)",metric):
            w.writerow([p.parent.name,p.stem.split("-")[0],op,count])
with (args.output/"qo-micro.tsv").open("w") as out:
    w=csv.writer(out,delimiter="\t",lineterminator="\n")
    w.writerow(["variant","op","rows","unprofiled_projection_us","sample_max_relative_error","system_kernel","calls","mean_kernel_us"])
    for variant in ["counters","staged","fp32","register","parallel-qo"]:
        d=root/variant
        if not (d/"micro.sqlite").is_file(): continue
        times={}
        for line in (d/"micro.log").read_text().splitlines():
            op,m,t,_,_,error=line.split()
            times[f"{op}-{m}"]=(op,m,t,error)
        with sqlite3.connect(d/"micro.sqlite") as db:
            for tag,kernel,calls,elapsed in db.execute("""
                SELECT v.text,s.value,COUNT(*),AVG(k.end-k.start)/1e3
                FROM NVTX_EVENTS v JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.start>=v.start AND r.end<=v.end
                JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=r.correlationId
                JOIN StringIds s ON s.id=k.shortName
                WHERE v.text LIKE '%_proj-%' GROUP BY v.text,s.value ORDER BY v.text,s.value
            """):
                w.writerow([variant,*times[tag],kernel,calls,f"{elapsed:.3f}"])
