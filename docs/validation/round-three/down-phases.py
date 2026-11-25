"""Measure both expert-down finishing launches separately inside the selected prefill/decode."""
import argparse
import csv
import re
import sqlite3
import sys

from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
args = parser.parse_args()
writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
writer.writerow(["job", "variant", "prefill_rows", "phase", "operator", "calls", "kernel_ms"])
for variant in ("counters", "counters-fused"):
    log = (args.directory / f"{variant}.log").read_text()
    assert "Mismatched requests: 0/128" in log
    rows = int(re.search(r"captured step=0 rows=(\d+)", log)[1])
    source = args.directory / f"{variant}.sqlite"
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as db:
        for phase, family, calls, time in db.execute("""
            WITH kernels AS (
              SELECT k.start, k.end,
                CASE WHEN s.value LIKE '%finish_experts<(bool)0>%' THEN 'finish_down'
                     WHEN s.value LIKE '%::combine_slots<%' THEN 'combine_slots'
                     WHEN s.value LIKE '%::combine_down(%' THEN 'combine_down'
                     WHEN s.value LIKE '%::make_routed_tiles(%' THEN 'route_tiles' END AS family
              FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
            )
            SELECT v.text, k.family, count(*), sum(k.end-k.start)/1e6
            FROM NVTX_EVENTS v JOIN kernels k ON k.start>=v.start AND k.end<=v.end
            WHERE v.text IN ('prefill','decode') AND k.family IS NOT NULL
            GROUP BY v.text,k.family ORDER BY v.text,k.family
        """):
            writer.writerow([args.directory.name, variant, rows, phase, family, calls, f"{time:.4f}"])
