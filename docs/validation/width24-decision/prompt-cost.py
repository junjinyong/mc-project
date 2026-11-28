"""Replay a prompt-row budget against an existing chronological dispatch trace."""
from collections import defaultdict
from pathlib import Path
import runpy
import sys

analyzer = runpy.run_path(str(Path(__file__).parents[1]/"seed42-phases/analyze.py"))
events,_ = analyzer["read_events"](Path(sys.argv[1]))
lengths, batches = {}, defaultdict(list)
for t,r,n,kind,i,b,c in events:
    if kind=="seen":
        lengths[i]=c
    if kind=="initial":
        batches[t,r,n].append(i)
total = count = 0
print("rank\tbatch\trows\tprior_mean16\tfits")
for (t,r,n), ids in sorted(batches.items()):
    rows = sum(lengths[i] for i in ids)
    if len(ids)==24:
        print(r,n,rows, round(total/count,2) if count else 0, int(bool(count and rows*count<=total)),sep="\t")
    if len(ids)==16:
        total += rows
        count += 1
