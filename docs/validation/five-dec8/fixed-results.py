"""Summarize the opposite-order fixture runs printed by fixed.sh."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import re
import sys

directory=Path(sys.argv[1])
timings=defaultdict(list)
for line in (directory/"experts.tsv").read_text().splitlines():
    arm,rows,experts,us=re.fullmatch(r"(\w+) rows (\d+) experts (\d+) grouped projections ([.\d]+) us",line).groups()
    timings["experts",rows,experts,arm].append(float(us))
for kind,stem in [("router","r"),("dense","n"),("attention","v")]:
    for line in (directory/f"{stem}.tsv").read_text().splitlines():
        arm,rows,shape,us,*_=line.split()
        timings[kind,rows,shape,arm].append(float(us))
print("fixture","rows","shape","candidate","release_us","candidate_us","delta_us",sep="\t")
for (kind,rows,shape,arm),samples in timings.items():
    if arm=="base": continue
    base=timings[kind,rows,shape,"base"]
    assert len(base)==len(samples)==2
    a,b=mean(base),mean(samples)
    print(kind,rows,shape,arm,f"{a:.4f}",f"{b:.4f}",f"{b-a:+.4f}",sep="\t")
