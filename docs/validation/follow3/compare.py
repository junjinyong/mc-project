"""Report paired differences for each candidate in opposite-order five-seed passes."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

runs = defaultdict(dict)
with Path(sys.argv[1]).open() as f:
    for row in csv.DictReader(f, delimiter="\t"):
        runs[int(row["job"]),int(row["seed"])][row["arm"]] = row
print("candidate\tpass\tpairs\tfaster\trelease_ms\tcandidate_ms\tgrading_delta_ms\twrong_release\twrong_candidate")
for arm in ("f3-nohead", "f3-pack"):
    seeds = [42, 73, 1352393831, 1491460648, 1834304344]
    observations = defaultdict(dict)
    for (job,seed),members in sorted(runs.items()):
        if "next-combo" in members and arm in members:
            base, candidate = members["next-combo"], members[arm]
            before = int(base["order"]) < int(candidate["order"])
            order = int(before != (seeds.index(seed) % 2 == 0))
            assert order not in observations[seed], (arm, seed, job)
            observations[seed][order] = base, candidate
    for i in (0,1):
        pairs = [p[i] for p in observations.values() if i in p]
        if not pairs: continue
        a, b = [[float(p[j]["weighted_ms"]) for p in pairs] for j in (0,1)]
        delta = [float(y["grading_ms"])-float(x["grading_ms"]) for x,y in pairs]
        wrong = [sum(int(p[j]["wrong"]) for p in pairs) for j in (0,1)]
        print(arm,i+1,len(pairs),sum(d<0 for d in delta),f"{mean(a):.6f}",f"{mean(b):.6f}",
              f"{mean(delta):+.6f}",*wrong,sep="\t")
