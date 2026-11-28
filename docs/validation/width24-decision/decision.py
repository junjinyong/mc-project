"""Check the frozen five-seed design and print paired score differences."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

path,control,candidate=sys.argv[1:]
seeds=(42,73,1352393831,1491460648,1834304344)
by_job=defaultdict(list)
hashes=defaultdict(set)
for row in csv.DictReader(Path(path).open(),delimiter="\t"):
    assert row["mismatches"]=="0" and row["requests"]=="1024"
    assert row["weighted_ms"]==row["grading_ms"]
    by_job[row["job"]].append(row)
    hashes[row["build"]].add(row["sha256"])
assert len(by_job)==10 and set(hashes)=={control,candidate} and all(len(v)==1 for v in hashes.values())
pairs={}
for job,rows in by_job.items():
    rows.sort(key=lambda r:int(r["order"]))
    assert len(rows)==2 and set(r["order"] for r in rows)=={"1","2"}
    assert len({(r["seed"],r["nodes"]) for r in rows})==1
    assert {r["build"] for r in rows}=={control,candidate}
    x,y=(next(r for r in rows if r["build"]==label) for label in (control,candidate))
    key=(int(x["seed"]),x["order"]=="1")
    assert key not in pairs
    pairs[key]=(float(x["weighted_ms"]),float(y["weighted_ms"]),int(y["wide_batches"]))
def means(rows):
    return tuple(mean(col) for col in zip(*rows))
print("seed\tcontrol_ms\tcandidate_ms\tdelta_ab_ms\tdelta_ba_ms\tmean_delta_ms\twide_ab\twide_ba")
for s in seeds:
    ab,ba=(pairs[s,order] for order in (True,False))
    x,y,_=means((ab,ba))
    print(s,*(f"{v:.3f}" for v in (x,y,ab[1]-ab[0],ba[1]-ba[0],y-x)),ab[2],ba[2],sep="\t")
x,y,wide=means(pairs.values())
ab,ba=(mean(pairs[s,order][1]-pairs[s,order][0] for s in seeds) for order in (True,False))
wins=sum(means((pairs[s,True],pairs[s,False]))[1]<means((pairs[s,True],pairs[s,False]))[0] for s in seeds)
print(f"Mean {x:.3f} {y:.3f}; candidate-control {y-x:+.3f} ms; AB {ab:+.3f}; BA {ba:+.3f}; seed wins {wins}/5; mean wide batches {wide:.1f}")
print("Adopt:",x-y>=2 and wins>=4 and ab<0 and ba<0)
