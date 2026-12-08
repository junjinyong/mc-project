"""Group adjacent same-job scorer observations by candidate, seed and run order."""
import csv
import sys
from collections import defaultdict
from statistics import mean, median

with open(sys.argv[1]) as f:
    rows=list(csv.DictReader(f,delimiter="\t"))
jobs=defaultdict(dict)
for row in rows:
    assert row["requests"]=="1024"
    jobs[row["job"],row["seed"]][row["arm"]]=row
pairs=defaultdict(list)
seeds=[42,73,1352393831,1491460648,1834304344]
for (_,seed),arms in jobs.items():
    if "f3-pack" not in arms: continue
    base=arms["f3-pack"]
    for name,trial in arms.items():
        if name=="f3-pack": continue
        assert base["nodes"]==trial["nodes"]
        order=(int(trial["order"])<int(base["order"])) ^ (seeds.index(int(seed))%2==1)
        pairs[name].append((base,trial,int(order)+1))
print("candidate\tgroup\tpairs\tbase_ms\ttrial_ms\tgrading_delta_ms\tmedian_delta_ms\twins\tbase_wrong\ttrial_wrong")
def show(name,group,obs):
    a=[float(x["weighted_ms"]) for x,y,k in obs]
    b=[float(y["weighted_ms"]) for x,y,k in obs]
    d=[float(y["grading_ms"])-float(x["grading_ms"]) for x,y,k in obs]
    print(name,group,len(d),f"{mean(a):.6f}",f"{mean(b):.6f}",f"{mean(d):+.6f}",f"{median(d):+.6f}",
          sum(v<0 for v in d),sum(int(x["wrong"]) for x,y,k in obs),sum(int(y["wrong"]) for x,y,k in obs),sep="\t")
for name,obs in sorted(pairs.items()):
    show(name,"all",obs)
    if len(obs)>=5:
        for k in (1,2):
            subset=[o for o in obs if o[2]==k]
            if subset: show(name,k,subset)
