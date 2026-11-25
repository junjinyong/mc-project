"""Wait from observable release to assignment during a busy worker's batch."""
from collections import defaultdict
from pathlib import Path
import runpy
import sys

load=runpy.run_path(str(Path(__file__).resolve().parents[1]/"worker-profile.py"))["load"]
for directory in map(Path,sys.argv[1:]):
    items=defaultdict(dict)
    groups=defaultdict(list)
    for t,w,b,kind,a,v,c in load(directory):
        if kind=="dequeue": items[a].update(visible=t,priority=v)
        if kind=="assign": items[a].update(assigned=t,worker=w); groups[w,b].append(a)
        if kind=="submit": items[a]["done"]=t
    assert len(items)==1024
    spans=defaultdict(list)
    for (w,b), ids in groups.items():
        spans[w].append((min(items[r]["assigned"] for r in ids), max(items[r]["done"] for r in ids)))
    print(directory)
    for p in [1,2,"urgent"]:
        selected=[r for r in items.values() if (r["priority"]>=5 if p=="urgent" else r["priority"]==p)]
        waits=[]; residual=[]
        for r in selected:
            busy=[y-r["visible"] for x,y in spans[r["worker"]] if x<=r["visible"]<y]
            if busy:
                waits.append(r["assigned"]-r["visible"])
                residual.append(max(busy))
        print(p,len(waits),"/",len(selected),"mean wait and remaining busy ms",
              round(sum(waits)/max(1,len(waits)),3),round(sum(residual)/max(1,len(waits)),3))
