"""Integrate waiting request-priority over the number of busy width-24 workers."""
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

utils=runpy.run_path(str(Path(__file__).parents[1]/"width24/service.py"))
directory,plan_file=map(Path,sys.argv[1:])
plan = {int(i): (float(t)*1000,int(b),int(p)) for i,t,b,p in
        (line.split() for line in plan_file.read_text().splitlines())}
rows=utils["read_run"](directory,plan)
offset=next(iter(rows.values()))
offset=offset["assign"]+plan[next(iter(rows))][0]-offset["dispatch"]
events,_=utils["worker"]["read_events"](directory)
wide={}
for t,worker,batch,kind,a,b,c in events:
    key=worker,batch
    if kind=="initial_wave" and a==24:
        wide[key]=[t+offset,t+offset]
    if kind=="complete" and key in wide:
        wide[key][1]=max(t+offset,wide[key][1])
changes=defaultdict(Counter)
for first,last in wide.values():
    changes[first]["wide"]+=1
    changes[last]["wide"]-=1
for i,row in rows.items():
    arrival,_,priority=plan[i]
    if priority>2:
        changes[arrival]["urgent"]+=priority
        changes[arrival+max(0,row["assign"])]["urgent"]-=priority
hist=Counter()
state=Counter()
prev=0
for t,delta in sorted(changes.items()):
    hist[state["wide"]]+=(t-prev)*state["urgent"]
    state.update(delta)
    prev=t
assert state["wide"]==state["urgent"]==0
print("wide_workers\turgent_wait_pct")
for n,v in sorted(hist.items()):
    print(n,round(100*v/sum(hist.values()),3),sep="\t")
