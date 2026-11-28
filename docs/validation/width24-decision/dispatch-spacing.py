"""Find the next observed initial dispatch to a different worker after widening."""
import runpy
import sys
from pathlib import Path

reader=runpy.run_path(str(Path(__file__).parents[1]/"seed42-phases/analyze.py"))
events,_=reader["read_events"](Path(sys.argv[1]))
assign={}
for t,w,b,k,i,slot,c in events:
    if k=="initial":
        assign.setdefault((t,w,b),[]).append(i)
groups=sorted(assign)
print("worker\tbatch\twidth\tnext_other_dispatch_ms")
for index,(t,w,b) in enumerate(groups):
    width=len(assign[t,w,b])
    if width!=24:
        continue
    other=next((tt for tt,ww,bb in groups[index+1:] if ww!=w),None)
    if other is not None:
        print(w,b,width,f"{other-t:.3f}",sep="\t")
