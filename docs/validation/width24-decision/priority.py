"""Report eligible wide batches and the per-priority cost to identical request IDs."""
from collections import defaultdict
from pathlib import Path
import runpy
import sys

utils = runpy.run_path(str(Path(__file__).parents[1]/"width24/service.py"))
plan_file, baseline, candidate = map(Path, sys.argv[1:])
plan = {int(i): (1000*float(a),int(b),int(p)) for i,a,b,p in
        (line.split() for line in plan_file.read_text().splitlines())}
a,b = [utils["read_run"](path,plan) for path in (baseline,candidate)]
events,_ = utils["worker"]["read_events"](candidate)
groups=defaultdict(list)
for _,worker,batch,kind,rid,_,_ in events:
    if kind=="initial":
        groups[worker,batch].append(rid)
wide=[ids for ids in groups.values() if len(ids)==24]
normal=sum(all(plan[i][2]<=2 for i in ids) for ids in wide)
print("eligible",normal,"of",len(wide))
for label,ids in (("wide_urgent",[i for g in wide for i in g if plan[i][2]>2]),
                  ("wide_ordinary",[i for g in wide for i in g if plan[i][2]<=2]),
                  ("all_urgent",[i for i in a if plan[i][2]>2])):
    if ids:
        values=[utils["weighted"](rows,plan,ids,"e2e") for rows in (a,b)]
        print(label,len(ids),*(round(v,3) for v in values))
