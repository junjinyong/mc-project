"""Compare priority-weighted durations of the same request IDs in two traced builds."""
from pathlib import Path
import runpy
import sys

v = Path(__file__).resolve().parents[1]
phase = runpy.run_path(str(v / "width24/service.py"))
seed, runs = sys.argv[1], Path(sys.argv[2])
plan_path = Path("obj/validation/width24-service") / f"seed-{seed}.txt"
plan = {int(i): (float(t)*1000, int(b), int(p)) for i,t,b,p in
        (s.split() for s in plan_path.read_text().splitlines())}
print("seed", "arm", "cohort", "requests", *phase["phases"], sep="\t")
cohorts = {"all":set(plan), "burst":{i for i in plan if plan[i][1]>=0},
           "lull":{i for i in plan if plan[i][1]<0}, "urgent":{i for i in plan if plan[i][2]>=5}}
for d in sorted(runs.iterdir()):
    records = phase["read_run"](d, plan)
    for name, ids in cohorts.items():
        print(seed, d.name.split("-",2)[2], name, len(ids),
              *(f"{phase['weighted'](records,plan,ids,k):.5f}" for k in phase["phases"]), sep="\t")
