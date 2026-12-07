"""Measure large-forward exposure and replay an extra arrival credit on a frozen timeline."""
from collections import defaultdict
from pathlib import Path
import runpy
import sys

validation = Path(__file__).resolve().parents[1]
service = runpy.run_path(str(validation / "width24/service.py"))
worker = service["worker"]
directory = Path(sys.argv[1])
seed = directory.name.split("-")[1]
arrivals = Path("obj/validation/width24-service") / f"seed-{seed}.txt"
plan = {int(i): (float(t)*1000, int(b), int(p)) for i, t, b, p in
        (line.split() for line in arrivals.read_text().splitlines())}
weight = sum(p for _, _, p in plan.values())
visits = rows = duration = 0
row_visits = defaultdict(int)

def visit(rid, priority, dispatch, submit, start, done, slot, initial, parts, forwards):
    global visits, rows, duration
    for forward in forwards:
        if forward["mask"] & (1 << slot) and forward["rows"] >= 128:
            row_visits[forward["rows"]] += priority
            visits += priority
            rows += priority * forward["rows"]
            duration += priority * (forward["end"] - forward["start"])

log = (directory / "eval.log").read_text()
worker["analyze"](directory, worker["read_ms"](log, "Weighted E2E latency"), visit)
print("large_forward_visits", visits/weight, "mean_rows", rows/visits, "weighted_ms", duration/weight)

for lo, hi in ((128, 128), (128, 192), (193, 226), (227, 287), (288, 10000)):
    print("rows", lo, hi, "visits", sum(p for m,p in row_visits.items() if lo<=m<=hi)/weight)

records = service["read_run"](directory,plan)
rid, row = next(iter(records.items()))
offset = row["submit"]-row["e2e"]-plan[rid][0]
late, ends, assigned = defaultdict(list), defaultdict(list), {}
for time, rank, batch, kind, a, b, c in worker["read_events"](directory)[0]:
    key = rank, batch
    if kind in ("initial", "late"):
        assigned[a] = time
    if kind == "late":
        late[key].append(a)
    if kind == "end":
        ends[key].append(time)

taken = set()
advance = charged = 0.0
nonempty = tails = 0
for key in sorted(late, key=lambda k: ends[k][7] if len(ends[k]) >= 8 else float("inf")):
    if len(ends[key]) != 10:
        continue
    tails += 1
    time = ends[key][7]
    tail = ends[key][-1]-time
    candidates = [i for i in assigned if i not in taken and plan[i][0]+offset <= time < assigned[i]]
    candidates.sort(key=lambda i: (-plan[i][2], assigned[i]))
    new = candidates[:16-len(late[key])]
    taken.update(new)
    if new:
        nonempty += 1
        advance += sum(plan[i][2] * min(tail, assigned[i]-time) for i in new)/weight
        charged += sum(plan[i][2] for i in late[key])/weight
print("tails", tails, "nonempty", nonempty, "requests", len(taken),
      "capped_assignment_gain_ms", advance, "incumbent_ms_per_ms", charged)
