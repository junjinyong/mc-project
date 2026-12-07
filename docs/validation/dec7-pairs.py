"""Check five-seed passes using raw evaluator scores and the exact same-node pairs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

SEEDS = (42, 73, 1352393831, 1491460648, 1834304344)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("candidate")
parser.add_argument("--control", default="goal-densenorm")
parser.add_argument("--ledger", type=Path, default=Path(__file__).with_name("dec7-scores.tsv"))
parser.add_argument("--require-complete", action="store_true", help="Fail unless both five-seed passes are complete")
parser.add_argument("--target", type=float, help="Require both complete five-seed means to meet this many ms")
args = parser.parse_args()
with args.ledger.open() as handle:
    runs = list(csv.DictReader(handle, delimiter="\t"))
arm_runs = [r for r in runs if r["build"] == args.candidate]
if not arm_runs:
    raise SystemExit("No completed candidate runs")
for label in (args.candidate, args.control):
    selected = [r for r in runs if r["build"] == label]
    assert len({r["sha256"] for r in selected}) == 1, f"Multiple executables for {label}"
    assert all(r["requests"] == "1024" for r in selected)
groups = defaultdict(dict)
for r in runs:
    groups[(int(r["job"]), int(r["seed"]))][int(r["order"])] = r
pairs = defaultdict(list)
for (job,seed), group in sorted(groups.items()):
    used = set()
    for i,a in sorted(group.items()):
        b = group.get(i+1)
        if i in used or i+1 in used or b is None or {a["build"], b["build"]} != {args.control,args.candidate}:
            continue
        assert a["nodes"] == b["nodes"]
        forward = a["build"] == args.control
        if any(p[0] == forward for p in pairs[seed]):
            continue
        ctrl, cand = (a,b) if forward else (b,a)
        pairs[seed].append((forward,job,ctrl,cand))
        used.update((i,i+1))
        print(job,seed,"AB" if forward else "BA",ctrl["weighted_ms"],cand["weighted_ms"],
              ctrl["mismatches"],cand["mismatches"],sep="\t")
bad = sum(int(r["mismatches"]) for r in arm_runs)
print(f"All official candidate observations: {bad} mismatches across {len(arm_runs)*1024} requests")
means = []
for index in (0,1):
    missing = [s for s in SEEDS if len(pairs[s]) <= index]
    if missing:
        print(f"Pass {index+1} still needs seeds {missing}")
        continue
    selected = [pairs[s][index] for s in SEEDS]
    base = mean(float(p[2]["weighted_ms"]) for p in selected)
    cand = mean(float(p[3]["weighted_ms"]) for p in selected)
    means.append(cand)
    penalized = mean(float(p[2]["grading_ms"]) for p in selected)
    print(f"Pass {index+1}: control {base:.6f}, candidate {cand:.6f}, change {cand-base:+.6f} ms, "
          f"penalized control {penalized:.6f} ms, control errors {sum(int(p[2]['mismatches']) for p in selected)}")
if bad:
    raise SystemExit("Candidate disqualified by the zero-mismatch requirement")
if (args.require_complete or args.target is not None) and len(means) != 2:
    raise SystemExit("Verification incomplete")
if args.target is not None and any(value > args.target for value in means):
    raise SystemExit(f"At least one pass exceeds {args.target:.3f} ms")
