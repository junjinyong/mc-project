"""Summarize finished evaluator runs and compare paired controls within allocations."""
import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

root = Path("obj/validation/round-three/runs")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ledger", type=Path)
parser.add_argument("--control", default="base")
parser.add_argument("--candidate")
parser.add_argument("--exclude-jobs", nargs="*", default=[])
args = parser.parse_args()
rows = []
for log in sorted(root.glob("*/*.log")):
    pos, seed, name = log.stem.split("-", 2)
    raw = log.read_text(errors="replace")
    latency = re.search(r"^Weighted E2E latency: ([\d.]+)",raw,re.M)
    mismatches = re.search(r"^Mismatched requests: (\d+)/1024",raw,re.M)
    grading = re.search(r"^Grading E2E latency: ([\d.]+)",raw,re.M)
    if latency and mismatches and "Validation: PASSED!" in raw and log.parent.name not in args.exclude_jobs:
        rows.append((log.parent.name, int(pos), int(seed), name, float(latency[1]), int(mismatches[1]),
                     float(grading[1]) if grading else None, raw.split()[0]))
if args.ledger:
    with args.ledger.open("w") as output:
        writer = csv.writer(output,delimiter="\t",lineterminator="\n")
        writer.writerow(("job","position","seed","variant","weighted_ms","mismatches","grading_ms","sha256"))
        writer.writerows(rows)
if args.candidate:
    groups=defaultdict(lambda: defaultdict(list))
    for job, _, seed, name, value, mismatches, _, _ in rows:
        groups[job,seed][name].append(value)
    paired=defaultdict(list)
    for (job,seed), variants in groups.items():
        if args.control in variants and args.candidate in variants:
            delta=statistics.mean(variants[args.control])-statistics.mean(variants[args.candidate])
            paired[seed].append(delta)
            print("pair",job,seed,round(delta,3))
    for seed, values in paired.items():
        print("seed",seed,round(statistics.mean(values),3),"pairs",len(values))
    if paired:
        print("equal-seed mean",round(statistics.mean(statistics.mean(v) for v in paired.values()),3))
