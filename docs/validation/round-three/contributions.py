"""Pair unprofiled controls and candidates within a Slurm allocation and seed."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


cases = [
    ("1", "off", "fifo"), ("2", "base", "parallel-qo"), ("2-staging", "base", "staged"),
    ("2-register", "base", "register"), ("2-splits", "register", "parallel-qo"),
    ("3", "base", "fp32"), ("4", "base", "small"), ("5", "base", "continuous"),
    ("6", "base", "adaptive"), ("7", "base", "compact"), ("8a", "base", "fused"),
    ("8b", "base", "attention"), ("8c", "base", "express"), ("9", "fifo", "lru"),
    ("1+5", "fifo", "fifo-join"), ("1+5+2", "fifo-join", "fifo-join-parallel"),
    ("1+5+2+8a", "fifo-join-parallel", "fifo-join-parallel-fused"),
    ("combined", "base", "fifo-acceptance"),
    ("QO-on-combined", "fifo-join-fused", "fifo-join-parallel-fused"),
    ("join-on-combined", "fifo-parallel-fused", "fifo-join-parallel-fused"),
    ("5+6", "continuous", "continuous-adaptive"), ("9-clock", "clock-fifo", "clock-clock"),
    ("clock-vs-lru", "clock-lru", "clock-clock"), ("clean-QO", "fifo", "fifo-qo-clean"),
]
groups = defaultdict(lambda: defaultdict(list))
with Path(sys.argv[1]).open() as source:
    for row in csv.DictReader(source, delimiter="\t"):
        groups[(row["job"], int(row["seed"]))][row["variant"]].append(row)


def mean_ms(rows):
    return statistics.mean(float(row["weighted_ms"]) for row in rows)


writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
writer.writerow(["idea", "control", "candidate", "seed", "pairs", "control_ms", "candidate_ms", "saved_ms",
                 "min_saved_ms", "max_saved_ms", "candidate_mismatches", "jobs"])
for idea, control, candidate in cases:
    for seed in (42, 73, 1352393831):
        paired = []
        for (job, run_seed), variants in groups.items():
            if run_seed != seed or control not in variants or candidate not in variants:
                continue
            if idea == "1" and job == "100719":  # older FIFO-only binary
                continue
            a, b = variants[control], variants[candidate]
            if idea in ("1", "9", "9-clock", "clock-vs-lru"):
                assert len({r["sha256"] for r in a+b}) == 1
            paired.append((mean_ms(a), mean_ms(b), sum(int(r["mismatches"]) for r in b), job))
        if not paired:
            continue
        a, b, errors, jobs = zip(*paired)
        deltas = [x-y for x,y in zip(a,b)]
        figures = [statistics.mean(a), statistics.mean(b), statistics.mean(deltas), min(deltas), max(deltas)]
        writer.writerow([idea, control, candidate, seed, len(paired), *(f"{v:.6f}" for v in figures),
                         sum(errors), ",".join(jobs)])
