"""Summarize fixed-input ABBA event samples after an output comparison passes."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

output = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
output.writerow(["job", "candidate", "op", "rows", "expert_count", "samples_per_arm",
                 "control_us", "candidate_us", "delta_us"])
for job in sys.argv[1:]:
    root = Path("obj/validation/ampere-dec8")
    assert "fixed comparisons passed" in (root / f"{job}.log").read_text()
    folder = root / f"{job}-fixed"
    candidate, = folder.glob("a86-*.tsv")
    groups = defaultdict(lambda: [[], []])
    for index, path in enumerate((folder / "base.tsv", candidate)):
        for line in path.read_text().splitlines():
            fields = line.split()
            if fields[0] == "rows":
                key = ("expert chain", int(fields[1]), int(fields[3]))
                duration = float(fields[-2])
            else:
                key = (fields[0], int(fields[2]), "")
                duration = float(fields[3])
            groups[key][index].append(duration)
    for (op, rows, experts), (a, b) in sorted(groups.items()):
        assert len(a) == len(b) and len(a) in (2, 6)
        output.writerow([job, candidate.stem, op, rows, experts, len(a),
                         *[f"{v:.3f}" for v in (mean(a), mean(b), mean(b)-mean(a))]])
