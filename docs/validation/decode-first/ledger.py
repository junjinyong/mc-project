"""Collect completed uninstrumented scores and GPU-event diagnostics separately."""
import csv
from pathlib import Path
import re
import runpy
import sys

analysis = runpy.run_path(str(Path(__file__).resolve().parents[1] / "seed42-phases/analyze.py"))
fields = "job order seed label nodes sha256 weighted_ms mismatches samples graph_ms forward_ms weighted_decode_ms ready_ms".split()
writer = csv.DictWriter(sys.stdout, fields, restval="NA", delimiter="\t", lineterminator="\n")
writer.writeheader()
for log in sorted(Path(sys.argv[1]).glob("*/*/eval.log")):
    data = log.read_text()
    if "Validation: PASSED!" not in data:
        continue
    directory = log.parent
    order, seed, label = directory.name.split("-", 2)
    ms = analysis["read_ms"](data, "Weighted E2E latency")
    mismatches = re.search(r"^Mismatched requests: (\d+)/1024$", data, re.M)
    assert mismatches and "Warm-up: OFF" in data and "Number of sequences: 1024" in data
    assert abs(analysis["read_ms"](data, "Grading E2E latency") - ms*(1+.01*int(mismatches[1]))) < .001
    row = dict(job=directory.parent.name, order=order, seed=seed, label=label,
               nodes=(directory/"nodes").read_text().strip(), sha256=(directory/"hash").read_text().split()[0],
               weighted_ms=ms, mismatches=mismatches[1])
    if label.startswith("gpu-"):
        phase = analysis["analyze"](directory, ms)
        row.update(samples=phase["samples"], graph_ms=f"{phase['sampled_graph_mean']:.6f}",
                   forward_ms=f"{phase['sampled_wall_mean']:.6f}", weighted_decode_ms=f"{phase['decode']:.6f}",
                   ready_ms=f"{phase['ready']:.6f}")
    writer.writerow(row)
