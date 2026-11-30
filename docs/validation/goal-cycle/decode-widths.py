"""Attribute pure-decode time and forward count per priority-weighted request to each batch width."""
import csv
import runpy
import sys
from collections import defaultdict
from pathlib import Path

v = Path(__file__).resolve().parents[1]
reader = runpy.run_path(str(v / "seed42-phases/analyze.py"))
out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
out.writerow(["arm", "width", "weighted_steps", "weighted_ms"])

for directory in map(Path, sys.argv[1:]):
    durations = defaultdict(float)
    steps = defaultdict(int)

    def observe(rid, priority, dispatch, submit, start, done, slot, initial, parts, forwards):
        slot_ms = 0.0
        for f in forwards:
            if f["phase"] == "decode" and f["mask"] & (1 << slot):
                span = f["end"] - f["start"]
                steps[f["width"]] += priority
                durations[f["width"]] += priority * span
                slot_ms += span
        assert abs(slot_ms - parts["decode"]) < 1e-6

    log = (directory / "eval.log").read_text()
    summary = reader["analyze"](directory, reader["read_ms"](log, "Weighted E2E latency"), observe)
    assert abs(sum(durations.values()) / summary["weight"] - summary["decode"]) < 1e-6
    for width in sorted(steps):
        out.writerow([directory.name, width, f'{steps[width]/summary["weight"]:.5f}',
                      f'{durations[width]/summary["weight"]:.5f}'])
