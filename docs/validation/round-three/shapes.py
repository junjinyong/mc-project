"""Count actual decode forwards and their contribution to weighted service from a worker trace."""
import argparse
import csv
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def measure(directory):
    log = directory.with_suffix(".log").read_text()
    assert "Mismatched requests: 0/1024" in log
    metric = float(re.search(r"Weighted E2E latency: ([\d.]+)", log)[1])
    priorities, lengths = {}, {}
    slots = defaultdict(dict)
    finished = defaultdict(dict)
    intervals = defaultdict(list)
    for trace in directory.glob("rank-*.tsv"):
        starts = {}
        for line in trace.read_text().splitlines():
            tick, worker, ordinal, kind, a, b, c = line.split()
            tick, a, b, c = map(int, (tick, a, b, c))
            batch = (worker, ordinal)
            if kind == "dequeue":
                priorities[a], lengths[a] = b, c
            elif kind == "assign":
                slots[batch][b] = a
            elif kind == "complete":
                finished[batch][a] = tick
            elif kind == "forward_begin":
                starts[batch, a] = tick
            elif kind == "forward_end" and a > 0:
                intervals[batch].append((a, starts.pop((batch, a)), tick, b))

    assert len(priorities) == 1024
    total_weight = sum(priorities.values())
    calls = Counter()
    weighted_ms = Counter()
    contexts = []
    for batch, phases in intervals.items():
        for step, start, end, size in phases:
            active = [request for slot, request in slots[batch].items() if finished[batch][slot] >= end]
            assert len(active) == size
            calls[size] += 1
            weighted_ms[size] += (end - start) * 1e-6 * sum(priorities[r] for r in active) / total_weight
            contexts.extend(lengths[r] + step for r in active)
    small = sum(weighted_ms[n] for n in range(1, 5))
    return [directory.name, f"{metric:.3f}", sum(calls.values()), sum(calls[n] for n in range(1, 5)),
            len(contexts), sum(n*calls[n] for n in range(1, 5)), f"{sum(weighted_ms.values()):.3f}",
            f"{small:.3f}", f"{100*small/metric:.2f}", min(contexts), statistics.median(contexts),
            max(contexts), sum(v <= 32 for v in contexts)]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directories", nargs="+", type=Path)
args = parser.parse_args()
writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
writer.writerow(["run", "traced_weighted_ms", "decode_forwards", "forwards_1_to_4", "decode_rows",
                 "rows_1_to_4", "all_weighted_decode_ms", "weighted_1_to_4_ms", "percent_of_traced_E2E",
                 "min_context", "median_context", "max_context", "rows_context_le32"])
for directory in args.directories:
    writer.writerow(measure(directory))
