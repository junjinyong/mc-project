"""Summarize a rank trace from compare-discovery.sh with MC_TRACE_SERIES=1."""
import re
import runpy
import sys
from collections import Counter
from pathlib import Path

directory = Path(sys.argv[1])
log = directory.with_suffix(".log").read_text()
assert "Mismatched requests: 0/1024" in log
metric = float(re.search(r"Weighted E2E latency: ([\d.]+)", log)[1])
worker = runpy.run_path(str(Path(__file__).with_name("worker-profile.py")))
events = worker["load"](directory)
batches, _, _ = worker["analyze"](events, metric, 16)
priorities, slots, submitted = {}, {}, {}
reuse, seen, saved = Counter(), 0, 0
for t, rank, batch, kind, a, b, c in events:
    if kind == "dequeue":
        priorities[a] = b
    elif kind == "assign":
        slots[rank, batch, b] = a
    elif kind == "submit":
        submitted[a] = t
    elif kind == "reuse":
        assert 0 <= b < c
        reuse[b] += 1
        seen += c
        saved += b
if reuse:
    assert reuse.total() == 1024
    print("Restored / original prompt rows:", saved, seen, f"({saved/seen:.2%})")
    print("Restored rows per request (rows, frequency):", sorted(reuse.items()))
for high in (False, True):
    prefill = service = weights = count = 0
    for (rank, ordinal), batch in batches.items():
        for slot, completion in batch["complete"]:
            request = slots[rank, ordinal, slot]
            weight = priorities[request]
            if (weight >= 5) != high:
                continue
            prefill += weight * sum(b-a for step, a, b, _ in batch["intervals"] if step == 0 and b <= completion)
            service += weight * (submitted[request] - batch["assigned"])
            weights += weight
            count += 1
    print(f"priority {'5-10' if high else '1-2'}: n={count} weighted prefill={prefill/weights:.3f} "
          f"service={service/weights:.3f} ms")
