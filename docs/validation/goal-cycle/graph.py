"""Summarize CUDA graph-node intervals inside each of three steady decode forwards."""
import sqlite3
import sys
from collections import Counter
from pathlib import Path

db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
windows = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='steady16' ORDER BY start").fetchall()
assert len(windows) == 3
print("forward", "kernel", "calls", "total_ms", sep="\t")
for i, (start, end) in enumerate(windows, 1):
    nodes = db.execute("""SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName WHERE k.graphNodeId IS NOT NULL
        AND k.start>=? AND k.end<=? ORDER BY k.start""", (start, end)).fetchall()
    assert len(nodes) >= 32
    times, counts = Counter(), Counter()
    for name, lo, hi in nodes:
        times[name] += (hi-lo)/1e6
        counts[name] += 1
    for name, ms in times.items():
        print(i, name, counts[name], f"{ms:.6f}", sep="\t")
    print(i, "graph", len(nodes), f"{(nodes[-1][2]-nodes[0][1])/1e6:.6f}", sep="\t")
