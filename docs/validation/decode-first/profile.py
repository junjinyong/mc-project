"""Summarize only the complete CUDA Graph replays inside the marked forwards."""
from pathlib import Path
import sqlite3
import sys

db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
windows = db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text='steady16' ORDER BY start").fetchall()
if len(windows) != 3:
    raise ValueError(f"expected three marked forwards, got {len(windows)}")

print("step\tnodes\tgraph_ms\tkernel_ms\tgap_ms\tqkv_span_ms\tgate_up_ms\tdown_ms")
for index, (begin, end) in enumerate(windows, 1):
    nodes = db.execute("""
        SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.demangledName
        WHERE k.graphNodeId IS NOT NULL AND k.start >= ? AND k.end <= ?
        ORDER BY k.start
    """, (begin, end)).fetchall()
    graph = nodes[-1][1] - nodes[0][0]
    busy = sum(b-a for a, b, name in nodes)
    layers = [i for i, (_, _, name) in enumerate(nodes) if "hidden_norm<(bool)0>" in name]
    rotations = [i for i, (_, _, name) in enumerate(nodes) if "rotate_and_append" in name]
    if len(layers) != 32 or len(rotations) != 32:
        raise ValueError("incomplete layer stack")
    qkv = 0
    for first, rotate in zip(layers, rotations):
        ops = nodes[first+1:rotate]
        if len(ops) not in (3, 9) or "pack_activation_tiles" not in ops[0][2]:
            raise ValueError("unexpected Q/K/V sequence")
        qkv += ops[-1][1] - ops[0][0]
    expert = []
    for mode in (1, 2):
        times = [b-a for a, b, name in nodes if f"Projection){mode}>" in name]
        if len(times) != 32:
            raise ValueError("incomplete expert projections")
        expert.append(sum(times))
    print(index, len(nodes), *(f"{v/1e6:.6f}" for v in (graph, busy, graph-busy, qkv, *expert)), sep="\t")
