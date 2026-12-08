"""Summarize 32 layers in marked, full-width replay windows on the release."""
import sqlite3
import sys

conn = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
windows = conn.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='steady16' ORDER BY start").fetchall()
assert len(windows) == 3
print("forward\tpack_ms\texperts_ms\tgraph_ms")
for i, (start, end) in enumerate(windows):
    nodes = conn.execute("""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.demangledName WHERE k.graphNodeId IS NOT NULL
        AND k.start>=? AND k.end<=? ORDER BY k.start""", (start, end)).fetchall()
    pack = [b-a for a,b,name in nodes if "pack_expert_inputs" in name or "pack_routed_tokens" in name]
    experts = [b-a for a,b,name in nodes if any(t in name for t in (
        "pack_routed_tokens", "pack_expert_inputs", "native_expert", "activate_experts", "combine_down"))]
    assert len(pack) == 32 and len(experts) == 160, (len(pack), len(experts))
    print(i+1, *(f"{t/1e6:.6f}" for t in [sum(pack), sum(experts), nodes[-1][1]-nodes[0][0]]), sep="\t")
