"""Partition three marked, steady full-width forward calls into 32-layer stages."""
import sqlite3
import sys
from pathlib import Path

names = ("input_norm", "qkv_pack", "qkv_product", "qkv_finish", "rope", "attention",
         "o_pack", "o_product", "o_finish", "post_norm", "route", "tiles", "expert_pack",
         "gate_up", "activate", "down", "combine")
markers = ("hidden_norm", "pack_activation", "qkv", "finish_decode", "rotate_and_append",
           "short_attention", "pack_activation", "projection", "finish_projection", "hidden_norm",
           "project_and_route", "make_routed_tiles", "pack_expert_inputs", "native_expert",
           "activate_experts", "native_expert", "combine_down")
print("width", *names, "graph_gaps", "overlap", "outside_graph", "graph", "forward", sep="\t")
for arg in sys.argv[1:]:
    width, path = arg.split("=", 1)
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    windows = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='steady16' ORDER BY start").fetchall()
    assert len(windows) == 3
    for start, end in windows:
        nodes = db.execute("""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.demangledName WHERE k.graphNodeId IS NOT NULL
            AND k.start>=? AND k.end<=? ORDER BY k.start""", (start,end)).fetchall()
        assert len(nodes)==32*len(names)
        times = []
        for index, marker in enumerate(markers):
            group = nodes[index::len(names)]
            assert all(marker in name for a,b,name in group), (index,group[0])
            times.append(sum(b-a for a,b,name in group))
        graph = nodes[-1][1] - nodes[0][0]
        wall = end-start
        last = nodes[0][0]
        gaps = 0
        for a,b,_ in nodes:
            gaps += max(0,a-last)
            last = max(last,b)
        overlap = sum(times) - (graph-gaps)
        assert gaps>=0 and overlap>=0
        print(width, *(f"{v/1e6:.6f}" for v in (*times, gaps, overlap, wall-graph, graph, wall)), sep="\t")
