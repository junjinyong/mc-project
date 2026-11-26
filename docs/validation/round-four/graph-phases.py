"""Summarize actual graph replay boundaries in an NVTX forward capture."""
from pathlib import Path
import sqlite3
import sys

db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
query = db.execute
print("pass\td2d_calls\td2d_us\tpost_graph_gathers\tgather_us\tpost_graph_small_h2d\tgraph_end_to_norm_us")
for idx, (a, b) in enumerate(query("select start,end from NVTX_EVENTS where text='forward' order by start")):
    graphs = list(query("select start,end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where start between ? and ?", (a,b)))
    if len(graphs) != 1:
        continue
    _, end = graphs[0]
    d2d, copy = query("""select count(*),coalesce(sum(end-start),0)/1000. from CUPTI_ACTIVITY_KIND_MEMCPY
                      where start between ? and ? and copyKind=8""", (a,b)).fetchone()
    n, gather = query("""select count(*),coalesce(sum(k.end-k.start),0)/1000. from CUPTI_ACTIVITY_KIND_KERNEL k
                      join StringIds s on s.id=k.shortName where k.start between ? and ? and s.value='gather_kernel'""", (end,b)).fetchone()
    small, = query("""select count(*) from CUPTI_ACTIVITY_KIND_MEMCPY where start between ? and ? and copyKind=1 and bytes<=256""", (end,b)).fetchone()
    norm, = query("""select min(k.start) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
                     where k.start between ? and ? and s.value='hidden_norm'""", (end,b)).fetchone()
    print(f"{idx}\t{d2d}\t{copy:.3f}\t{n}\t{gather:.3f}\t{small}\t{(norm-end)/1000:.3f}")
