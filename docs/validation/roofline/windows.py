"""Sum kernel service inside three marked, full-width online CUDA Graph replays."""
import csv
import sqlite3
import sys
from pathlib import Path
columns = {"gate": "native_expert<(bool)1,", "down": "native_expert<(bool)0,",
           "qkv": "decode_qkv_product(", "output": "fused_decode_output(", "expert_pack": "pack_routed_tokens("}
out=csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
out.writerow(("arm","window",*(k+"_ms" for k in columns),"graph_ms"))
for pair in sys.argv[1:]:
    arm,path=pair.split("=",1)
    with sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True) as db:
        windows=db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='steady16' ORDER BY start").fetchall()
        assert len(windows)==3
        for i,(start,end) in enumerate(windows,1):
            nodes=db.execute("""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.demangledName=s.id WHERE k.graphNodeId IS NOT NULL
                AND k.start>=? AND k.end<=? ORDER BY k.start""",(start,end)).fetchall()
            times=[]
            for label in columns.values():
                durations=[b-a for a,b,name in nodes if label in name]
                assert len(durations)==32
                times.append(sum(durations)/1e6)
            out.writerow((arm,i,*(round(v,6) for v in times),round((nodes[-1][1]-nodes[0][0])/1e6,6)))
