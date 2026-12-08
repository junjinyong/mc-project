"""Locate the 32-layer expert and dense-pack kernels in marked decode windows."""
import sqlite3
import sys
from pathlib import Path

print("arm\tforward\tgate_up_ms\tdown_ms\tactivate_ms\tdense_pack_ms\tgraph_ms")
for spec in sys.argv[1:]:
    arm,path=spec.split("=",1)
    db=sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True)
    windows=db.execute("select start,end from NVTX_EVENTS where text='steady16' order by start").fetchall()
    assert len(windows)==3
    for index,(a,b) in enumerate(windows,1):
        rows=db.execute("""select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k
            join StringIds s on k.demangledName=s.id where k.graphNodeId is not null and
            k.start>=? and k.end<=? order by k.start""",(a,b)).fetchall()
        def duration(match,count):
            values=[end-start for start,end,name in rows if match(name)]
            assert len(values)==count,(arm,index,len(values),count)
            return sum(values)/1e6
        values=[duration(lambda n:"native_expert<(bool)1," in n,32),
                duration(lambda n:"native_expert<(bool)0," in n,32),
                duration(lambda n:"activate_experts<" in n,32),
                duration(lambda n:"pack_activation_tiles<" in n or "pack_prefill_lanes(" in n,64),
                (rows[-1][1]-rows[0][0])/1e6]
        print(arm,index,*(f"{v:.6f}" for v in values),sep="\t")
