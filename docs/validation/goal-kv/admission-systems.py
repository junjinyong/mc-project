"""Attribute CUDA allocation calls and intervening CPU intervals at the start of a marked full prefill."""
from pathlib import Path
import sqlite3
import sys
from statistics import mean

report = Path(sys.argv[1]).resolve()
rows = Path(sys.argv[2]).read_text().split('kernel\ttotal_ms')[0].strip().splitlines()
with sqlite3.connect(f'file:{report}?mode=ro', uri=True) as sql:
    print('batch\twidth\tkv_allocations\tallocation_api_ms\tinter_request_cpu_ms\tmean_intra_request_gap_us')
    for line in rows[1:]:
        fields = line.split('\t')
        if fields[-1]!='1':
            continue
        batch, n = map(int, fields[1:3])
        start = sql.execute("select start from NVTX_EVENTS where text=?", (f'prefill/{batch}',)).fetchone()[0]
        before = sql.execute("""select v.value,r.start,r.end from CUPTI_ACTIVITY_KIND_RUNTIME r
                                join StringIds v on r.nameId=v.id where r.end<=? order by r.start desc limit ?""",
                             (start,n*32+4)).fetchall()[::-1]
        assert [x[0].split('_')[0] for x in before[-4:]]==['cudaMallocAsync','cudaMemcpy','cudaLaunchKernel','cudaFreeAsync']
        allocations = before[:-4]
        assert len(allocations)==32*n and all(name.startswith('cudaMallocAsync') for name,*_ in allocations)
        gap = [(allocations[i][1]-allocations[i-1][2])/1e6 for i in range(1,len(allocations))]
        between = sum(ms for i,ms in enumerate(gap,1) if i%32==0)
        within = mean(ms for i,ms in enumerate(gap,1) if i%32)
        print(batch,n,len(allocations),round(sum(b-a for _,a,b in allocations)/1e6,5),round(between,5),round(1000*within,3),sep='\t')
