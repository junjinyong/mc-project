"""Collect complete same-seed pairs. Keep partial or failed pairs out of the comparison."""
import csv
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean
import sys

dest=Path(__file__).resolve().parent
groups=defaultdict(dict)
for job in sys.argv[1:]:
    for log in sorted((Path("obj/validation/round-four/runs")/job).glob("*.log")):
        text=log.read_text()
        order, seed, label=log.stem.split("-",2)
        mismatches=re.search(r"^Mismatched requests: (\d+)/1024$",text,re.M)
        if not mismatches:
            continue
        assert 'Validation: PASSED!' in text and 'Warm-up: OFF' in text
        ms,grade=[float(re.search(rf"^{k} E2E latency: ([\d.]+)",text,re.M)[1]) for k in ('Weighted','Grading')]
        assert abs(grade-ms*(1+.01*int(mismatches[1])))<.001
        assert label not in groups[job,seed]
        groups[job,seed][label]=dict(job=job,order=order,seed=seed,mode=label,nodes=re.search(r' nodes=(\S+)',text)[1],
                                    weighted_ms=ms,grading_ms=grade,mismatches=mismatches[1],sha256=text.split()[0])
rows=[]
by_seed=defaultdict(list)
for (job,seed),group in groups.items():
    if group.keys()!={'expert-packed','real-rows'}: continue
    a,b=group['expert-packed'],group['real-rows']
    assert a['nodes']==b['nodes']
    rows.extend(sorted((a,b),key=lambda x:x['order']))
    by_seed[int(seed)].append((a['weighted_ms'],b['weighted_ms']))
if not rows:
    raise ValueError('no complete pair')
with (dest/'scores.tsv').open('w') as file:
    writer=csv.DictWriter(file,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
for seed,values in sorted(by_seed.items()):
    a,b=map(mean,zip(*values))
    print(seed,len(values),f'{a:.6f}',f'{b:.6f}',f'{a-b:.6f}')
