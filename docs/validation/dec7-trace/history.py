"""Compare per-token, per-layer prefill routes across independently scheduled online histories."""
from pathlib import Path
from collections import Counter
import csv
import os
import argparse
from analyze import collect, dataset, key, words


def histories(path):
    events,details=collect(path)
    prompts=dataset(Path('/mc/project-data/inputs.bin'))
    indices={key(p):i for i,p in enumerate(prompts)}
    assert len(indices)==len(prompts)
    result={}
    for rank,ev in events.items():
        restored={}
        admitted={}
        forward_width=Counter()
        outputs={}
        for k,batch,slot,a,b,x,y in ev:
            handle=(batch,slot)
            if k=='P': restored[handle]=a,indices[x]
            elif k=='A': admitted[handle]=indices[x]
            elif k=='W': outputs[handle]=a,x
            elif k=='F': forward_width[a]+=b
        for idx,(group,per_layer) in details[rank].items():
            offset=0
            for batch,slot,rows,cached_output_steps in group:
                h=(batch,slot)
                if not cached_output_steps:
                    rid=admitted[h]
                    n,parent=restored.get(h,(0,None))
                    prefix=result[parent][0][:n] if n else []
                    routes=[bytes(col[offset+i] for col in per_layer) for i in range(rows)]
                    assert rid not in result and len(prefix)+len(routes)==len(prompts[rid])
                    result[rid]=(prefix+routes,outputs[h],len(group),forward_width[idx],rank,batch,slot,n,parent)
                offset+=rows
    assert len(result)==1024
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('online',nargs='+',type=Path)
    p.add_argument('--public-row',type=int)
    p.add_argument('--differences',type=Path,help='Record the earliest differing expert choice for each public row and comparison')
    args=p.parse_args()
    if args.differences is None and os.getenv('SLURM_JOB_ID'):
        args.differences=args.online[0].parent/f"differences-{os.environ['SLURM_JOB_ID']}.tsv"
    output=args.differences.open('w') if args.differences else None
    audit=csv.writer(output,delimiter='\t',lineterminator='\n') if output else None
    if audit: audit.writerow(['source','candidate','public_row','layer','token_position','base_experts','candidate_experts','base_cached','candidate_cached','differing_pairs','winner_changed'])
    base=histories(args.online[0])
    for path in args.online[1:]:
        current=histories(path)
        count=Counter()
        examples=[]
        for rid,(history,(top,checksum),*base_where) in base.items():
            cand,(top2,sum2),*where=current[rid]
            diffs=[(layer,i) for i,(a,b) in enumerate(zip(history,cand))
                   for layer,(x,y) in enumerate(zip(a,b)) if x!=y]
            count['changed_first_logit_crc']+=checksum!=sum2
            count['changed_winner']+=top!=top2
            count['changed_prefill_expert_history']+=bool(diffs)
            count['changed_expert_pairs']+=len(diffs)
            if diffs:
                layer,token=min(diffs)
                x,y=history[token][layer],cand[token][layer]
                # Layer and token coordinates are zero-based; prefix lengths identify
                # whether the route originated in this request or its recorded producer.
                examples.append((rid,(layer,token),len(diffs)))
                if audit: audit.writerow([args.online[0].name,path.name,rid,layer,token,
                    f'{x>>4},{x&15}',f'{y>>4},{y&15}',int(token<base_where[-2]),int(token<where[-2]),
                    len(diffs),int(top!=top2)])
            if args.public_row==rid:
                print('focus',rid,path.name,'group width, computed rows, rank, batch, slot, reused, producer',where,
                      'changed pairs',diffs)
        print(args.online[0].name,path.name,'over 1024 requests',dict(count),'first examples',examples[:5])

    if output: output.close()

if __name__=='__main__': main()
