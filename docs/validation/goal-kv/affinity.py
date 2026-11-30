"""Freeze admission times and wave sizes; assign only already-seen requests by priority and FIFO prefix."""
from collections import defaultdict, deque
from pathlib import Path
import runpy

from discover import prefixes, reuse, runs, worker, old_reader


def replay(path,seed,prompts,mode):
    events,_=worker['read_events'](path)
    fields={}
    seen_order=[]
    waves=defaultdict(list)
    for t,w,n,kind,i,b,c in events:
        if kind=='seen':
            fields[i]=(t,b,c)
            seen_order.append((t,i))
        elif kind in ('initial','late'):
            waves[t,w,n,kind].append((b,i))
    hist=[deque(maxlen=64) for _ in range(8)]
    previous=[0]*8
    active=[[] for _ in range(8)]
    saved=0
    ready=[]
    s=0
    wave_w, wait_sum, total_w, changed, maxscan=0,0,0,0,0
    for (t,w,n,kind),original in sorted(waves.items()):
        while s<len(seen_order) and seen_order[s][0]<=t:
            ready.append(seen_order[s][1]); s+=1
        if previous[w]!=n:
            hist[w].extend(active[w]);active[w]=[];previous[w]=n
        old=set()
        for i in hist[w]:
            old.update(prefixes(prompts[i]+[None]))
        scores={i:reuse(old,prefixes(prompts[i])) for i in ready}
        def key(i):
            tick,pri,raw=fields[i]
            if mode=='base':
                return (-pri,raw,tick,i)
            return (-pri,raw-scores[i],raw,tick,i)
        expected=[i for _,i in sorted(original)]
        if mode=='exact':
            chosen=expected
        else:
            chosen=sorted(ready,key=key)[:len(original)]
        changed+=len(set(chosen)-set(expected))
        maxscan=max(maxscan,len(ready))
        nrows=sum(len(prompts[i])-scores[i] for i in chosen)
        mass=sum(fields[i][1] for i in chosen)
        wave_w+=mass*nrows; total_w+=mass
        wait_sum+=sum(fields[i][1]*(t-fields[i][0]) for i in chosen)
        for i in chosen:
            ready.remove(i)
            saved+=scores[i]
        active[w].extend(chosen)
    assert not ready and s==1024
    return saved,wave_w/total_w,wait_sum/total_w,changed,maxscan

if __name__=='__main__':
    print('seed\tmode\ttrace\trows_saved\tweighted_wave_computed_rows\tweighted_ready_ms\tids_changed\tmax_pending')
    for seed,index in ((42,1),(73,2)):
        tokens=defaultdict(dict)
        for _,_,_,k,a,b,c in old_reader(runs/f'round-three/runs/100716/{index}-{seed}-trace-input'):
            if k=='token': tokens[a][b]=c
        prompts={i:[p[j] for j in range(len(p))] for i,p in tokens.items()}
        for path in sorted((runs/'burst-prefill/traces').glob(f'*/*-{seed}-base-host')):
            for mode in ('exact','base','affinity'):
                print(seed,mode,path.name,*[round(x,3) if isinstance(x,float) else x for x in replay(path,seed,prompts,mode)],sep='\t')
