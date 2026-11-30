"""Analyze admission overhead and the best reusable causal prefix on frozen inputs and traced waves."""
from collections import Counter, defaultdict
from pathlib import Path
import runpy

root = Path(__file__).resolve().parents[3]
validation = root/'docs/validation'
runs = root/'obj/validation'
worker = runpy.run_path(str(validation/'seed42-phases/analyze.py'))
old_reader = runpy.run_path(str(validation/'worker-profile.py'))['load']

def prefixes(prompt):
    return [tuple(prompt[:k]) for k in range(1, len(prompt))]

def reuse(candidates, prefix):
    return max([0]+[index+1 for index,p in enumerate(prefix) if p in candidates])

def survey(path, prompts):
    events, _ = worker['read_events'](path)
    w = worker['read_ms']((path/'eval.log').read_text(),'Weighted E2E latency')
    direct = Counter()
    def observe(i, p, dispatch, submit, start, done, slot, initial, parts, forwards):
        own = [f for f in forwards if f['mask'] & (1<<slot)]
        direct['admit_setup_ms'] += p*(own[0]['start']-start)
        direct['fwd_setup_ms'] += p*sum(f['layers']-f['start'] for f in own)
    phases = worker['analyze'](path,w,observe)
    batches = defaultdict(dict)
    order = []
    seen = {}
    for t,rank,n,evt,a,b,c in events:
        batch = (rank,n)
        if evt == 'seen':
            assert c==len(prompts[a])
            seen[a] = b
        elif evt in ('initial','late'):
            batches[batch].setdefault(evt,[]).append((b,a))
        elif evt.endswith('_wave'):
            order.append((t,0,batch,evt[:-5]))
        elif evt=='complete':
            batches[batch]['done'] = t
    for batch,d in batches.items():
        order.append((d['done'],1,batch,'done'))
    named = ('fifo','all_local','all_completed','in_batch_plus_fifo')
    count, row_weight = Counter(), Counter()
    histories = defaultdict(list)
    local_all = defaultdict(set)
    global_all = set()
    for _,finish,batch,wave in sorted(order):
        rank,n = batch
        d = batches[batch]
        if finish:
            for _,i in sorted(d['initial'])+sorted(d.get('late',[])):
                p = prompts[i]
                history = histories[rank]
                history.append(p)
                del history[:-64]
                entries=set(prefixes(p+[None]))
                local_all[rank].update(entries)
                global_all.update(entries)
            continue
        cache = set()
        for p in histories[rank]:
            cache.update(prefixes(p+[None]))
        wave_cache = set(cache)
        for _,i in sorted(d[wave]):
            p = prompts[i]
            path_prefixes = prefixes(p)
            for name,store in zip(named,(cache,local_all[rank],global_all,wave_cache)):
                rows = reuse(store,path_prefixes)
                count[name] += rows
                row_weight[name] += seen[i]*rows
            wave_cache.update(prefixes(p+[None]))
    return [path.name,*[round(v/phases['weight'],3) for v in direct.values()],
            *[count[k] for k in named],*[round(row_weight[k]/phases['weight'],3) for k in named]]

if __name__ == '__main__':
    print('run\tadmit_setup_ms\tforward_setup_ms\tfifo_rows\tlocal_unbounded\tglobal_completed\twithin_wave_plus_fifo\tfifo_weighted_rows\tlocal_weighted_rows\tglobal_weighted_rows\twave_weighted_rows')
    for seed,index in ((42,1),(73,2)):
        historical=runs/f'round-three/runs/100716/{index}-{seed}-trace-input'
        tokens=defaultdict(dict)
        for _,_,_,k,a,b,c in old_reader(historical):
            if k=='token':
                tokens[a][b]=c
        prompts={i:[p[j] for j in range(len(p))] for i,p in tokens.items()}
        for path in sorted((runs/'burst-prefill/traces').glob(f'*/*-{seed}-base-host')):
            print(*survey(path,prompts),sep='\t')
