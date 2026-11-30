"""Bound the availability of a same-node helper in the observed eight-GPU schedule."""
from collections import defaultdict, Counter
from pathlib import Path
import runpy

suite = Path(__file__).resolve().parents[3]
worker = runpy.run_path(str(suite/'docs/validation/seed42-phases/analyze.py'))


def measure(directory):
    events, _ = worker['read_events'](directory)
    seed=int(directory.name.split('-')[1])
    plan={int(i):int(b) for i,a,b,p in (l.split() for l in
          (suite/f'obj/validation/width24-service/seed-{seed}.txt').read_text().splitlines())}
    requests,priority,submitted={},{},{}
    batches=defaultdict(list)
    windows=defaultdict(list)
    for t,w,n,k,a,b,c in events:
        key=(w,n)
        if k=='seen': priority[a]=b
        if k in ('initial','late'):
            batches[key].append(a)
            requests[a]=(key,t)
        if k=='submit': submitted[a]=t
    for (w,n),ids in batches.items():
        windows[w].append((min(requests[i][1] for i in ids),max(submitted[i] for i in ids)))
    def idle_partner(w, start, end):
        for peer in range(4*(w//4),4*(w//4)+4):
            if peer==w: continue
            if all(b<=start or a>=end for a,b in windows[peer]):
                return True
        return False
    def idle_time(w,start,end):
        peers=[peer for peer in range(4*(w//4),4*(w//4)+4) if peer!=w]
        times={start,end}
        for peer in peers:
            for a,b in windows[peer]:
                if start<a<end: times.add(a)
                if start<b<end: times.add(b)
        ts=sorted(times)
        return sum(b-a for a,b in zip(ts,ts[1:]) if idle_partner(w,a,b))
    totals=defaultdict(Counter)
    def check(i,p,_,submit,start,done,slot,initial,parts,fs):
        (w,n),_=requests[i]
        ids=batches[w,n]
        relevant=[f for f in fs if f['mask'] & 1<<slot]
        start_batch=min(requests[j][1] for j in ids)
        end_batch=max(submitted[j] for j in ids)
        group='lull' if plan[i]<0 else 'burst'
        for cohort in ['all',group,'urgent' if p>=5 else 'ordinary']:
            agg=totals[cohort]; agg['mass']+=p
            agg['batch_idle']+=p*idle_partner(w,start_batch,start_batch+(end_batch-start_batch)/2)
            for f in relevant:
                a,b=f['start'],f['end']; ms=b-a
                agg['forward_ms']+=p*ms
                # Per-request, partners may be double-counted across competing workers.
                # A whole-step check requires a helper on one GPU for its first half.
                if idle_partner(w,a,(a+b)/2):
                    agg['eligible_forwards']+=p
                    agg['ideal_ms']+=p*ms/2
                    agg['flushes']+=p*64
                    agg['rows']+=p*f['rows']
                agg['overlap_ms']+=p*idle_time(w,a,b)
    raw=(directory/'eval.log').read_text()
    worker['analyze'](directory,worker['read_ms'](raw,'Weighted E2E latency'),check)
    for cohort,c in totals.items():
        print(directory.name,cohort,int(c['mass']),
              *(f'{c[k]/c["mass"]:.4f}' for k in ('batch_idle','forward_ms','eligible_forwards','ideal_ms','overlap_ms','rows')),sep='\t')

if __name__=='__main__':
    print('control_run\tcohort\tpriority\tbatch_partner_fraction\tforward_ms\teligible_forwards\thalf_price_ms\tpartial_idle_overlap_ms\trows_per_request')
    for path in sorted((suite/'obj/validation/burst-prefill/traces').glob('*/*base-host')):
        measure(path)
