"""Attribute priority-weighted waiting to worker phases and inspect admissions in release traces."""
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
import runpy
import statistics
import sys

validation = Path(__file__).resolve().parents[1]
service = runpy.run_path(str(validation / "width24/service.py"))
root = Path("obj/validation/burst-prefill/traces")
plans = Path("obj/validation/width24-service")


def analyze(d):
    seed = d.name.split("-")[1]
    plan = {int(i):(float(t)*1000,int(b),int(p)) for i,t,b,p in (line.split()
            for line in (plans/f"seed-{seed}.txt").read_text().splitlines())}
    events, _ = service["worker"]["read_events"](d)
    records = service["read_run"](d,plan)
    weight = sum(p for _,_,p in plan.values())
    rid, first_record = next(iter(records.items()))
    offset = first_record["submit"] - first_record["e2e"] - plan[rid][0]
    # Convert the scheduled time to trace clock.
    arrival = {i:p[0]+offset for i,p in plan.items()}
    seen, assigned, submit, first, late, done, forward = {}, {}, {}, defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    active = {}
    for t,w,n,k,a,b,c in events:
        key = (w,n)
        if k == 'seen':
            seen[a] = t
        elif k in ('initial','late'):
            assigned[a] = (t,key)
            (first if k=='initial' else late)[key].append(a)
        elif k == 'submit':
            submit[a] = t
        elif k == 'complete':
            done[key].append(t)
        elif k == 'forward':
            active[key] = (t,a,b,c)
        elif k == 'layers':
            active[key] += (a,)
        elif k == 'end':
            t0,mask,fresh,width,rows = active.pop(key)
            forward[key].append((t0,t,mask,fresh,width,rows))
    # Intervals are disjoint on each logical worker; prefer the most recent start
    # at a sub-microsecond clock boundary between GPU and dispatcher.
    lanes = {w:[] for w in range(8)}
    for key, group in first.items():
        w,n = key
        start = assigned[group[0]][0]
        fs = forward[key]
        lanes[w].append((start,'setup'))
        for t0,t1,mask,fresh,width,rows in fs:
            phase = 'decode16' if fresh==0 and width==16 else 'decode_small' if fresh==0 else 'prefill' if fresh==width else 'mixed'
            lanes[w].extend([(t0,phase),(t1,'worker_gaps')])
        lanes[w].extend([(max(done[key]),'result'),(max(submit[i] for i in group+late[key]),'idle')])
    for w in lanes: lanes[w].sort()
    def integrate(w, enter, leave, wt, counts):
        xs = lanes[w]
        j = bisect_right(xs,(enter,chr(0x10ffff)))
        phase = xs[j-1][1] if j else 'idle'
        while j < len(xs) and xs[j][0] < leave:
            t, nxt = xs[j]
            counts[phase] += (t-enter)*wt
            phase,enter = nxt,t
            j += 1
        counts[phase] += (leave-enter)*wt
    unlock, total, observed, eventual = Counter(), Counter(), Counter(), Counter()
    for i,(t,key) in assigned.items():
        p = plan[i][2]
        enter=arrival[i]
        if enter > t:
            assert enter-t<.1
            enter=t
        for w in lanes:
            integrate(w,enter,t,p/8/weight,total)
            integrate(w,seen[i],t,p/8/weight,observed)
        integrate(key[0],enter,t,p/weight,eventual)
        if i in late[key]:
            label='refill'
        elif (key[0],key[1]-1) in first:
            prev=key[0],key[1]-1
            finish=max(submit[j] for j in first[prev]+late[prev])
            label='prior_batch' if enter<=finish else 'arrived_to_available'
        else:
            label='first_admission'
        unlock[label]+=p*(t-enter)/weight
    print(d.name, 'all_worker_phase_ms', dict(total), 'seen_phase_ms',dict(observed), 'assigned_worker_phase_ms',dict(eventual),'unlock_ms',dict(unlock))
    wave_times = sorted({assigned[v[0]][0] for v in first.values()})
    agg=Counter()
    small_samples = defaultdict(list)
    for key,group in first.items():
        if not late[key]:
            small_samples[len(group)].append((max(submit[i] for i in group)-assigned[group[0]][0]))
    for width in (1, 2, 4, 8, 16):
        if small_samples[width]:
            print(d.name, 'no_refill_service', width, len(small_samples[width]), round(statistics.median(small_samples[width]),2))
    for key, group in first.items():
        t = assigned[group[0]][0]
        w,n=key
        higher = [i for i in group if plan[i][2]>=5]
        low = [i for i in group if plan[i][2]<5]
        next_idx=bisect_right(wave_times,t)
        if len(group)>=8 and higher and low and next_idx<len(wave_times):
            next_t = wave_times[next_idx]
            agg['mixed_urgent_batches']+=1
            agg['urgent_weight']+=sum(plan[i][2] for i in higher)/weight
            agg['filler_wait_ms'] += sum(plan[i][2] for i in low)*(next_t-t)/weight
            agg['filler_count']+=len(low)
            agg['urgent_service_ms']+=sum(plan[i][2]*(submit[i]-t) for i in higher)/weight
            agg['urgent_age_ms']+=sum(plan[i][2]*(t-arrival[i]) for i in higher)/weight
        if len(group)<16 and len(forward[key])>=2:
            first_boundary=forward[key][0][1]
            second_boundary=forward[key][1][1]
            free=16-len(group)
            q_first=[i for i in assigned if arrival[i] <= first_boundary < assigned[i][0]]
            q_second=[i for i in assigned if arrival[i] <= second_boundary < assigned[i][0]]
            agg['earlier_refill_possible']+=bool(q_first)
            agg['second_refill_possible']+=bool(q_second)
            if q_first:
                wt=sum(sorted((plan[i][2] for i in q_first),reverse=True)[:free])/weight
                agg['earlier_ready_slots']+=min(free,len(q_first))
                agg['earlier_ready_weight_per_run']+=wt
                agg['earlier_service_gain_ceiling_ms']+=wt*(second_boundary-first_boundary)
            if late[key]:
                covered=[i for i in late[key] if arrival[i]<=first_boundary]
                agg['current_refill_ready_at_one']+=len(covered)
                agg['current_refill_count']+=len(late[key])
                agg['overlap_credit_ms']+=sum(plan[i][2]*(second_boundary-first_boundary) for i in covered)/weight
        if len(group)>=2:
            free_peers=sum(w!=key[0] and (bisect_right(xs,(t,chr(0x10ffff)))==0 or xs[bisect_right(xs,(t,chr(0x10ffff)))-1][1]=='idle') for w,xs in lanes.items())
            if free_peers:
                agg['sibling_idle_cases']+=1
                agg['sibling_idle_weight']+=sum(plan[i][2] for i in group)/weight
                agg['sibling_idle_rows']+=len(group)
        if late[key]:
            late_t=assigned[late[key][0]][0]
            agg['refilled_batches']+=1
            agg['refill_weight']+=sum(plan[i][2] for i in late[key])/weight
            agg['incumbent_weight']+=sum(plan[i][2] for i in group)/weight
            agg['refill_urgent_incumbent_weight']+=sum(plan[i][2] for i in higher)/weight
            agg['refill_urgent_new_weight']+=sum(plan[i][2] for i in late[key] if plan[i][2]>=5)/weight
            for t0,t1,mask,fresh,width,rows in forward[key]:
                if fresh and fresh < width:
                    agg['incumbent_mixed_ms']+=sum(plan[i][2]*(t1-t0)/weight for i in group)
            next_idx=bisect_right(wave_times,late_t)
            if next_idx<len(wave_times):
                agg['late_next_init_ms']+=sum(plan[i][2] for i in late[key])*(wave_times[next_idx]-late_t)/weight
    print(d.name, 'admissions', dict(agg))


if __name__ == "__main__":
    directories = [Path(d) for d in sys.argv[1:]] or sorted(root.glob("*/*-base-host"))
    for d in directories:
        analyze(d)
