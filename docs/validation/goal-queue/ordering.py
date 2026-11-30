"""Replay arrived requests at observed batch opportunities. Keep opportunity times fixed."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import runpy

validation = Path(__file__).resolve().parents[1]
service = runpy.run_path(str(validation/"width24/service.py"))


def profile(d):
    events,_ = service["worker"]["read_events"](d)
    visible, priority, length, finished, admissions = {}, {}, {}, {}, defaultdict(list)
    actual_rows, spans, begins, initial = {}, {}, {}, {}
    for t,w,n,kind,a,b,c in events:
        if kind == "seen":
            visible[a],priority[a],length[a] = t,b,c
        if kind in ("initial","late"):
            admissions[t,w,n,kind].append((b,a))
        if kind == "submit":
            finished[a] = t
        if kind == "forward" and b==c:
            begins[w,n] = t
            initial[w,n] = c
        if kind == "layers" and (w,n) not in spans:
            actual_rows[w,n] = a
        if kind == "end" and (w,n) not in spans:
            spans[w,n] = t-begins[w,n]
    # Robust within-width slope for the raw impact of token length on pure prefill.
    full = [(actual_rows[k], v) for k,v in spans.items() if initial[k]==16]
    slopes = [(y-b)/(x-a) for i,(x,y) in enumerate(full) for a,b in full[:i] if abs(x-a)>=35]
    slope = median(slopes)
    chronological = sorted(visible, key=lambda i:(visible[i], i))
    for mode in ("release","ratio","ordinary_shortest"):
        ready = []
        k=0
        weight=sum(priority.values())
        assign_diff, submit_diff, rowcost = 0., 0., 0.
        changed = 0
        for (t,w,n,kind), entries in sorted(admissions.items()):
            while k<len(chronological) and visible[chronological[k]]<=t:
                ready.append(chronological[k])
                k+=1
            def order(i):
                p = priority[i]
                if mode=="release" or p>=5: return (0 if p>=5 else 1,-p,length[i],visible[i],i)
                rank = -p/(8+length[i]) if mode=="ratio" else length[i]
                return (1,rank,length[i],visible[i],i)
            ready.sort(key=order)
            ids=[a for _,a in sorted(entries)]
            picked=ready[:len(ids)]
            del ready[:len(ids)]
            assert len(picked)==len(ids)
            if mode=="release":
                assert ids==picked
            changed += len(set(ids)-set(picked))
            own = [finished[i]-t for i in ids]
            duration=median(own)
            shift=sum(priority[i] for i in picked)-sum(priority[i] for i in ids)
            assign_diff += t*shift/weight
            submit_diff += (t+duration)*shift/weight
            if kind=="initial":
                rowcost += slope*sum(priority[i] for i in picked)*(sum(length[i] for i in picked)-sum(length[i] for i in ids))/weight
        print(d.name,mode,"changed",changed,"ms_per_row",round(slope,4),"assign",round(assign_diff,3),
              "submit",round(submit_diff,3),"rowcost",round(rowcost,3),"predicted",round(submit_diff+rowcost,3))


if __name__=="__main__":
    for d in sorted(Path("obj/validation/burst-prefill/traces").glob("*/*-base-host")):
        profile(d)
