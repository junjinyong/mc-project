"""Analyze rank-0 submission and same-rank phase durations from round-three traces."""
import argparse
import collections
import statistics
import re
from pathlib import Path

def measure(directory):
    raw=directory.with_suffix(".log").read_text()
    assert "Mismatched requests: 0/1024" in raw
    metric=float(re.search(r"Weighted E2E latency: ([\d.]+)",raw)[1])
    req=collections.defaultdict(dict)
    batch=collections.defaultdict(lambda: {"members": [], "joins": [], "phases":collections.Counter()})
    restored=0
    request_steps=0
    for file in sorted(directory.glob("rank-*.tsv")):
        starts={}
        for line in file.read_text().splitlines():
            tick,w,b,kind,a,c,d=line.split()
            t=int(tick)*1e-6
            key=(int(w),int(b))
            a,c,d=map(int,(a,c,d))
            if kind=="release":
                assert "visible" not in req[a]
                req[a].update(priority=c,visible=t,length=d)
            if kind=="submit":
                assert "submit" not in req[a]
                req[a]["submit"]=t
            if kind in ("original","join"):
                assert "assigned" not in req[a]
                req[a].update(batch=key,assigned=t,late=kind=="join")
                batch[key]["members"].append(a)
                if kind=="join": batch[key]["joins"].append(a)
            if kind=="begin":
                starts[key,a]=t
                request_steps+=c
            if kind=="end": batch[key]["phases"][a]+=t-starts[key,a]
            if kind=="reuse": restored+=c
    assert len(req)==1024 and all({"submit","assigned","priority","visible"}<=r.keys() for r in req.values())
    weight=sum(r["priority"] for r in req.values())
    def avg(f): return sum(r["priority"]*f(r) for r in req.values())/weight
    service=avg(lambda r:r["submit"]-r["assigned"])
    prefill=avg(lambda r:0 if r["late"] else batch[r["batch"]]["phases"][0])
    # The unknown start-time offset is common to every ID. At a fixed seed the
    # weighted mean scheduled arrival is identical between the two runs.
    origin=avg(lambda r:r["submit"])-metric
    for r in req.values(): r["finish"]=r["submit"]-origin
    print(directory, "E2E",metric,"before assignment",round(metric-service,3),
          "service",round(service,3),"initial prefill",round(prefill,3),"restored",restored)
    if request_steps == 8*len(req):
        def forward_ms(r):
            first = 2 if r["late"] else 0
            return sum(batch[r["batch"]]["phases"][step] for step in range(first,first+8))
        forward = avg(forward_ms)
        print("weighted forward wall ms",round(forward,3),"remaining assigned ms",round(service-forward,3))
    for admitted in (False, True):
        groups = [g for g in batch.values() if bool(g["joins"]) == admitted and 2 in g["phases"]]
        if not groups: continue
        weights = [sum(req[i]["priority"] for i in g["members"] if not req[i]["late"]) for g in groups]
        phase = [sum(w*g["phases"][step] for g,w in zip(groups,weights))/sum(weights) for step in (1,2)]
        print("joined at step 2",admitted,"batches",len(groups),"incumbent-weighted step1/step2 ms",
              *(round(x,3) for x in phase))
    span=max(r["submit"] for r in req.values())-min(r["visible"] for r in req.values())
    for lane in [0,"peers"]:
        groups=[g for key,g in batch.items() if (key[0]==0 if lane==0 else key[0]>0)]
        busy=sum(max(req[i]["submit"] for i in g["members"])-min(req[i]["assigned"] for i in g["members"])
                 for g in groups)
        members=[req[i] for g in groups for i in g["members"]]
        service_ms = sum(r["priority"]*(r["submit"]-r["assigned"]) for r in members)/sum(r["priority"] for r in members)
        print("worker",lane,"requests",len(members),"urgent",sum(r["priority"]>=5 for r in members),
              "mean batch",round(len(members)/len(groups),2),
              "fraction assigned",round(busy/span/(1 if lane==0 else 7),3),"service ms",round(service_ms,3))
    for category in ("1", "2", "urgent"):
        members = [r for r in req.values() if (r["priority"]>=5 if category=="urgent" else r["priority"]==int(category))]
        weights = sum(r["priority"] for r in members)
        waiting = sum(r["priority"]*(r["assigned"]-r["visible"]) for r in members)/weights
        print("priority",category,"requests",len(members),"visible-to-assigned ms",round(waiting,3))
    return req,batch

def compare(base,candidate,batches):
    joined={r for r,i in candidate.items() if i["late"]}
    incumbents={r for b in batches.values() if b["joins"] for r in b["members"] if r not in joined}
    for name,ids in [("new",joined),("incumbents",incumbents),("other",base.keys()-joined-incumbents),
                     ("urgent",{i for i,r in base.items() if r["priority"]>=5}),("all",base.keys())]:
        if not ids: continue
        weight=sum(base[i]["priority"] for i in ids)
        delta=sum(base[i]["priority"]*(base[i]["finish"]-candidate[i]["finish"]) for i in ids)/weight
        service=sum(base[i]["priority"]*((base[i]["submit"]-base[i]["assigned"])-
                    (candidate[i]["submit"]-candidate[i]["assigned"])) for i in ids)/weight
        print(name,"requests",len(ids),"weighted latency saved",round(delta,3),"service saved",round(service,3))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories",nargs="+",type=Path)
    parser.add_argument("--compare",action="store_true")
    args=parser.parse_args()
    results=[measure(d) for d in args.directories]
    if args.compare:
        assert len(results)==2
        compare(results[0][0],results[1][0],results[1][1])
