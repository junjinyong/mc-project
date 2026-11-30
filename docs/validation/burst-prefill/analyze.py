"""Join the online ready queue, prefix-restored row counts and Nsight kernel launches."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import runpy
import sqlite3

validation = Path(__file__).resolve().parents[1]
service = runpy.run_path(str(validation / "width24/service.py"))
read_events = service["worker"]["read_events"]


def read_plan(path):
    return {int(i): (float(a)*1000, int(b), int(p)) for i, a, b, p in
            (line.split() for line in path.read_text().splitlines())}


def prefills(directory, plan):
    events, _ = read_events(directory)
    seen, assigned, lengths = {}, {}, {}
    groups, result = defaultdict(list), {}
    for t, w, n, kind, a, b, c in events:
        batch = (w, n)
        if kind == "seen":
            seen[a], lengths[a] = t, c
        elif kind in ("initial", "late"):
            assigned[a] = t
            if kind == "initial":
                groups[batch].append(a)
        elif kind == "forward" and b == c:
            assert batch not in result
            result[batch] = dict(start=t, width=c)
        elif kind == "layers" and batch in result and "end" not in result[batch]:
            result[batch]["rows"] = a
        elif kind == "end" and batch in result and "end" not in result[batch]:
            result[batch]["end"] = t
    assert seen.keys() == assigned.keys() == plan.keys()
    for batch, f in result.items():
        ids = groups[batch]
        assert len(ids) == f["width"]
        dispatch = max(assigned[i] for i in ids)
        waiting = {i for i in seen if seen[i] <= dispatch < assigned[i]}
        assert 0 < f["rows"] <= sum(lengths[i] for i in ids)
        f.update(raw=sum(lengths[i] for i in ids), waiting=waiting,
                 duration=f["end"]-f["start"], burst=sum(plan[i][1]>=0 for i in ids))
        f["selected"] = bool(waiting) and 2*f["burst"] >= len(ids)
    return result


def kernels(db, batch):
    sql = """select short.value, sig.value, (k.end-k.start)/1.e6, k.registersPerThread from NVTX_EVENTS v
             join CUPTI_ACTIVITY_KIND_RUNTIME r on r.start between v.start and v.end
             and r.globalTid=v.globalTid
             join CUPTI_ACTIVITY_KIND_KERNEL k on k.correlationId=r.correlationId
             join StringIds short on short.id=k.shortName join StringIds sig on sig.id=k.demangledName
             where v.text=?"""
    totals = Counter()
    registers = set()
    for name, signature, ms, regs in db.execute(sql, (f"prefill/{batch}",)):
        if name == "native_expert":
            name = "gate_up" if "native_expert<(bool)1," in signature else "down"
        if name == "prefill_qo_projection":
            registers.add(regs)
        totals[name] += ms
    return totals, registers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("plan", type=Path)
    args = ap.parse_args()
    plan = read_plan(args.plan)
    batches = prefills(args.directory, plan)
    with sqlite3.connect(args.directory/"prefills.sqlite") as db:
        total = Counter()
        print("worker\tbatch\trequests\tburst_ids\tpending\tprompt_rows\tcomputed_rows\twall_ms\tkernel_ms\tqo_regs_per_thread\tselected")
        for (w,n), f in sorted(batches.items()):
            if w != 1:
                continue
            times, registers = kernels(db,n)
            print(w,n,f["width"],f["burst"],len(f["waiting"]),f["raw"],f["rows"],
                  round(f["duration"],3),round(sum(times.values()),3),",".join(map(str, sorted(registers))),int(f["selected"]),sep="\t")
            if f["selected"]:
                total.update(times)
        print("kernel\ttotal_ms")
        for name, ms in total.most_common():
            print(name,round(ms,4),sep="\t")


if __name__ == "__main__":
    main()
