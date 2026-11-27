"""Pair priority-weighted phases for the same requests across two worker policies."""
import argparse
import csv
import runpy
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "seed42-phases/analyze.py"
worker = runpy.run_path(str(source))
phases = ("assign", "prefill", "peer", "mixed", "decode", "other", "e2e")


def read_run(directory, plan):
    log = (directory / "eval.log").read_text()
    assert "Mismatched requests: 0/1024" in log
    score = worker["read_ms"](log, "Weighted E2E latency")
    elapsed = worker["read_ms"](log, "Elapsed time") * 1000
    records = {}

    def observe(rid, priority, dispatch, submit, start, done, slot, initial, parts, forwards):
        assert priority == plan[rid][2]
        peer = sum(f["end"] - f["start"] for f in forwards
                   if f["phase"] == "prefill" and not (f["mask"] & (1 << slot))
                   and start <= f["start"] and f["end"] <= done)
        gap = parts["in_worker_gaps"] - peer
        assert gap >= -1e-6
        records[rid] = dict(dispatch=dispatch, submit=submit, slot=slot, initial=initial,
                            prefill=parts["prefill"], peer=peer, mixed=parts["mixed"],
                            decode=parts["decode"], other=gap + parts["handoff"] + parts["result"])

    worker["analyze"](directory, score, observe)
    offset = elapsed - max(r["submit"] for r in records.values())
    for rid, r in records.items():
        arrival = plan[rid][0]
        r["assign"] = r["dispatch"] + offset - arrival
        r["e2e"] = r["submit"] + offset - arrival
        assert abs(r["e2e"] - sum(r[k] for k in phases[:-1])) < 1e-5
    assert abs(weighted(records, plan, records, "e2e") - score) < .05
    return records


def weighted(records, plan, ids, key):
    return sum(plan[i][2] * records[i][key] for i in ids) / sum(plan[i][2] for i in ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Offline arrival labels for this seed")
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = {int(i): (float(a) * 1000, int(b), int(p)) for i, a, b, p in
            (line.split() for line in args.plan.read_text().splitlines())}
    a, b = (read_run(directory, plan) for directory in (args.control, args.candidate))
    assert a.keys() == b.keys() == plan.keys()
    seed = args.control.name.split("-", 2)[1]
    if seed != args.candidate.name.split("-", 2)[1] or not seed.isdigit():
        raise ValueError("control and candidate must have the same seed")
    with args.output.open("w") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(["cohort", "requests", "priority_sum", "arm", *phases])
        groups = dict(all=list(plan), burst=[i for i in plan if plan[i][1] >= 0],
                      background=[i for i in plan if plan[i][1] < 0],
                      wide=[i for i in plan if b[i]["initial"] == 24],
                      first16=[i for i in plan if b[i]["initial"] == 24 and b[i]["slot"] < 16],
                      last8=[i for i in plan if b[i]["initial"] == 24 and b[i]["slot"] >= 16],
                      ordinary=[i for i in plan if b[i]["initial"] != 24])
        for cohort, ids in groups.items():
            if ids:
                for arm, rows in (("control", a), ("candidate", b)):
                    writer.writerow([cohort, len(ids), sum(plan[i][2] for i in ids), arm,
                                     *(f"{weighted(rows, plan, ids, k):.5f}" for k in phases)])


if __name__ == "__main__":
    main()
