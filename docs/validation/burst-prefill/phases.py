"""Summarize order-balanced host traces, comparing identical request IDs within each pair."""
from pathlib import Path
import sys

from analyze import prefills, read_plan, service

root = Path("obj/validation/burst-prefill/traces")
plan_root = Path("obj/validation/width24-service")
fields = ("assign", "prefill", "decode", "e2e")


def waiting_ids(directory, plan):
    batches = prefills(directory, plan)
    return set().union(*(f["waiting"] for f in batches.values() if f["selected"]))


def compare(base, candidate, seed):
    plan = read_plan(plan_root / f"seed-{seed}.txt")
    wa, wb = (waiting_ids(d, plan) for d in (base, candidate))
    cohorts = dict(all=set(plan), burst={i for i in plan if plan[i][1] >= 0},
                   waiting_in_base=wa, waiting_in_candidate=wb,
                   waiting_in_either=wa | wb, waiting_in_both=wa & wb)
    for arm, directory in (("base", base), ("candidate", candidate)):
        records = service["read_run"](directory, plan)
        for cohort, ids in cohorts.items():
            if ids:
                yield (cohort, len(ids), arm,
                       *(f"{service['weighted'](records, plan, ids, k):.5f}" for k in fields))


print("job", "pair", "seed", "cohort", "requests", "arm",
      "assignment_ms", "pure_prefill_ms", "pure_decode_ms", "weighted_e2e_ms", sep="\t")
for job in sys.argv[1:]:
    dirs = sorted(d for d in (root/job).iterdir() if d.is_dir())
    assert len(dirs) % 2 == 0
    for idx in range(0, len(dirs), 2):
        base, cand = sorted(dirs[idx:idx+2], key=lambda d: d.name.split("-", 2)[2])
        seed = base.name.split("-")[1]
        assert base.name.endswith("base-host") and cand.name.endswith("qo-host") and seed == cand.name.split("-")[1]
        for row in compare(base, cand, seed):
            print(job, idx//2+1, seed, *row, sep="\t")
