"""Compute paired score differences, weighting each seed equally across complete pairs."""
import argparse
import csv
from collections import defaultdict
from statistics import mean

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("ledger")
p.add_argument("control")
p.add_argument("candidate")
p.add_argument("--balanced", action="store_true", help="Require five seeds, both orders, stable binaries and zero mismatches")
p.add_argument("--first-per-order", action="store_true",
               help="Use the earliest complete adjacent pair for each seed and order")
args = p.parse_args()
runs = defaultdict(list)
with open(args.ledger) as f:
    for r in csv.DictReader(f, delimiter="\t"):
        runs[r["job"], r["seed"]].append(r)
seeds, orders = defaultdict(list), defaultdict(list)
signatures, seed_orders = defaultdict(set), defaultdict(list)
count = bad = 0
print("job\tseed\torder\tcontrol_ms\tcandidate_ms\tdelta_ms")
for (job, seed), group in sorted(runs.items(), key=lambda entry: int(entry[0][0])):
    for r in group:
        if r["build"] != args.control:
            continue
        candidates = [s for s in group if s["build"] == args.candidate and abs(int(r["order"])-int(s["order"])) == 1]
        for s in candidates:
            assert s["nodes"] == r["nodes"] and s["requests"] == r["requests"] == "1024"
            a, b = float(r["grading_ms"]), float(s["grading_ms"])
            order = "AB" if int(r["order"]) < int(s["order"]) else "BA"
            if args.first_per_order and order in seed_orders[seed]:
                continue
            signatures[args.control].add(r["sha256"])
            signatures[args.candidate].add(s["sha256"])
            seed_orders[seed].append(order)
            count += 1
            bad += int(r["mismatches"]) + int(s["mismatches"])
            seeds[seed].append((a,b))
            orders[order].append(b-a)
            print(job,seed,order,f"{a:.4f}",f"{b:.4f}",f"{b-a:+.4f}",sep="\t")
if args.balanced:
    assert set(seeds) == {"42", "73", "1352393831", "1491460648", "1834304344"}
    assert all(sorted(orders) == ["AB","BA"] for orders in seed_orders.values())
    assert all(len(hashes) == 1 for hashes in signatures.values()) and bad == 0
if seeds:
    means = [(k, mean(a for a,b in v), mean(b for a,b in v)) for k,v in seeds.items()]
    a, b = mean(v[1] for v in means), mean(v[2] for v in means)
    for seed, x, y in means:
        print(f"seed={seed} control={x:.3f} candidate={y:.3f} delta={y-x:+.3f}")
    deltas = sorted(y-x for _,x,y in means)
    omit = f"{mean(deltas[1:]):+.3f}" if len(deltas)>1 else "n/a"
    print(f"seeds={len(seeds)} pairs={count} mismatches_both={bad} control={a:.3f} candidate={b:.3f} "
          f"delta={b-a:+.3f} omit_best={omit} order=" + ",".join(f"{k}/{mean(v):+.3f}" for k,v in orders.items()))
