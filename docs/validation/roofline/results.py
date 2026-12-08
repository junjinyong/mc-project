"""Export per-arm paired E2E summaries or unprofiled fixed-operator ABBA means."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=("scores", "fixed"))
parser.add_argument("paths", type=Path, nargs="+")
parser.add_argument("--control", default="five-three", help="scorer label for the paired control")
args = parser.parse_args()
out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
if args.mode == "scores":
    pairs = defaultdict(list)
    for path in args.paths:
        jobs = defaultdict(dict)
        with path.open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                assert int(row["requests"]) == 1024
                jobs[row["job"]][row["arm"]] = row
        for arms in jobs.values():
            base = arms.pop(args.control, None)
            if base is None:
                continue
            for arm, trial in arms.items():
                assert (base["nodes"], base["seed"]) == (trial["nodes"], trial["seed"])
                flip = [42,73,1352393831,1491460648,1834304344].index(int(trial["seed"]))%2
                order = int(trial["order"]) < int(base["order"])
                pairs[arm].append((base, trial, 1+int(order ^ flip)))
    out.writerow("candidate group pairs base_ms trial_ms weighted_delta_ms grading_delta_ms median_grading_delta_ms wins base_wrong trial_wrong".split())
    for arm, obs in sorted(pairs.items()):
        for group in ["all"] + ([1,2] if len(obs) >= 5 else []):
            subset = [o for o in obs if group == "all" or o[2] == group]
            if not subset:
                continue
            a, b, _ = zip(*subset)
            def avg(rows, key):
                return mean(float(r[key]) for r in rows)
            diffs = [float(y["grading_ms"])-float(x["grading_ms"]) for x,y in zip(a,b)]
            out.writerow((arm,group,len(subset),*(f"{v:.4f}" for v in (
                avg(a,"weighted_ms"),avg(b,"weighted_ms"),avg(b,"weighted_ms")-avg(a,"weighted_ms"),
                mean(diffs), median(diffs))),sum(v<0 for v in diffs),*(sum(int(r["wrong"]) for r in side) for side in (a,b))))
else:
    out.writerow("job arm operator base_us candidate_us change_us base_observations candidate_observations".split())
    for folder in args.paths:
        for base in sorted(folder.glob("*-base.tsv")):
            arm = base.name.removesuffix("-base.tsv")
            candidate = folder/f"{arm}-{arm}.tsv"
            groups = defaultdict(lambda: [[],[]])
            for i, path in enumerate((base,candidate)):
                for line in path.read_text().splitlines():
                    row = line.split()
                    if arm in ("gate","down","metadata","rowpack"):
                        groups["expert chain"][i].append(float(row[-2]))
                    elif arm == "prefill":
                        if int(row[2]) >= 227:
                            groups["wide "+row[0]][i].append(float(row[3]))
                    elif row[0] == "16" and row[1] == ("qkv" if arm == "qkv" else "o"):
                        groups[row[1]][i].append(float(row[2]))
            for op,(a,b) in groups.items():
                out.writerow((folder.name.split("-")[0],arm,op,round(mean(a),3),round(mean(b),3),
                              round(mean(b)-mean(a),3),len(a),len(b)))
