"""Extract matched runs and fixed-route timings from the compute-node logs."""
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean
import sys

root = Path("obj/validation/follow3")
mode, *args = sys.argv[1:]
if mode == "fixed":
    timings = defaultdict(list)
    for layer, routing, arm, rows, n, us in re.findall(
        r"^(\d+) (\w+) (\w+) rows (\d+) experts (\d+) grouped projections ([.\d]+) us",
        Path(args[0]).read_text(), re.M
    ):
        timings[layer, routing, rows, n, arm].append(float(us))
    print("layer", "routing", "rows", "active_experts", "release_us", "pack_us", sep="\t")
    for layer, routing, rows, n, arm in timings:
        if arm == "base":
            a = timings[layer, routing, rows, n, arm]
            b = timings[layer, routing, rows, n, "pack"]
            assert len(a) == len(b) == 2
            print(layer, routing, rows, n, f"{mean(a):.3f}", f"{mean(b):.3f}", sep="\t")
elif mode == "scores":
    runs = Path("obj/validation/round-four/runs")
    print("job", "nodes", "seed", "order", "arm", "sha256", "weighted_ms", "wrong", "requests", "grading_ms", sep="\t")
    for job in args:
        for f in sorted((runs/job).glob("*.log")):
            s = f.read_text()
            complete = re.search(r"^Weighted E2E latency: ([.\d]+).*\n(?:.*\n)*?Mismatched requests: (\d+)/(\d+)",s,re.M)
            if complete is None: continue
            lat, wrong, count = complete.groups()
            grade = re.search(r"^Grading E2E latency: ([.\d]+)", s, re.M)[1]
            assert abs(float(grade) - float(lat)*(1+0.01*int(wrong))) < 2e-6
            order, seed, arm = f.stem.split("-",2)
            print(job, re.search(r" nodes=(\S+)",s)[1], seed, order, arm, s.split()[0], lat, wrong, count,
                  grade, sep="\t")
