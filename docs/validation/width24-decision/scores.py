"""Export completed evaluator runs for selected allocations in their execution order."""
import re
import sys
from pathlib import Path

print("job\tnodes\tseed\torder\tbuild\tsha256\tweighted_ms\tgrading_ms\tmismatches\trequests\twide_batches")
for job in sys.argv[1:]:
    for path in sorted((Path("obj/validation/round-four/runs") / job).glob("*.log")):
        order,seed,build = path.stem.split("-",2)
        log = path.read_text()
        if "Mismatched requests:" not in log:
            continue
        metric = re.search(r"^Weighted E2E latency: ([\d.]+)",log,re.M)[1]
        grading = re.search(r"^Grading E2E latency: ([\d.]+)",log,re.M)[1]
        count = re.search(r"^Mismatched requests: (\d+)/(\d+)",log,re.M)
        batches = re.search(r"Backlog batches of 24: (\d+)",log)
        nodes = re.search(r"nodes=(\S+)",log)[1]
        print(job,nodes,seed,order,build,log.split()[0],metric,grading,*count.groups(),
              batches[1] if batches else 0, sep="\t")
