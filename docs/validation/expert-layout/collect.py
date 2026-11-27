"""Extract fixed-shape counters and uninstrumented scorer rows from complete evaluator logs."""
import csv
from pathlib import Path
import re

root = Path("obj/validation")
dest = Path(__file__).resolve().parent
with (dest/"counters.tsv").open("w") as file:
    w = csv.writer(file, delimiter="\t", lineterminator="\n")
    keys = ["gpu__time_duration.sum","dram__bytes_read.sum","dram__bytes_write.sum",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed","smsp__inst_executed.sum"]
    w.writerow(["job","case","kernel",*keys])
    for p in sorted((root/"expert-layout").glob("[0-9]*/*.csv")):
        if p.stem=="baseaux":
            continue
        with p.open() as f:
            records = [r for r in csv.DictReader(f) if r["ID"].isdigit()]
        assert len(records)==2
        for name,row in zip(("gate_up","down"), records):
            w.writerow([p.parent.name,p.stem,name,*[row[k] for k in keys]])
with (dest/"scores.tsv").open("w") as file:
    w = csv.writer(file, delimiter="\t", lineterminator="\n")
    w.writerow(["job","order","seed","build","nodes","weighted_ms","grading_ms","mismatches","sha256"])
    for marker in sorted((root/"expert-layout").glob("ab-*.log")):
        job = marker.stem.split("-")[1]
        for p in sorted((root/"round-four/runs"/job).glob("*.log")):
            text = p.read_text()
            match = re.search(r"^Mismatched requests: (\d+)/1024$",text,re.M)
            if not match:
                continue
            assert "Validation: PASSED!" in text and "Warm-up: OFF" in text
            order,seed,build=p.stem.split("-",2)
            nodes=re.search(r" nodes=(\S+)",text)[1]
            times=[re.search(r"^"+k+r" E2E latency: ([\d.]+)",text,re.M)[1] for k in ("Weighted","Grading")]
            w.writerow([job,order,seed,build,nodes,*times,match[1],text.split()[0]])
