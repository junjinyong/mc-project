"""Join measured kernel times to active expert IDs and their actual encoded byte counts."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import runpy
import struct

record = struct.Struct("<515H")

def samples(root):
    reference = "0/1024" if root.name.endswith("-online") else "0/192"
    assert "Mismatched requests: "+reference in (root/"evaluator.log").read_text()
    sizes = defaultdict(list)
    for line in (root / "weights.tsv").read_text().splitlines():
        layer, expert, size = map(int, line.split())
        sizes[layer, expert].append(size)
    assert len(sizes) == 32*16 and all(len(v) == 3 for v in sizes.values())
    rank_file, = root.glob("rank-*.bin")
    raw = rank_file.read_bytes()
    for n in map(int, (root / "marked.tsv").read_text().split()):
        frame = raw[n*record.size:(n+1)*record.size]
        width, rows, fresh, *routes = record.unpack(frame)
        assert (width, rows, fresh) == (16,16,0)
        gate, down = [], []
        for layer in range(32):
            counts = routes[layer*16:(layer+1)*16]
            assert sum(counts) == 32 and max(counts) <= 16
            selected = [sizes[layer, e] for e, count in enumerate(counts) if count]
            gate.append(sum(g+u for g,u,d in selected))
            down.append(sum(d for g,u,d in selected))
        yield n, hashlib.sha256(frame).hexdigest()[:16], gate, down

def read_table(path, delimiter):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter=delimiter))

def export_timings(root, writer):
    scores = read_table(root/"graph.tsv", "\t")
    captures = list(samples(root))
    assert len(captures) == len(scores) == 3
    for (n, fingerprint, gate, down), r in zip(captures, scores):
        other = sum(float(r[n]) for n in ("route", "tiles", "expert_pack", "activate", "combine"))
        writer.writerow([root.name,n,fingerprint,sum(gate),sum(down),r["gate_up"],r["down"],f"{other:.6f}",r["graph"]])

def export_counters(root, writer):
    n, fingerprint, gate, down = next(samples(root))
    counters = read_table(root/"counters.csv", ",")[1:]  # first CSV record holds units
    assert len(counters) == 64
    for layer in range(32):
        for pos, (kind, payload) in enumerate((("gate_up",gate[layer]),("down",down[layer]))):
            r = counters[2*layer+pos]
            assert f"native_expert<{1-pos}, 1>" in r["Kernel Name"]
            writer.writerow([layer,kind,payload,int(r["dram__bytes_read.sum"]),int(r["dram__bytes_write.sum"]),
                             int(r["gpu__time_duration.sum"]),r["dram__throughput.avg.pct_of_peak_sustained_elapsed"]])

def export_exposure(root, writer):
    api = runpy.run_path(str(Path(__file__).resolve().parents[1]/"seed42-phases/analyze.py"))
    log = (root/"eval.log").read_text()
    assert "Mismatched requests: 0/1024" in log
    counts = defaultdict(float)
    weight = 0
    def request(rid, priority, dispatch, submit, start, done, slot, initial, parts, forwards):
        nonlocal weight
        weight += priority
        for f in forwards:
            if f["phase"] == "decode" and (f["mask"] & (1 << slot)):
                counts[f["width"]] += priority
    api["analyze"](root,api["read_ms"](log,"Weighted E2E latency"),request)
    for width, weighted_steps in sorted(counts.items()):
        writer.writerow([root.name,width,weight,int(weighted_steps),f"{weighted_steps/weight:.6f}"])

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output",type=Path)
parser.add_argument("--systems",nargs="+",type=Path,required=True)
parser.add_argument("--compute",type=Path,required=True)
parser.add_argument("--exposure",nargs="+",type=Path,required=True)
args = parser.parse_args()
tables = [
    ("timings", ["capture","forward","route_hash","gate_weight_B","down_weight_B","gate_ms","down_ms","route_and_aux_ms","graph_ms"], export_timings, args.systems),
    ("dram", ["layer","projection","weight_B","dram_read_B","dram_write_B","duration_ns","dram_pct"], export_counters, [args.compute]),
    ("exposure", ["trace","width","total_priority","priority_times_steps","weighted_steps_per_request"], export_exposure, args.exposure),
]
for name,header,export,roots in tables:
    with (args.output/(name+".tsv")).open("w") as out:
        writer=csv.writer(out,delimiter="\t",lineterminator="\n")
        writer.writerow(header)
        for root in roots:
            export(root,writer)
