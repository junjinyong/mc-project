"""Join route counts and Nsight counters, or summarize an eight-rank route survey."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


LAYERS, EXPERTS, TILE_ROWS = 32, 16, 16
WEIGHT_BYTES = 2 * 448 * 4096 * 2  # Gate and up, both FP16
INPUT_BYTES = TILE_ROWS * 4096 * 2 * 2  # High and residual FP16 activations


def validate(directory, log, requests):
    text = (directory / log).read_text()
    if "Validation: PASSED!" not in text or f"Mismatched requests: 0/{requests}\n" not in text:
        raise ValueError(f"incomplete or failed validation in {directory / log}")


def route_groups(path):
    groups = defaultdict(dict)
    if path.is_file():
        data = path.read_text()
    else:
        with gzip.open(str(path) + ".gz", "rt") as stream:
            data = stream.read()
    for line in data.splitlines():
        batch, full, step, rows, layer, *counts, tiles = map(int, line.split())
        assert len(counts) == EXPERTS and sum(counts) == 2 * rows
        assert 0 < rows <= TILE_ROWS and all(0 <= n <= rows for n in counts)
        assert tiles == sum((n + TILE_ROWS - 1) // TILE_ROWS for n in counts)
        group = groups[batch, full, step, rows]
        assert layer not in group
        group[layer] = (sum(n > 0 for n in counts), tiles)
    assert groups and all(set(g) == set(range(LAYERS)) for g in groups.values())
    return groups


def sample(directory):
    validate(directory, "evaluator.log", 128)
    seed, full, step = map(int, directory.name.split("-"))
    ((key, group),) = route_groups(directory / "rank-0.tsv").items()
    assert key[1:] == (full, step, 16)
    with (directory / "counters.csv").open() as f:
        units, *kernels = csv.DictReader(f)
    assert (units["dram__bytes_read.sum"], units["dram__bytes_write.sum"],
            units["gpu__time_duration.sum"]) == ("byte", "byte", "ns")
    assert [int(k["ID"]) for k in kernels] == list(range(LAYERS))
    assert (directory / "evaluator.log").read_text().count(" - 1 pass\n") == LAYERS
    for layer, k in enumerate(kernels):
        assert "tensor_core_projection" in k["Kernel Name"] and "<1>" in k["Kernel Name"]
        active, tiles = group[layer]
        yield dict(seed=seed, full_batch=full, step=step, layer=layer, active=active, tiles=tiles,
                   weight_B=active*WEIGHT_BYTES, packed_input_B=tiles*INPUT_BYTES,
                   read_B=int(k["dram__bytes_read.sum"]), write_B=int(k["dram__bytes_write.sum"]),
                   time_ns=int(k["gpu__time_duration.sum"]),
                   dram_pct=float(k["dram__throughput.avg.pct_of_peak_sustained_elapsed"]))


def describe(rows):
    def total(key):
        return sum(r[key] for r in rows)
    read, weight = total("read_B"), total("weight_B")
    ratios = [r["read_B"]/r["weight_B"] for r in rows]
    active = [r["active"] for r in rows]
    print(f"N={len(rows)} active={min(active)}..{max(active)} mean={mean(active):.2f} "
          f"R/W={read/weight:.5f} range={min(ratios):.5f}..{max(ratios):.5f} "
          f"excess/read={(read-weight)/read:.2%} R/(W+X)={read/(weight+total('packed_input_B')):.5f} "
          f"DRAM%={min(r['dram_pct'] for r in rows):.2f}..{max(r['dram_pct'] for r in rows):.2f} "
          f"read+write={(read+total('write_B'))/total('time_ns'):.1f} GB/s "
          f"W={weight/1e6:.3f} R={read/1e6:.3f} write={total('write_B')/1e6:.3f} MB")


def survey(directory):
    for log in ["control.log", "evaluator.log"]:
        validate(directory, log, 1024)
    hist = defaultdict(Counter)
    for rank in range(8):
        for (*_, rows), layers in route_groups(directory / f"rank-{rank}.tsv").items():
            hist[rows].update(active for active, _ in layers.values())
    print("rows  forwards  mean_active  active_range  MiB_weights_per_token_per_layer")
    for rows, counts in sorted(hist.items()):
        active = sum(a*n for a, n in counts.items()) / counts.total()
        print(f"{rows:4} {counts.total()//LAYERS:9} {active:12.2f}   {min(counts)}..{max(counts)}"
              f"       {active*WEIGHT_BYTES/2**20/rows:.2f}")
    print("16-row active expert counts (expert count, layer launches):", sorted(hist[16].items()))
    forwards = sum(c.total() for c in hist.values())//LAYERS
    tokens = sum(rows*c.total() for rows, c in hist.items())//LAYERS
    print(f"{forwards} decode forwards, {tokens} decode token rows, "
          f"{16*hist[16].total()/LAYERS/tokens:.2%} of rows in full forwards")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--samples", type=Path, nargs="+")
    parser.add_argument("--table", type=Path, help="save one row per measured kernel")
    args = parser.parse_args()
    if args.samples:
        all_rows = []
        for path in args.samples:
            rows = list(sample(path))
            print(path.name, end=" ")
            describe(rows)
            all_rows.extend(rows)
        print("Pooled", end=" ")
        describe(all_rows)
        if args.table:
            with args.table.open("w") as out:
                writer = csv.DictWriter(out, fieldnames=all_rows[0].keys(), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(all_rows)
    if args.survey:
        survey(args.survey)
