"""Audit matched evaluator runs. Figures in ms use equal weight per seed."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean
from typing import NamedTuple


DEV = ("42", "73", "1352393831")
HOLDOUT = ("1491460648", "1834304344")
SCOPE = {
    **dict.fromkeys(("a0", "a1", "b0", "b1", "c0", "c1"), "primary"),
    **dict.fromkeys(("pool0", "pool1", "holdout"), "followup"),
    **dict.fromkeys(("dropA", "dropB"), "ablation"),
    "service": "service",
    "fresh": "fresh",
    # The reversed freeze pass has its own manifest and uses the same five seeds.
    "reverse": "fresh",
}
CONTROL = {"ablation": "combined", "service": "service-base"}
TWICE = dict.fromkeys(DEV, 2)
ONCE = dict.fromkeys(DEV, 1)
EXPECTED = {
    "primary": dict.fromkeys(("qo", "urgent", "logits", "graph", "affinity"), TWICE),
    "followup": {
        "affinity-pool": TWICE,
        "combined": {**TWICE, **dict.fromkeys(HOLDOUT, 1)},
        "urgent-guard": {HOLDOUT[0]: 1},
    },
    "ablation": {"no-qo": TWICE, "no-graph": ONCE, "no-logits": ONCE},
    "service": {"service-combined": {"73": 1}},
    "fresh": {"release": dict.fromkeys((*DEV, *HOLDOUT), 1)},
}
HEADER = "job\tnodes\tseries\tseed\torder\tmode\tweighted_ms\tgrading_ms\tmismatches\trequests\tsha256"


class Result(NamedTuple):
    weighted_ms: float
    grading_ms: float
    mismatches: int


def read_result(log, job, seed, mode, digest):
    """Return numeric results and the original ledger fields for one validated run."""
    if not log.exists():
        return None
    text = log.read_text()
    if "Validation: PASSED!" not in text:
        return None
    config = re.search(
        r"^job=(\d+) nodes=(\S+) label=(\S+) seed=(\d+) "
        r"ranks=8 requests=1024 caps=16/16 fifo warmup=off$", text, re.M
    )
    settings = (r"Warm-up: OFF", r"Validation: ON", r"Number of sequences: 1024")
    valid_settings = all(re.search(r"^\s*" + pattern + "$", text, re.M) for pattern in settings)
    if (not config or (config[1], config[3], config[4]) != (job, mode, seed)
            or not valid_settings or text.split()[0] != digest):
        raise ValueError(f"{log}: settings, identity or executable hash disagree with manifest")
    weighted = re.search(r"^Weighted E2E latency: ([\d.]+)", text, re.M)
    grading = re.search(r"^Grading E2E latency: ([\d.]+)", text, re.M)
    mismatches = re.search(r"^Mismatched requests: (\d+)/1024$", text, re.M)
    if not all((weighted, grading, mismatches)):
        raise ValueError(f"{log}: missing evaluator result")
    fields = weighted[1], grading[1], mismatches[1]
    result = Result(float(fields[0]), float(fields[1]), int(fields[2]))
    expected_ms = result.weighted_ms * (1 + 0.01 * result.mismatches)
    if abs(result.grading_ms - expected_ms) >= 0.0005:
        raise ValueError(f"{log}: inconsistent grading E2E")
    return config[2], result, fields


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("manifest", type=Path)
parser.add_argument("runs", type=Path)
parser.add_argument("--ledger", type=Path)
parser.add_argument("--complete", action="store_true")
parser.add_argument("--scope", choices=(*EXPECTED, "all"), default="primary")
args = parser.parse_args()

pairs = defaultdict(lambda: defaultdict(list))
used = set()
digests = {}
ledger = [HEADER]
with args.manifest.open() as manifest:
    records = list(csv.DictReader(manifest, delimiter="\t"))

for record in records:
    job, series, seed = (record[key] for key in ("job", "series", "seed"))
    scope = SCOPE[series]
    if args.scope not in ("all", scope):
        continue
    control = CONTROL.get(scope, "base")
    order = record["order"].split(",")
    hashes = record["hashes"].split(",")
    if (len(order) != len(hashes) or len(set(order)) != len(order) or len(order) < 2
            or control not in order or not all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)):
        raise ValueError(f"job {job}: invalid arm order or SHA-256 manifest")

    results = {}
    nodes = set()
    lines = []
    for i, (mode, digest) in enumerate(zip(order, hashes), 1):
        log = args.runs / job / f"{i}-{seed}-{mode}.log"
        parsed = read_result(log, job, seed, mode, digest)
        if parsed is None:
            break
        node_list, results[mode], fields = parsed
        nodes.add(node_list)
        if digests.setdefault(mode, digest) != digest:
            raise ValueError(f"job {job}: executable changed for {mode}")
        lines.append("\t".join((job, node_list, series, seed, str(i), mode, *fields, "1024", digest)))

    if len(results) != len(order):
        print(f"incomplete {job} {series} seed {seed} ({len(results)}/{len(order)})")
        continue
    if len(nodes) != 1 or (series, seed) in used:
        raise ValueError(f"job {job}: allocation mismatch or duplicate complete series/seed")
    used.add((series, seed))
    ledger.extend(lines)
    for mode, result in results.items():
        if mode != control:
            pairs[mode][seed].append((results[control], result))

if args.complete:
    scopes = EXPECTED if args.scope == "all" else (args.scope,)
    expected = {mode: counts for scope in scopes for mode, counts in EXPECTED[scope].items()}
    actual = {
        mode: {seed: len(runs) for seed, runs in by_seed.items()}
        for mode, by_seed in pairs.items()
    }
    if expected != actual:
        missing = {
            mode: (expected.get(mode), actual.get(mode))
            for mode in expected.keys() | actual.keys() if expected.get(mode) != actual.get(mode)
        }
        parser.exit(1, f"incomplete or unexpected pair counts (expected, observed): {missing}\n")
if args.ledger:
    args.ledger.write_text("\n".join(ledger) + "\n")

for mode, by_seed in sorted(pairs.items()):
    seed_controls = []
    seed_candidates = []
    by_seed_savings = []
    all_pairs = []
    for seed, runs in by_seed.items():
        control_ms = mean(control.grading_ms for control, _ in runs)
        candidate_ms = mean(candidate.grading_ms for _, candidate in runs)
        seed_controls.append(control_ms)
        seed_candidates.append(candidate_ms)
        by_seed_savings.append(f"{seed}={control_ms - candidate_ms:+.3f}")
        all_pairs.extend(runs)
    base_ms = mean(seed_controls)
    cand_ms = mean(seed_candidates)
    wins = sum(c.grading_ms < b.grading_ms for b, c in all_pairs)
    misses = sum(c.mismatches for _, c in all_pairs)
    print(f"{mode:12} n={len(all_pairs)} base={base_ms:.3f} cand={cand_ms:.3f} "
          f"saved={base_ms - cand_ms:+.3f} wins={wins} miss={misses} | "
          + " ".join(by_seed_savings))
