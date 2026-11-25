"""Build identified inference snapshots and compare unprofiled course evaluator runs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "obj" / "benchmarks"
SOURCES = ("Makefile", "run.sh", "include", "src")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def build(args):
    revision = "HEAD" if args.revision == "WORKTREE" else args.revision
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        cwd=ROOT, text=True,
    ).strip()
    directory = STORE / "builds" / args.label
    directory.mkdir(parents=True, exist_ok=False)
    if args.revision == "WORKTREE":
        for name in SOURCES:
            source = ROOT / name
            if source.is_dir():
                shutil.copytree(source, directory / name)
            else:
                shutil.copy2(source, directory / name)
    else:
        archive = subprocess.check_output(["git", "archive", commit, "--", *SOURCES], cwd=ROOT)
        subprocess.run(["tar", "-xf", "-", "-C", directory], input=archive, check=True)
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    sources = {str(p.relative_to(directory)): digest(p) for p in files}
    make = ["srun", "-N1", "-n1", "-c4"]
    if "SLURM_JOB_ID" not in os.environ:
        make.extend(["-p", "mc"])
    print(f"Build log: {directory / 'build.log'}", flush=True)
    with (directory / "build.log").open("w") as log:
        subprocess.run([*make, "make", "-j4"], cwd=directory, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    manifest = dict(label=args.label, revision=args.revision, commit=commit, sources=sources,
                    binary_sha256=digest(directory / "main"))
    write_json(directory / "build.json", manifest)
    print(f"{args.label}: {commit} ({args.revision}), binary {manifest['binary_sha256']}")


def parse_metrics(log, count, warmup):
    def value(label):
        matches = re.findall(rf"^{label}: ([\d.eE+-]+)(?: \([^\n]*\))?$", log, re.MULTILINE)
        if len(matches) != 1 or not math.isfinite(float(matches[0])) or float(matches[0]) <= 0:
            raise ValueError(f"missing or invalid {label}")
        return float(matches[0])

    settings = {line.strip() for line in log.splitlines()}
    expected = {"Validation: ON", f"Number of sequences: {count}",
                "Warm-up: ON" if warmup else "Warm-up: OFF"}
    if not expected <= settings:
        raise ValueError("evaluator settings differ from the requested workload")
    mismatches = re.findall(r"^Mismatched requests: (\d+)/(\d+)$", log, re.MULTILINE)
    if len(mismatches) != 1 or int(mismatches[0][1]) != count or "Validation: PASSED!" not in log:
        raise ValueError("incomplete evaluator validation")
    return dict(weighted_ms=value("Weighted E2E latency"), grading_ms=value("Grading E2E latency"),
                requests_s=value("Throughput"), mismatches=int(mismatches[0][0]))


def run(args):
    if "SLURM_JOB_ID" in os.environ:
        raise ValueError("run from the login node; run.sh allocates its own nodes")
    directory = STORE / "builds" / args.label
    manifest = json.loads((directory / "build.json").read_text())
    if (digest(directory / "main") != manifest["binary_sha256"]
            or digest(directory / "run.sh") != manifest["sources"]["run.sh"]):
        raise ValueError("snapshot binary or launcher changed; build a new snapshot")
    results = STORE / "runs"
    results.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.label + "-", dir=results))
    config = dict(seed=args.seed, requests=args.requests, nodes=args.nodes, gpus_per_node=args.gpus,
                  ranks_per_node=args.gpus, batch=args.batch, prefill=args.prefill or args.batch,
                  warmup=args.warmup)
    env = dict(PARTITION="mc", NODES=str(args.nodes), GPUS_PER_NODE=str(args.gpus),
               RANKS_PER_NODE=str(args.gpus), MC_BATCH_SIZE=str(args.batch),
               MC_PREFILL_BATCH=str(config["prefill"]), UCX_TLS="rc,sm,self",
               UCX_NET_DEVICES="mlx5_0:1", UCX_MEMTYPE_CACHE="n")
    output = out / "outputs.bin"
    command = ["bash", "./run.sh", "-v", "-n", str(args.requests), "--seed", str(args.seed),
               "-o", str(output)]
    if args.warmup:
        command.append("-w")
    repro = shlex.join(["python3", "docs/validation/benchmark.py", "run", args.label,
                        "--nodes", str(args.nodes), "--gpus", str(args.gpus), "--batch", str(args.batch),
                        "--prefill", str(config["prefill"]), "-n", str(args.requests), "--seed", str(args.seed)]
                       + (["--warmup"] if args.warmup else []) + (["--keep-output"] if args.keep_output else []))
    record = dict(build=manifest, config=config, environment=env, argv=command, reproduce=repro)
    write_json(out / "run.json", record)
    log = out / "evaluator.log"
    print(f"Evidence: {out}\nReproduce: {repro}", flush=True)
    try:
        with log.open("w") as stream:
            subprocess.run(command, cwd=directory, env={**os.environ, **env}, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        record["metrics"] = parse_metrics(log.read_text(), args.requests, args.warmup)
        write_json(out / "result.json", record)
    finally:
        if not args.keep_output:
            output.unlink(missing_ok=True)
    print(summary(record))


def summary(row):
    m, c = row["metrics"], row["config"]
    return (f"{row['build']['label']}: Weighted E2E {m['weighted_ms']:.1f} ms, "
            f"grading {m['grading_ms']:.1f} ms, mismatches {m['mismatches']}/{c['requests']}, "
            f"{m['requests_s']:.2f} requests/s; seed {c['seed']}, {c['nodes']}x{c['gpus_per_node']} GPUs, "
            f"batch {c['batch']}/{c['prefill']}, warmup {c['warmup']}")


def compare(args):
    before, after = [json.loads((p / "result.json").read_text()) for p in (args.before, args.after)]
    different = [k for k in before["config"] if before["config"][k] != after["config"][k]]
    if different:
        raise ValueError("different benchmark settings: " + ", ".join(different))
    for row in (before, after):
        print(summary(row))
        print("  " + row["reproduce"])
    old, new = before["metrics"]["weighted_ms"], after["metrics"]["weighted_ms"]
    print(f"Weighted E2E change: {new - old:+.1f} ms ({100 * (new / old - 1):+.2f}%)")
    if before["build"]["sources"] == after["build"]["sources"]:
        print("Identical source snapshots (A/A repeat).")


def label(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("use a simple snapshot name")
    return value


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    b = commands.add_parser("build", help="build a new named snapshot on a compute node")
    b.add_argument("label", type=label)
    b.add_argument("revision", help="Git commit/ref or WORKTREE for current working files")
    r = commands.add_parser("run", help="measure a snapshot through its run.sh on the login node")
    r.add_argument("label", type=label)
    r.add_argument("-n", "--requests", type=positive, default=1024)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--nodes", type=int, choices=(1, 2), default=1)
    r.add_argument("--gpus", type=int, choices=range(1, 5), default=4, help="GPUs per node")
    r.add_argument("--batch", type=positive, default=16)
    r.add_argument("--prefill", type=positive, help="defaults to --batch")
    r.add_argument("--warmup", action="store_true")
    r.add_argument("--keep-output", action="store_true", help="retain the validated output binary")
    c = commands.add_parser("compare", help="compare two successful run directories")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.action == "run" and not 0 <= args.seed < 2**64:
        parser.error("seed must fit an unsigned 64-bit integer")
    try:
        {"build": build, "run": run, "compare": compare}[args.action](args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
