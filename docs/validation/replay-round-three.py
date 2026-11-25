"""Replay prefix replacement policies on public worker traces, preserving batch barriers."""
import argparse
import collections
from pathlib import Path
import runpy

def replay(batches, prompts, policy):
    restored = {}
    workers = collections.defaultdict(list)
    for (rank, _), requests in sorted(batches.items()):
        history = workers[rank]
        for _, request in sorted(requests):
            prompt = prompts[request]
            longest = 0
            source = None
            for index, (previous, _) in enumerate(history):
                count = 0
                for a, b in zip(prompt[:-1], previous):
                    if a != b:
                        break
                    count += 1
                if count > longest:
                    longest, source = count, index
            restored[request] = longest
            if source is not None:
                if policy == "lru":
                    history.append(history.pop(source))
                elif policy == "clock":
                    history[source][1] = True
        for _, request in sorted(requests):
            if len(history) == 64:
                while policy == "clock" and history[0][1]:
                    history[0][1] = False
                    history.append(history.pop(0))
                history.pop(0)
            history.append([prompts[request], True])
    return restored

def analyze(directory, clock=False):
    load = runpy.run_path(str(Path(__file__).with_name("worker-profile.py")))["load"]
    events = load(directory)
    batches = collections.defaultdict(list)
    tokens = collections.defaultdict(dict)
    priority, dequeue, assigned, completed, ends = {}, {}, {}, {}, {}
    for t, worker, batch, kind, a, b, c in events:
        if kind == "token":
            tokens[a][b] = c
        elif kind == "dequeue":
            priority[a], dequeue[a] = b, t
        elif kind == "assign":
            batches[worker, batch].append((b, a))
            assigned[a] = t
        elif kind == "submit":
            completed[a] = t
    assert len(tokens) == len(priority) == len(completed) == 1024
    prompts = {r: [pos[i] for i in range(len(pos))] for r, pos in tokens.items()}
    for key, requests in batches.items():
        ends[key] = max(completed[r] for _, r in requests)
    fifo = replay(batches, prompts, "fifo")
    candidate = replay(batches, prompts, "clock" if clock else "lru")
    print(directory, "rows", sum(map(len, prompts.values())))
    for p in ["all", *sorted(set(priority.values()))]:
        ids = [r for r in fifo if p == "all" or priority[r] == p]
        delta = [candidate[r] - fifo[r] for r in ids]
        print(p, len(ids), "hits", sum(bool(fifo[r]) for r in ids), sum(bool(candidate[r]) for r in ids),
              "rows", sum(fifo[r] for r in ids), sum(candidate[r] for r in ids),
              "extra/lost", sum(max(d, 0) for d in delta), sum(max(-d, 0) for d in delta),
              "changed", sum(d != 0 for d in delta))
    for p in [1, 2, "urgent"]:
        ids = [r for r in fifo if (priority[r] >= 5 if p == "urgent" else priority[r] == p)]
        exposed = []
        for (w, b), requests in batches.items():
            previous = batches.get((w, b-1))
            if not previous: continue
            begin = min(assigned[r] for _, r in previous)
            end = ends[w, b-1]
            exposed.extend(end-dequeue[r] for _, r in requests if r in ids and begin <= dequeue[r] < end)
        print("dequeued during previous batch", p, len(exposed), "of", len(ids),
              "mean residual ms", round(sum(exposed)/max(1,len(exposed)), 3))
    print("FIFO length histogram", sorted(collections.Counter(fifo.values()).items()))
    print("CLOCK length histogram" if clock else "LRU length histogram", sorted(collections.Counter(candidate.values()).items()))

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directories", nargs="+", type=Path)
    cli.add_argument("--clock", action="store_true", help="compare CLOCK to FIFO instead of exact LRU")
    args = cli.parse_args()
    for directory in args.directories:
        analyze(directory, args.clock)
