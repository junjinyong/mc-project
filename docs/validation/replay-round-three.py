"""Replay FIFO and exact LRU on the public worker trace, preserving batch barriers."""
import argparse
import collections
from pathlib import Path
import runpy

def replay(batches, prompts, lru):
    restored = {}
    workers = collections.defaultdict(list)
    for (rank, _), requests in sorted(batches.items()):
        history = workers[rank]
        for _, request in sorted(requests):
            prompt = prompts[request]
            longest = 0
            source = None
            for index, previous in enumerate(history):
                count = 0
                for a, b in zip(prompt[:-1], previous):
                    if a != b:
                        break
                    count += 1
                if count > longest:
                    longest, source = count, index
            restored[request] = longest
            if lru and source is not None:
                history.append(history.pop(source))
        for _, request in sorted(requests):
            history.append(prompts[request])
            if len(history) > 64:
                history.pop(0)
    return restored

def analyze(directory):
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
    fifo = replay(batches, prompts, False)
    lru = replay(batches, prompts, True)
    print(directory, "rows", sum(map(len, prompts.values())))
    for p in ["all", *sorted(set(priority.values()))]:
        ids = [r for r in fifo if p == "all" or priority[r] == p]
        delta = [lru[r] - fifo[r] for r in ids]
        print(p, len(ids), "hits", sum(bool(fifo[r]) for r in ids), sum(bool(lru[r]) for r in ids),
              "rows", sum(fifo[r] for r in ids), sum(lru[r] for r in ids),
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
    print("LRU length histogram", sorted(collections.Counter(lru.values()).items()))

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directories", nargs="+", type=Path)
    for directory in cli.parse_args().directories:
        analyze(directory)
