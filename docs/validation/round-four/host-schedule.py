"""Summarize per-thread cumulative scheduler counters in the diagnostic logs."""
from collections import defaultdict
from pathlib import Path
import sys

print("job\trun\tworker\tintervals\tobserved_cpus\tmigrations\tinvoluntary_switches\trunnable_wait_ms\tmax_segment_wait_ms")
for raw in sys.argv[1:]:
    path = Path(raw)
    threads = defaultdict(list)
    for line in path.read_text().splitlines():
        if "HOSTTRACE " not in line:
            continue
        rank, worker, phase, wall, run, wait, migrations, preempt, cpu = line.split("HOSTTRACE ", 1)[1].split()
        assert rank == "0"
        threads[int(worker)].append((int(wait), int(migrations), int(preempt), int(cpu)))
    assert sorted(threads) == list(range(8)), (raw, sorted(threads))
    for worker, events in sorted(threads.items()):
        start, end = events[0], events[-1]
        longest = max(b[0] - a[0] for a, b in zip(events, events[1:]))
        cpus = ",".join(str(i) for i in sorted({x[3] for x in events}))
        print(f"{path.parent.name}\t{path.stem}\t{worker}\t{len(events)-1}\t{cpus}\t"
              f"{end[1]-start[1]}\t{end[2]-start[2]}\t{(end[0]-start[0])/1e6:.6f}\t{longest/1e6:.6f}")
