"""Summarize one validated worker trace. Use --plot PATH to draw the timeline."""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path


def load(directory):
    clocks = defaultdict(list)
    events = []
    for rank in range(8):
        for line in (directory / f"rank-{rank}.tsv").read_text().splitlines():
            tick, worker, batch, kind, a, b, c = line.split()
            t, w, n, a, b, c = map(int, (tick, worker, batch, a, b, c))
            if kind == "clock":
                clocks[a].append((c - t, (t + c) // 2 - b))
            else:
                events.append((rank, t, w, n, kind, a, b, c))
    clock = {0: (0, 0), **{peer: min(samples) for peer, samples in clocks.items()}}
    origin = min(t for rank, t, *rest in events if rank == 0)
    print(f"Maximum calibration half-RTT: {max(rtt for rtt, _ in clock.values())/2000:.2f} us")
    return sorted(((t + clock[rank][1] - origin) / 1e6, w, n, kind, a, b, c)
                  for rank, t, w, n, kind, a, b, c in events)


def read_metric(directory, mode):
    log = (directory / f"{mode}.log").read_text()
    assert "Mismatched requests: 0/1024" in log and "Validation: PASSED!" in log
    return float(re.search(r"Weighted E2E latency: ([\d.]+)", log)[1])


def analyze(events, metric, cap):
    requests = defaultdict(dict)
    batches = defaultdict(lambda: defaultdict(list))
    queue, polls = [], []
    occupancy = Counter()
    ready = 0
    for t, w, n, kind, a, b, c in events:
        batch = batches[w, n] if kind not in ("poll", "dequeue") else None
        if kind == "dequeue":
            requests[a].update(dequeue=t, priority=b, length=c)
            ready += 1
        elif kind == "assign":
            requests[a].update(assign=t, worker=w, batch=n, slot=b)
            batch["ids"].append(a)
            ready -= 1
            if b == 0:
                occupancy[t] += 1
        elif kind == "submit":
            requests[a]["submit"] = t
            batch["submit"].append(t)
        elif kind == "poll":
            polls.append((t, a, ready))
        elif kind == "complete":
            batch["complete"].append((a, t))
        else:
            batch[kind].append((t, a, b))
        if kind in ("assign", "dequeue"):
            queue.append((t, ready))
    assert len(requests) == 1024 and ready == 0

    for (worker, ordinal), batch in batches.items():
        ids = batch["ids"]
        ((begin, size, _),) = batch["begin"]
        assert len(ids) == len(batch["complete"]) == len(batch["submit"]) == size
        finish = dict(batch["complete"])
        assigned = requests[ids[0]]["assign"]
        last = max(batch["submit"])
        occupancy[last] -= 1
        batch.update(assigned=assigned, last=last, start=begin)
        intervals = []
        for start, end, copy_a, copy_b in zip(
                batch["forward_begin"], batch["forward_end"], batch["download_begin"],
                batch["download_end"], strict=True):
            assert start[1:] == end[1:] and start[0] <= copy_a[0] <= copy_b[0] <= end[0]
            intervals.append((start[1], start[0], end[0], copy_b[0] - copy_a[0]))
        batch["intervals"] = intervals
        for request_id in ids:
            r = requests[request_id]
            done = finish[r["slot"]]
            phases = [i for i in intervals if i[2] <= done]
            prefill = sum(y-x for step, x, y, _ in phases if step == 0)
            decode = sum(y-x for step, x, y, _ in phases if step > 0)
            r.update(ready=r["assign"]-r["dequeue"], handoff=begin-assigned,
                     prefill=prefill, decode=decode, other=done-begin-prefill-decode,
                     result=r["submit"]-done, downloads=sum(i[3] for i in phases),
                     service=r["submit"]-assigned, size=size)
            assert min(r[key] for key in ("ready", "handoff", "other", "result")) >= -0.05

    reqs = list(requests.values())
    weight = sum(r["priority"] for r in reqs)
    def weighted(key, rows):
        return sum(r[key]*r["priority"] for r in rows) / sum(r["priority"] for r in rows)
    parts = ["ready", "handoff", "prefill", "decode", "other", "result"]
    total = sum(weighted(key, reqs) for key in parts)
    print(f"Scheduled arrival to dequeue (evaluator residual): {metric-total:.3f} ms")
    for key in parts + ["service", "downloads"]:
        print(f"{key:12} {weighted(key, reqs):8.3f} ms")
    full = [r for r in reqs if r["size"] == cap]
    print(f"Full batches: {len(full)//cap}/{len(batches)}, {len(full)}/1024 requests, "
          f"{sum(r['priority'] for r in full)/weight:.1%} of priority weight")
    print("worker requests batches avg_size weighted_service_ms weighted_result_ms")
    for w in range(8):
        rows = [r for r in reqs if r["worker"] == w]
        count = len({r["batch"] for r in rows})
        print(w, len(rows), count, f"{len(rows)/count:.1f}",
              f"{weighted('service',rows):.2f}", f"{weighted('result',rows):.2f}")
    for label, group in [("rank0", [0]), ("same node peers", range(1, 4)), ("other node", range(4, 8))]:
        rows = [r for r in reqs if r["worker"] in group]
        print(f"{label}: result {weighted('result', rows):.3f} ms")
    for priority in sorted({r["priority"] for r in reqs}):
        rows = [r for r in reqs if r["priority"] == priority]
        print(f"priority {priority}: N={len(rows)} ready={weighted('ready',rows):.2f} "
              f"service={weighted('service',rows):.2f} ms")
    for lo, hi in [(1, 4), (5, 8), (9, cap-1), (cap, cap)]:
        rows = [r for r in reqs if lo <= r["size"] <= hi]
        if rows:
            print(f"batch {lo}-{hi}: N={len(rows)} service={weighted('service',rows):.2f} "
                  f"prefill={weighted('prefill',rows):.2f} decode={weighted('decode',rows):.2f} ms")

    q = dict(queue)
    depth = busy = 0
    previous = queue[0][0]
    backlog = saturated = area = saturated_area = 0
    for t in sorted(set(q) | set(occupancy)):
        dt = t-previous
        if depth > 0:
            backlog += dt
            area += depth*dt
            if busy == 8:
                saturated += dt
                saturated_area += depth*dt
        busy += occupancy[t]
        assert 0 <= busy <= 8
        depth = q.get(t, depth)
        previous = t
    print(f"Observed ready depth max {max(q.values())}, max public pending at poll "
          f"{max(p for _, p, _ in polls)}, max pending+ready at poll {max(p+d for _,p,d in polls)}")
    print(f"Known backlog {backlog:.2f} ms, all 8 assigned for {saturated:.2f} ms "
          f"({saturated/backlog:.2%} of backlog time, {saturated_area/area:.2%} of ready request-time)")
    return batches, sorted(q.items()), polls


def plot(path, batches, queue, polls, seed, caps):
    # Render with the standard library so the bare cluster image can reproduce the figure.
    from math import ceil
    from xml.etree.ElementTree import Element, SubElement, ElementTree
    svg = Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1110 490",
                  width="1110", height="490")
    def add(tag, **attrs):
        return SubElement(svg, tag, {k: str(v) for k, v in attrs.items()})
    def label(x, y, text, size=13, **opts):
        add("text", x=x, y=y, fill="#22374a", **{"font-family": "sans-serif", "font-size": size, **opts}).text = text
    left, right = 105, 1080
    stop = ceil(max(b["last"] for b in batches.values()) / 100)*100
    top = ceil(max(max(d for _, d in queue), max(p+d for _, p, d in polls)) / 50)*50
    def x(t):
        return left + (right-left)*t/stop
    def y(d):
        return 195-89*d/top
    add("rect", width=1110, height=490, fill="white")
    label(24, 30, f"Request queue and eight GPU workers  ·  Seed {seed}", 21)
    label(24, 54, f"1,024 requests   /   2 nodes × 4 GPUs   /   Batch caps {caps[0]}/{caps[1]}")
    for t in range(0, stop+1, 200):
        add("path", d=f"M{x(t):.1f} 101 V416", stroke="#e1e6e9", fill="none")
        label(x(t)-8, 435, str(t), 12)
    label(424, 458, "Milliseconds from first rank-0 poll")
    for depth in range(0, top+1, 50):
        label(62, y(depth)+4, str(depth), 12)
    label(12, 94, "Requests")
    add("path", d="M110 81h24", stroke="#274969", **{"stroke-width": 2})
    label(141, 85, "Dequeued and awaiting assignment")
    add("circle", cx=465, cy=81, r=3, fill="#a74c24")
    label(476, 85, "Pending + ready at nonempty API polls")
    curve = [f"M{x(queue[0][0]):.1f} {y(0):.1f}"]
    for t, depth in queue:
        curve.append(f"H{x(t):.1f}V{y(depth):.1f}")
    add("path", d="".join(curve), stroke="#274969", fill="none", **{"stroke-width": 1.6})
    for t, pending, depth in polls:
        if pending:
            add("circle", cx=f"{x(t):.1f}", cy=f"{y(pending+depth):.1f}", r=2.5, fill="#a74c24")
    colors = ["#d6dce0", "#00867c", "#316da8", "#c77c42"]
    paths = [[] for _ in colors]
    def span(k, w, start, end):
        paths[k].append(f"M{x(start):.2f} {244+22*w}h{x(end)-x(start):.2f}v14H{x(start):.2f}z")
    for (w, _), b in batches.items():
        span(0, w, b["assigned"], b["last"])
        for step, start, end, _ in b["intervals"]:
            span(1 if step == 0 else 2, w, start, end)
        span(3, w, max(t for _, t in b["complete"]), b["last"])
    for color, segments in zip(colors, paths):
        add("path", d="".join(segments), fill=color)
    for pos, color, title in zip((110, 315, 545, 775), colors,
            ("Other assigned time", "Prefill forward", "Decode forward", "Last completion to last submit")):
        add("rect", x=pos, y=214, width=19, height=11, fill=color)
        label(pos+25, 225, title, 12)
    for w in range(8):
        label(24, 255+22*w, f"Rank {w}", 12)
    ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    control = read_metric(args.directory, "control")
    traced = read_metric(args.directory, "trace")
    print(f"Control {control:.6f} ms, trace {traced:.6f} ms, delta {traced-control:+.3f} ms")
    settings = args.directory / "caps.txt"
    caps = list(map(int, settings.read_text().split())) if settings.exists() else [16, 16]
    profile = analyze(load(args.directory), traced, caps[0])
    if args.plot:
        plot(args.plot, *profile, seed=args.directory.name, caps=caps)
