"""Reconstruct priority-weighted phases of the unchanged evaluator's single measured run."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import re
import statistics


def read_events(directory):
    rows, clocks = [], defaultdict(list)
    for rank in range(8):
        path = directory / f"rank-{rank}.tsv"
        file = path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")
        with file:
            for line in file:
                t, w, batch, kind, a, b, c = line.split()
                t, w, batch, a, b, c = map(int, (t, w, batch, a, b, c))
                if kind == "clock":
                    assert rank == 0 and c >= t
                    clocks[a].append((c - t, (t + c) // 2 - b))
                else:
                    rows.append((rank, t, w, batch, kind, a, b, c))
    assert set(clocks) == set(range(1, 8)) and all(len(v) == 16 for v in clocks.values())
    best = {r: min(v) for r, v in clocks.items()}
    best[0] = (0, 0)
    origin = min(t for r, t, *_ in rows if r == 0)
    events = sorted(((t + best[r][1] - origin) / 1e6, w, batch, kind, a, b, c)
                    for r, t, w, batch, kind, a, b, c in rows)
    return events, max(rtt for rtt, _ in best.values()) / 2000


def analyze(directory, metric, on_request=None):
    events, half_rtt_us = read_events(directory)
    seen, assigned, submits = {}, {}, {}
    waves, completed = {}, {}
    active = {}
    gpu_events = {}
    gpu_links = {}
    forwards = defaultdict(list)
    initial_size = {}
    for t, w, n, kind, a, b, c in events:
        batch = w, n
        if kind == "seen":
            assert a not in seen
            seen[a] = (t, b, c)
        elif kind in ("initial", "late"):
            assert a not in assigned
            assigned[a] = (t, batch, kind, b)
        elif kind == "submit":
            assert a not in submits
            submits[a] = t
        elif kind in ("initial_wave", "late_wave"):
            label = kind.removesuffix("_wave")
            assert (batch, label) not in waves
            waves[batch, label] = t
            if label == "initial":
                initial_size[batch] = a
        elif kind == "complete":
            assert (batch, a) not in completed
            completed[batch, a] = (t, b)
        elif kind == "forward":
            assert batch not in active and bin(a).count("1") == c
            active[batch] = dict(start=t, mask=a, fresh=b, width=c)
        elif kind == "sample":
            assert (w, a) not in gpu_links
            gpu_links[w, a] = active[batch]
        elif kind == "device_us":
            assert (w, a) not in gpu_events
            gpu_events[w, a] = (b / 1000., c / 1000.)
        elif kind == "layers":
            active[batch].update(layers=t, rows=a, graph=b)
        elif kind in ("id_read", "id_ready"):
            active[batch][kind] = t
        elif kind == "end":
            f = active.pop(batch)
            assert f['mask'] == a and f['start'] <= f['layers'] <= f['id_read'] <= f['id_ready'] <= t
            f['end'] = t
            f['phase'] = ('decode' if f['fresh'] == 0 else
                          'prefill' if f['fresh'] == f['width'] else 'mixed')
            forwards[batch].append(f)
        else:
            raise ValueError(kind)
    assert not active and len(seen) == len(assigned) == len(submits) == len(completed) == 1024
    assert seen.keys() == assigned.keys() == submits.keys()
    weight = sum(priority for _, priority, _ in seen.values())
    assert weight > 0
    totals = defaultdict(float)
    by_worker = defaultdict(list)
    full_decode = []
    used_slots = set()
    first_graphs = set()
    for batch, fs in sorted(forwards.items()):
        for f in fs:
            key = batch[0], f['rows']
            f['first_graph'] = bool(f['graph'] and key not in first_graphs)
            if f['graph']:
                first_graphs.add(key)
    for batch, fs in forwards.items():
        for f in fs:
            if f['phase'] == 'decode' and f['width'] == 16:
                full_decode.append(f['end'] - f['start'])
    for rid in seen:
        visible, priority, _ = seen[rid]
        dispatch, batch, wave, local_index = assigned[rid]
        slot = local_index + (initial_size[batch] if wave == 'late' else 0)
        assert (batch, slot) not in used_slots
        used_slots.add((batch, slot))
        start = waves[batch, wave]
        done, token_count = completed[batch, slot]
        submit = submits[rid]
        fs = [f for f in forwards[batch] if f['mask'] & (1 << slot)]
        assert len(fs) == token_count and len(fs) > 0 and start <= fs[0]['start'] <= fs[-1]['end'] <= done
        parts = dict(ready=dispatch-visible, handoff=start-dispatch, result=submit-done,
                     prefill=0., mixed=0., decode=0.)
        sub = defaultdict(float)
        for key in ('first_graph_forwards', 'full_decode_forwards', 'smaller_decode_forwards'):
            sub[key] = 0.
        for f in fs:
            parts[f['phase']] += f['end'] - f['start']
            if f['first_graph']:
                sub['first_graph_forwards'] += f['end'] - f['start']
            if f['phase'] == 'decode':
                sub['full_decode_forwards' if f['width']==16 else 'smaller_decode_forwards'] += f['end'] - f['start']
            sub['forward_setup'] += f['layers'] - f['start']
            sub['layers_to_id_read'] += f['id_read'] - f['layers']
            sub['id_wait'] += f['id_ready'] - f['id_read']
            sub['forward_tail'] += f['end'] - f['id_ready']
        parts['in_worker_gaps'] = done - start - sum(parts[key] for key in ('prefill','mixed','decode'))
        # Only handoff and result cross clocks. Preserve signed estimates inside the RTT tolerance.
        assert min(parts.values()) >= -max(.05, half_rtt_us/1000 + .02), (rid, parts, half_rtt_us)
        assert abs(submit-visible - sum(parts.values())) < 1e-6
        if on_request is not None:
            on_request(rid, priority, dispatch, submit, start, done, slot,
                       initial_size[batch], parts, forwards[batch])
        for name, value in {**parts, **sub}.items():
            totals[name] += priority * value
        by_worker[batch[0]].append((priority, parts))
    assert len(used_slots) == len(completed)
    phases = {name: value / weight for name, value in totals.items()}
    phase_names = ('ready','handoff','prefill','mixed','decode','in_worker_gaps','result')
    phases['before_seen_residual'] = metric - sum(phases[key] for key in phase_names)
    phases['clock_half_rtt_us'] = half_rtt_us
    phases['weight'] = weight
    phases['initial_batches'] = len(initial_size)
    phases['full_decode_count'] = len(full_decode)
    phases['full_decode_median_ms'] = statistics.median(full_decode)
    phases['forwards'] = sum(map(len, forwards.values()))
    phases['processed_rows'] = sum(f['rows'] for batch in forwards.values() for f in batch)
    phases['generated_tokens'] = sum(b for _, b in completed.values())
    for w, entries in sorted(by_worker.items()):
        phases[f'rank{w}_service_ms'] = sum(p * (sum(parts.values())-parts['ready']) for p,parts in entries) / sum(p for p,_ in entries)
    assert gpu_links.keys() == gpu_events.keys()
    if gpu_links:
        graph, head, wall, fractions = [], [], [], []
        for key, f in gpu_links.items():
            assert f['width'] == 16 and f['phase'] == 'decode' and f['graph'] and not f['first_graph']
            g, h = gpu_events[key]
            duration = f['end'] - f['start']
            assert 0 < g < duration + .1 and 0 <= h and g+h < duration + .1
            graph.append(g)
            head.append(h)
            wall.append(duration)
            fractions.append(g / duration)
        phases.update(samples=len(wall), sampled_graph_mean=statistics.mean(graph),
                      sampled_head_mean=statistics.mean(head), sampled_wall_mean=statistics.mean(wall),
                      sampled_graph_median=statistics.median(graph), sampled_graph_share=statistics.mean(fractions))
    return phases


def read_ms(log, name):
    return float(re.search(r'^' + name + r': ([\d.]+)', log, re.M)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for log in sorted(args.runs.glob("*/*/eval.log")):
        data = log.read_text()
        if "Validation: PASSED!" not in data:
            continue
        assert "Mismatched requests: 0/1024" in data
        assert "Warm-up: OFF" in data and "Number of sequences: 1024" in data
        d = log.parent
        order, mode = d.name.split("-")
        ms = read_ms(data, 'Weighted E2E latency')
        assert abs(ms - read_ms(data, 'Grading E2E latency')) < 1e-6
        row = dict(job=d.parent.name, order=order, mode=mode, nodes=(d/'nodes').read_text().strip(),
                   sha256=(d/'hash').read_text().split()[0], mismatches=0, weighted_ms=ms,
                   model_load_s=read_ms(data, 'Model load time'))
        if mode in ('on', 'gpu'):
            row.update(analyze(d, ms))
        rows.append(row)
    if not rows:
        raise ValueError("no valid runs")
    keys = dict.fromkeys(k for row in rows for k in row)
    with args.output.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=keys, restval="NA", delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k,v in row.items()})


if __name__ == "__main__":
    main()
