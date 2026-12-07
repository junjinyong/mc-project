"""Compare the release's first graph at each worker and width to its steady forwards."""
from collections import defaultdict
from pathlib import Path
import csv
import runpy
import statistics
import sys

here = Path(__file__).resolve().parent
reader = runpy.run_path(str(here.parent / 'seed42-phases/analyze.py'))
run = Path(sys.argv[1])
events, _ = reader['read_events'](run)
workers = {t: w for t, w, _, kind, *_ in events if kind == 'forward'}
observations = {}
weights = defaultdict(int)
def collect(rid, priority, dispatch, submit, start, done, slot, initial, parts, forwards):
    for f in forwards:
        if f['graph'] and f['mask'] & (1 << slot):
            observations[f['start']] = f
            weights[f['start']] += priority
metric = reader['read_ms']((run/'eval.log').read_text(), 'Weighted E2E latency')
summary = reader['analyze'](run, metric, collect)
peers = defaultdict(list)
for t, f in observations.items():
    if not f['first_graph']:
        peers[workers[t], f['width']].append(f)
by_width = defaultdict(list)
for t, f in observations.items():
    if not f['first_graph']:
        continue
    w, width = workers[t], f['width']
    assert width in (1,2,4,8,16) and width == f['rows']
    pool = peers[w, width]
    assert pool, (w, width)
    cold, normal = [], []
    for lo, hi in [('start','end'), ('layers','id_read')]:
        cold.append(f[hi]-f[lo])
        normal.append(statistics.median([p[hi]-p[lo] for p in pool]))
    by_width[width].append((weights[t], *cold, *normal, len(pool)))

writer = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
writer.writerow(['width','firsts','steady','first_request_weight','mean_first_wall_ms','mean_steady_wall_ms',
                 'weighted_excess_wall_ms','weighted_excess_layers_to_read_ms','worker_excess_sum_ms'])
allrows = [r for rows in by_width.values() for r in rows]
for label, rows in [*sorted(by_width.items()),('all',allrows)]:
    values = [sum(r[0]*(r[1]-r[3]) for r in rows)/summary['weight'],
              sum(r[0]*(r[2]-r[4]) for r in rows)/summary['weight']]
    writer.writerow([label,len(rows),sum(r[5] for r in rows),sum(r[0] for r in rows),
                     round(statistics.mean(r[1] for r in rows),4),round(statistics.mean(r[3] for r in rows),4),
                     *[round(x,5) for x in values],round(sum(r[1]-r[3] for r in rows),3)])
