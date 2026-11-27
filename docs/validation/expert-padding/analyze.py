"""Count occupied expert rows; byte estimates count each buffer once per stage."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import struct
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
record = struct.Struct("<515H")
rows_out, hist_out, id_out = [], [], []
for root in map(Path, sys.argv[2:]):
    seed = int(root.name.split("-")[0])
    hist = defaultdict(Counter)
    by_id = defaultdict(Counter)
    totals = defaultdict(Counter)
    assert "Mismatched requests: 0/1024" in (root/"eval.log").read_text()
    assert len(list(root.glob('rank-*.bin')))==8
    for rank in range(8):
        for width, rows, fresh, *counts in record.iter_unpack((root/f"rank-{rank}.bin").read_bytes()):
            phase = "decode" if fresh==0 else "prefill" if fresh==width else "mixed"
            assert 0 <= fresh <= width <= 16 and rows>=width and (phase!="decode" or rows==width)
            keys = [(phase, "all"), (phase, str(width))]
            capacity = min(2*rows, 16+(2*rows)//16)
            splits = min(16, (512+capacity*14-1)//(capacity*14))
            for key in keys:
                a=totals[key]
                a.update(forwards=1, tokens=rows, fresh=fresh, sequences=width)
            for layer in range(32):
                route = counts[layer*16:layer*16+16]
                assert sum(route)==2*rows
                live = sum(route)
                tiles = sum((c+15)//16 for c in route)
                dead = tiles*16-live
                # FP16 high + residual intermediates, FP32 split partials.
                pad_r = dead*(4*4096 + 8*448*splits + 4*448)
                pad_w = pad_r + dead*4*4096
                # Only the native input reads repeat across output warps.
                requested_r = pad_r + dead*(4*4096*55 + 4*448*255)
                for key in keys:
                    a=totals[key]
                    a.update(layers=1, experts=sum(c!=0 for c in route), tiles=tiles, live=live,
                             pad_read=pad_r, pad_write=pad_w, requested_read=requested_r)
                    for c in route:
                        hist[key][16] += c//16
                        if c%16: hist[key][c%16] += 1
                if phase=="decode":
                    for e,c in enumerate(route):
                        by_id[width,e].update(layers=1,active=int(c>0),live=c)
    assert sum(v["fresh"] for (phase,width),v in totals.items() if width=="all")==1024
    for (phase,width),a in sorted(totals.items()):
        h=hist[phase,width]
        assert sum(h.values())==a['tiles'] and sum(n*v for n,v in h.items())==a['live']
        rows_out.append(dict(seed=seed,phase=phase,width=width,**a))
        hist_out.append(dict(seed=seed,phase=phase,width=width,**{f"rows_{i}":h[i] for i in range(1,17)}))
    for (width,e),a in sorted(by_id.items()):
        id_out.append(dict(seed=seed,width=width,expert=e,**a))
for name,records in [('routes',rows_out),('occupancy',hist_out),('experts',id_out)]:
    with (out/(name+'.tsv')).open('w') as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
