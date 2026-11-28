"""Summarize pure decode shapes from the post-run expert counters."""
from collections import Counter
from pathlib import Path
import struct
import sys

print("seed\twidth\tforwards\tall_decode_forwards\tmean_experts\tmean_tiles\tlive_rows_per_tile\tjobs_over16")
for arg in sys.argv[1:]:
    root = Path(arg)
    assert "Mismatched requests: 0/1024" in (root/"eval.log").read_text()
    ranks = list(root.glob("rank-*.bin"))
    assert len(ranks)==8
    totals = {w: Counter() for w in (16,24)}
    pure = 0
    for rank in ranks:
        for width, rows, fresh, *counts in struct.iter_unpack("<515H", rank.read_bytes()):
            if fresh:
                continue
            pure += 1
            if width not in totals:
                continue
            t = totals[width]
            t["forwards"] += 1
            for i in range(0,512,16):
                c=counts[i:i+16]
                assert sum(c)==2*rows
                t.update(layers=1, experts=sum(x>0 for x in c), tiles=sum((x+15)//16 for x in c),
                         live=sum(c), long=sum(x>16 for x in c))
    for width,t in totals.items():
        print(root.name.split("-")[0], width, t["forwards"], pure,
              round(t["experts"]/t["layers"],3), round(t["tiles"]/t["layers"],3),
              round(t["live"]/t["tiles"],3), t["long"], sep="\t")
