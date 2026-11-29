"""Print the active expert mask of every layer in each marked decode step."""
from pathlib import Path
import struct
import sys

root = Path(sys.argv[1])
rank_file, = root.glob("rank-*.bin")
raw = rank_file.read_bytes()
record = struct.Struct("<515H")
print("forward", "layer", "mask", sep="\t")
for n in map(int, (root/"marked.tsv").read_text().split()):
    width, rows, fresh, *counts = record.unpack_from(raw,n*record.size)
    assert (width,rows,fresh) == (16,16,0)
    for layer in range(32):
        group = counts[16*layer:16*(layer+1)]
        assert sum(group)==32 and max(group)<=16
        mask = sum(1<<e for e,count in enumerate(group) if count)
        print(n,layer,mask,sep="\t")
