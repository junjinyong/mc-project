"""Count rows with identical absolute causal context inside each observed forward."""
from array import array
from collections import Counter
from pathlib import Path
import sys

def tiles(rows, size):
    return (rows + size - 1) // size

def count(path):
    files = sorted(path.glob("*.bin"))
    assert len(files) == 8, files
    total = Counter()
    for file in files:
        values = array("i")
        values.frombytes(file.read_bytes())
        i = 0
        while i < len(values):
            width = values[i]
            i += 1
            rows = fresh = restored = 0
            prefixes, all_prefixes = [], []
            for _ in range(width):
                length, original = values[i:i+2]
                i += 2
                rows += length
                if original:
                    prompt = tuple(values[i:i+original])
                    i += original
                    assert 0 < length <= original
                    fresh += 1
                    restored += original - length
                    contexts = [prompt[:j] for j in range(original-length+1, original+1)]
                    prefixes.extend(contexts[:-1])
                    all_prefixes.extend(contexts)
            if fresh == 0:
                total["decode_forwards"] += 1
                continue
            saved = len(prefixes) - len(set(prefixes))
            ideal = len(all_prefixes) - len(set(all_prefixes))
            total.update(dict(prefill_forwards=1, requests=fresh, rows=rows, fifo_rows=restored,
                              duplicate=saved, including_final=ideal, affected=int(saved>0),
                              tiles16=tiles(rows,16), saved16=tiles(rows,16)-tiles(rows-saved,16),
                              saved16_ideal=tiles(rows,16)-tiles(rows-ideal,16)))
            if rows >= 128:
                total["wide_forwards"] += 1
                total["cta_row_groups"] += tiles(rows,32)
                total["saved32"] += tiles(rows,32)-tiles(rows-saved,32)
                total["saved32_ideal"] += tiles(rows,32)-tiles(rows-ideal,32)
                total["cross128"] += rows-saved < 128
            total["cross16"] += rows > 16 and rows-saved <= 16
        assert i == len(values)
    assert total["requests"] == 1024
    return total

keys = ("requests prefill_forwards decode_forwards rows fifo_rows duplicate including_final affected "
        "tiles16 saved16 saved16_ideal wide_forwards cta_row_groups saved32 saved32_ideal cross128 cross16").split()
print("run", *keys, sep="\t")
for name in sys.argv[1:]:
    result = count(Path(name))
    print(Path(name).name, *(result[k] for k in keys), sep="\t")
