"""Compare all logit bytes. Compute evaluator-style errors for differing steps."""
from array import array
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

out = Path(sys.argv[1])
arms = [out / name for name in ("densenorm", "graph")]
vocab = 32064

def read_rows(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    repeated = defaultdict(list)
    for _, case, slot, length, _, logits, *ids in rows:
        assert len(ids) == int(length)
        repeated[int(case), int(slot)].append((ids, logits))
    assert len(repeated) == 24
    for (case, _), records in repeated.items():
        assert len(records) == (1 if case == 3 else 2)
        assert all(record == records[0] for record in records)
    return rows

base, graph = [read_rows(arm / "outputs") for arm in arms]
assert len(base) == len(graph) == 43
assert all(a[:5] == b[:5] and a[6:] == b[6:] for a, b in zip(base, graph))
paths = [arm / "logits.bin" for arm in arms]
identities = [sha256() for _ in arms]
changed_steps = changed_values = bad_steps = total = 0
max_abs = max_normalized_mae = max_huber = 0.
with paths[0].open("rb") as expected, paths[1].open("rb") as observed:
    for row in base:
        for step in range(8):
            blocks = [f.read(4 * vocab) for f in (expected, observed)]
            assert all(len(block) == 4 * vocab for block in blocks)
            for digest, block in zip(identities, blocks):
                digest.update(block)
            total += vocab
            if blocks[0] == blocks[1]:
                continue
            changed_steps += 1
            assert step < int(row[3])
            a, b = [array("f", block) for block in blocks]
            normalized_mae = huber = 0.
            for x, y in zip(a, b):
                err = abs(y-x)
                changed_values += err != 0
                max_abs = max(max_abs, err)
                z = err / (1+abs(x))
                normalized_mae += z
                huber += .5*z*z if z <= .01 else .01*(z-.005)
            normalized_mae /= vocab
            huber /= vocab
            max_normalized_mae = max(max_normalized_mae, normalized_mae)
            max_huber = max(max_huber, huber)
            bad_steps += normalized_mae > (.075 if step else .02) or huber > (.00075 if step else .0001)
    assert not expected.read(1) and not observed.read(1)
print("Token lengths and all token IDs agree for", len(base), "requests")
print("FP32 logits compared", total, "different step byte strings", changed_steps,
      "numerically different values", changed_values)
print("max absolute error", max_abs, "max step-normalized MAE", max_normalized_mae,
      "max step Huber", max_huber, "steps outside course tolerance", bad_steps)
for arm, digest in zip(arms, identities):
    print(arm.name, "full-logit SHA256", digest.hexdigest())
assert not bad_steps
for path in paths:
    path.unlink()
