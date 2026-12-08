#!/usr/bin/env bash
set -euo pipefail
dir=obj/validation/follow3
out="$dir/profile-${SLURM_JOB_ID:?}"
mkdir -p "$out"
export TMPDIR="$PWD/$out"
nv=/usr/local/cuda/bin
for arm in base pack; do
    "$nv/nsys" profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
        --capture-range-end=stop -o "$out/$arm" "$dir/fixed-$1/$arm" 16 /dev/null > "$out/$arm.log" 2>&1
    "$nv/nsys" export --type sqlite -o "$out/$arm.sqlite" "$out/$arm.nsys-rep"
done
"$nv/nsys" export --type sqlite -o "$out/online.sqlite" "$dir/$2/graph.nsys-rep"
python3 docs/validation/follow3/graph.py "$out/online.sqlite" > "$out/online.tsv"
python3 - "$out" <<'PY'
from pathlib import Path
import sqlite3,sys
out=Path(sys.argv[1])
with (out/"fixed.tsv").open("w") as f:
    print("arm\tlaunches\tpack_us\tall_expert_kernels_us",file=f)
    for arm in ("base","pack"):
        db=sqlite3.connect(out/f"{arm}.sqlite")
        data=db.execute("""SELECT k.end-k.start,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.demangledName""").fetchall()
        pack=[t for t,name in data if "pack_routed_tokens" in name or "pack_expert_inputs" in name]
        assert len(pack)==20 and len(data)==100,(len(pack),len(data))
        print(arm,len(pack),f"{sum(pack)/20000:.3f}",f"{sum(t for t,_ in data)/20000:.3f}",file=f,sep="\t")
PY
bash docs/validation/round-three/operator-checks.sh "$dir/no-head" linear argmax
