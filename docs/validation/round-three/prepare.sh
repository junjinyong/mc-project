#!/usr/bin/env bash
# Reconstruct isolated sources. Supply a new directory to preserve existing artifacts.
set -euo pipefail
v=${1:?supply a variant}
dir=${2:-obj/validation/round-three/$v}
if [[ -e $dir/src ]]; then echo "Source directory already exists: $dir" >&2; exit 2; fi
mkdir -p "$dir"
d=docs/validation/round-three
case "$v" in
    fifo-qo-clean|fifo-acceptance|trace-final)
        rev=3057fbc
        if [[ $v == fifo-qo-clean ]]; then rev=382025c; fi
        git archive "$rev" Makefile src include run.sh | tar -x -C "$dir"
        if [[ $v == trace-final ]]; then python3 "$d/trace.py" "$dir"; fi
        ;;
    fifo-join|fifo-join-register|fifo-join-parallel|fifo-register|fifo-parallel|fifo-fused|fifo-join-fused|fifo-parallel-fused|fifo-join-parallel-fused)
        git archive 91c8c66 Makefile src include run.sh | tar -x -C "$dir"
        if [[ $v == fifo-join* ]]; then patch --batch --fuzz=0 -d "$dir" -p1 < "$d/fifo-join.patch"; fi
        case "${v%-fused}" in
            *-register) patch --batch --fuzz=0 -d "$dir" -p1 < "$d/register.patch" ;;
            *-parallel) patch --batch --fuzz=0 -d "$dir" -p1 < "$d/parallel-qo.patch" ;;
        esac
        if [[ $v == *-fused ]]; then patch --batch --fuzz=0 -d "$dir" -p1 < "$d/fused.patch"; fi
        ;;
    clock)
        git archive 91c8c66 Makefile src include run.sh | tar -x -C "$dir"
        patch --batch --fuzz=0 -d "$dir" -p1 < "$d/clock.patch"
        cp docs/validation/round-three-run.sh "$dir/compare.sh"
        ;;
    trace-input|trace-ingress)
        bash docs/validation/prepare-discovery.sh trace-base "$dir"
        if [[ $v == trace-input ]]; then
            python3 - "$dir/src/model.cu" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text()
marker="            for (std::size_t i = 0; i < arrivals.size(); ++i)\n                ready["
assert s.count(marker)==1
p.write_text(s.replace(marker,'''            for (std::size_t i=0;i<arrivals.size();++i)
                for (std::size_t j=0;j<arrivals[i].size();++j)
                    trace::at(sampled_at, "token", arriving_ids[i], j, arrivals[i][j]);
'''+marker))
PY
        else
            patch --batch --fuzz=0 -d "$dir" -p1 < "$d/ingress-diagnostic.patch"
        fi
        ;;
    *)
        name=${v#trace-}
        name=${name#counters-}
        rev=4adcac6
        if [[ $name == prefix ]]; then rev=91c8c66; fi
        git archive "$rev" Makefile src include run.sh | tar -x -C "$dir"
        case "$name" in
            base|prefix|counters) ;;
            continuous-adaptive)
                patch --batch --fuzz=0 -d "$dir" -p1 < "$d/continuous.patch"
                patch --batch --fuzz=0 -d "$dir" -p1 < "$d/continuous-adaptive.patch" ;;
            staged|register|parallel-qo|fp32|compact|small|fused|attention|adaptive|express|continuous)
                patch --batch --fuzz=0 -d "$dir" -p1 < "$d/$name.patch" ;;
            *) echo "Unknown variant $name" >&2; exit 2 ;;
        esac
        case "$v" in
            trace-*) python3 "$d/trace.py" "$dir" ;;
            counters*) python3 docs/validation/profile-forward.py "$dir/src/model.cu" --full-batch 2 ;;
        esac
        ;;
esac
