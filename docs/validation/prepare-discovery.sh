#!/bin/bash
# Prepare the diagnostic source from the frozen implementation. Build on Slurm.
set -euo pipefail
variant=${1:?use base, prefix, shadow, unroll, trace-base, trace-prefix, or counters}
case "$variant" in base|prefix|shadow|unroll|trace-base|trace-prefix|counters) ;; *) exit 2 ;; esac
dest=${2:-obj/validation/discovery/$variant}
mkdir -p "$dest"
git archive 4adcac6 Makefile src include run.sh | tar -x -C "$dest"
apply() { patch --batch --fuzz=0 -d "$dest" -p1 < "docs/validation/$1.patch"; }
case "$variant" in
    prefix|shadow|trace-prefix) apply discovery-prefix ;;
    unroll) apply discovery-unroll ;;
    counters) python3 docs/validation/profile-forward.py "$dest/src/model.cu" --full-batch 2 ;;
esac
if [[ $variant == shadow ]]; then
    # Keep the lookup and history lifetime. Recompute every prompt row.
    sed -i '/for (std::size_t l=0; l<caches.size(); ++l)/,/tokens.erase(tokens.begin(), tokens.begin()+best);/c\        (void)copies;' "$dest/src/model.cu"
fi
if [[ $variant == trace-* ]]; then
    apply worker-trace
    cp docs/validation/worker-trace.h "$dest/include/"
    if [[ $variant == trace-prefix ]]; then
        sed -i '/history.restore(input, caches, copies);/a\        trace::mark("reuse", requests.size(), prompts[requests.size()].size()-input.size(), prompts[requests.size()].size());' "$dest/src/model.cu"
    fi
fi
touch "$dest"/src/{model,tensor}.cu "$dest/src/main.cpp"
