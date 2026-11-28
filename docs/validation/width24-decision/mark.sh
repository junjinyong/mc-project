#!/usr/bin/env bash
# Prepare a dedicated CUDA Graph capture tree at the chosen width.
set -euo pipefail
source_tree=${1:?source snapshot}
dest=${2:?new diagnostic directory}
width=${3:?16 or 24}
[[ "$width" == 16 || "$width" == 24 ]]
test ! -e "$dest"
cp -a "$source_tree" "$dest"
python3 -B docs/validation/decode-first/mark.py "$dest"
if [[ "$width" == 24 ]]; then
    sed -i -e 's/plans_\[16\] != nullptr/plans_[24] != nullptr/' \
        -e 's/group.size()==16/group.size()==24/' "$dest/src/model.cu"
fi
