#!/usr/bin/env bash
# Verify the normal build against its official frozen scorer. Add --skip-build for a read-only check.
set -euo pipefail
snapshot=${1:?pass the frozen source and executable directory}
label=${2:?pass the scorer label from dec7-scores.tsv}
if (( $# > 3 )) || [[ -n ${3:-} && ${3:-} != --skip-build ]]; then
    echo "Usage: $0 SNAPSHOT SCORER_LABEL [--skip-build]" >&2
    exit 2
fi
expected=$(awk -F '\t' -v build="$label" '$5 == build {print $6}' docs/validation/dec7-scores.tsv | sort -u)
[[ "$expected" =~ ^[[:xdigit:]]{64}$ ]]
printf '%s  %s/main\n' "$expected" "$snapshot" | sha256sum --check
cmp Makefile "$snapshot/Makefile"
cmp run.sh "$snapshot/run.sh"
diff -qr include "$snapshot/include"
diff -qr src "$snapshot/src"
if [[ ${3:-} != --skip-build ]]; then
    : "${SLURM_JOB_ID:?build on a compute node}"
    make -B -j6
fi
sha256sum main "$snapshot/main"
python3 - "$snapshot/main" <<'PY'
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

# nvcc embeds the build-location hash in this exact part of a source-specific
# anonymous namespace. Retain the TU name, second hash, function and template arguments.
build_id = re.compile(rb"(?<=_GLOBAL__N__)[0-9a-f]{8}(?=_(?:8_(?:layer|model)|9_tensor)_cu_[0-9a-f]{8})")
function = re.compile(rb"Function\s*:\s*(\S+)")
instruction = re.compile(rb"/\* 0x([0-9a-fA-F]{16}) \*/")

def host_sections(executable):
    listing = subprocess.check_output(["objdump", "-h", executable], text=True)
    sections = {}
    with open(executable, "rb") as binary:
        for line in listing.splitlines():
            fields = line.split()
            if len(fields) < 6 or not fields[0].isdigit() or fields[1] not in (".text", ".rodata"):
                continue
            size = int(fields[2], 16)
            binary.seek(int(fields[5], 16))
            data = binary.read(size)
            if size == 0 or len(data) != size:
                raise ValueError(f"Missing section bytes for {fields[1]}")
            sections[fields[1]] = data
    return sections[".text"], sections[".rodata"]

def machine_code(executable):
    host, constants = host_sections(executable)
    assembly = subprocess.check_output(["/usr/local/cuda/bin/cuobjdump", "--dump-sass", executable])
    names, programs = {}, {}
    current = None
    for line in assembly.splitlines():
        match = function.search(line)
        if match:
            original = match[1]
            current = build_id.sub(b"00000000", original)
            if current in programs:
                raise ValueError(f"Duplicate canonical GPU function {current!r}")
            names[original] = current
            programs[current] = bytearray()
        elif current is not None:
            word = instruction.search(line)
            if word:
                programs[current].extend(bytes.fromhex(word[1].decode("ascii")))
    if not programs or not all(programs.values()):
        raise ValueError("Missing CUDA instruction words")
    # Normalize only entire NUL-delimited GPU registration names. All surrounding
    # constant bytes, string data, padding, offsets and symbol lengths stay exact.
    constants = b"\0".join(names.get(s, s) for s in constants.split(b"\0"))
    digest = sha256()
    for symbol, code in sorted(programs.items()):
        digest.update(symbol + b"\0" + sha256(code).digest())
    print(executable, "host-text", sha256(host).hexdigest(), "rodata", sha256(constants).hexdigest(),
          "GPU functions", len(programs), "64-bit instruction/control words",
          sum(map(len, programs.values())) // 8, "named SASS", digest.hexdigest())
    return host, constants, programs

normal = machine_code("./main")
frozen = machine_code(str(Path(sys.argv[1])))
for label, left, right in zip(("host .text", "host .rodata", "named CUDA instructions"), normal, frozen):
    if left != right:
        raise SystemExit(f"Mismatch in {label}")
PY
