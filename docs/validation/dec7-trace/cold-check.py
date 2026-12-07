"""Adapt the existing graph reentry fixture to the original eligible widths on the combined sources."""
from pathlib import Path
import sys

out = Path(sys.argv[1])
existing = Path('docs/validation/goal-kv')
driver = (existing/'graph-reentry.cu').read_text()
driver = driver.replace('fixture_graphs!=16','fixture_graphs!=5').replace('all sixteen bounded shapes','the five release widths')
last = '        run(model,2,941,16,4,0xff);'
assert driver.count(last) == 1
driver = driver.replace(last, last + '''
        run(model,4,1831,8,4,0x55);
        setenv("MC_BATCH_SIZE","3",1);
        run(model,5,2401,3,5,0xff);
        setenv("MC_BATCH_SIZE","16",1);
        run(model,1,451,3,4,0xff);''')
(out/'driver.cu').write_text(driver)
runner = (existing/'graph-reentry.sh').read_text()
def swap(a,b):
    global runner
    assert runner.count(a) == 1, a
    runner = runner.replace(a,b)
swap('root="$PWD/obj/validation"', 'root="$PWD/obj/validation"\nsource_dir="$root/dec7/combo-cold"')
swap('$root/goal-kv/reentry-', '$source_dir/reentry-')
swap('$root/round-four/goal-dn-graphs', '$source_dir')
swap('$root/round-four/goal-densenorm', '$root/dec7/combo')
swap("if sys.argv[2]=='graph':", '''replace('        if (graph_storage && longest <= 64) {',
    '        std::fprintf(stderr,"choice %zu %zu %d\\\\n", tokens.size(), longest, int(graph_storage && longest <= 64));\\n        if (graph_storage && longest <= 64) {')
if sys.argv[2]=='graph':''')
swap('docs/validation/goal-kv/graph-reentry.cu', '"$source_dir/driver.cu"')
swap('    mpirun --bind-to', '''    mkfifo "$localdir/logits.fifo"
    sha256sum "$localdir/logits.fifo" | cut -d' ' -f1 > "$localdir/digest" &
    hasher=$!
    mpirun --bind-to''')
swap('"$localdir/logits.bin"', '"$localdir/logits.fifo"')
swap('    cat "$localdir/run.log"', '''    wait "$hasher"
    rg 'constructor recorded|case [0-9]+ requests ' "$localdir/run.log"
    rg '^choice' "$localdir/run.log" > "$localdir/choices"
    rm "$localdir/logits.fifo" "$localdir/test"''')
swap('python3 docs/validation/goal-kv/compare-reentry.py "$out"', '''cmp "$out/densenorm/digest" "$out/graph/digest"
cmp "$out/densenorm/outputs" "$out/graph/outputs"
cmp "$out/densenorm/choices" "$out/graph/choices"
cat "$out/graph/digest"''')
(out/'reentry.sh').write_text(runner)
