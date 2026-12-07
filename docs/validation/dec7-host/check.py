"""Verify host-only capture post-run and write ordinary replay plans for any real divergence."""
from pathlib import Path
from collections import defaultdict
import re, runpy, struct, sys

capture = Path(sys.argv[1])
common = runpy.run_path(str(Path(__file__).resolve().parent.parent/"dec7-trace/analyze.py"))
public = common["dataset"](Path("/mc/project-data/inputs.bin"))
lookup = {row:i for i,row in enumerate(public)}
assert len(lookup)==len(public)==1024
with open("/mc/project-data/decode_answers.bin","rb") as f:
    n, steps, vocab=struct.unpack("<III",f.read(12))
    assert (n,steps,vocab)==(1024,8,32064)
    lengths=struct.unpack("<1024I",f.read(4096))
    ids=struct.unpack("<8192i",f.read(32768))
schedule, submitted, received = {}, {}, {}
def read_span(words):
    n=next(words)
    return tuple(next(words) for _ in range(n))
for rank in range(8):
    for line in (capture/f"{rank}.txt").read_text().splitlines():
        kind,*payload=line.split()
        x=iter(map(int,payload))
        if kind=="M":
            rid, worker, batch, slot=[next(x) for _ in range(4)]
            key=worker,batch,slot
            assert key not in submitted and not rank
            submitted[key]=rid,read_span(x),read_span(x)
        elif kind=="W":
            batch,slot,initial,prefix=[next(x) for _ in range(4)]
            key=rank,batch,slot
            assert key not in received and initial in (0,1)
            received[key]=initial,prefix,read_span(x),read_span(x),read_span(x)
        else: raise ValueError(kind)
        assert next(x,None) is None
assert len(submitted)==len(received)==1024 and submitted.keys()==received.keys()
assert {x[0] for x in submitted.values()}==set(range(n))
fails=[]
restored=refilled=0
earlier=defaultdict(set)
for key in sorted(received):
    rank,batch,slot=key
    initial,prefix,p,source,generated=received[key]
    rid,q,returned=submitted[key]
    assert p==q and generated and returned
    row=lookup[p]
    expected=ids[steps*row:steps*row+lengths[row]]
    if prefix:
        assert source[:prefix]==p[:prefix] and any(b<batch for b in earlier[rank,source])
        restored+=1
    earlier[rank,p].add(batch)
    refilled+=not initial
    if expected!=returned or generated!=returned:
        position=next((i for i,(a,b) in enumerate(zip(expected,returned)) if a!=b),min(len(expected),len(returned)))
        fails.append((row,position))
        print("divergence",row,position,"rank/batch/slot",key,"prefix",prefix,
              "prefix source",lookup.get(source),"worker tokens",generated,"submitted",returned,"expected",expected)
    schedule.setdefault((rank,batch),[[],[]])[1-initial].append(p)
metric=(capture/"eval.log").read_text()
official=int(re.search(r"Mismatched requests: (\d+)/1024",metric)[1])
print("requests",len(received),"batches",len(schedule),"refills",refilled,"restores",restored,
      "worker/root/answer differences",len(fails),"official mismatches",official)
if fails or official:
    for rank in range(8):
        with (capture/f"{rank}.plan").open("w") as f:
            for (r,b),(a,z) in schedule.items():
                if r!=rank: continue
                print(len(a),len(z),file=f)
                for p in a+z: print(len(p),*p,file=f)
    (capture/"affected.txt").write_text("".join(f"{i} {j}\n" for i,j in fails))

if len(sys.argv)>2:
    focus=int(sys.argv[2])
    keys={lookup[r[2]]:k for k,r in received.items()}
    def shape(row):
        k=keys[row]
        initial,restored,p,source,output=received[k]
        group=[r for t,r in received.items() if t[:2]==k[:2]]
        if initial:
            forwards=[len(r[2])-r[1] for r in group if r[0]]
        else:
            forwards=[1 for r in group if r[0] and len(r[4])>2]
            forwards.extend(len(r[2])-r[1] for r in group if not r[0])
        return (k,initial,len(forwards),sum(forwards),restored,lookup.get(source),output[0])
    print("focus tuple (rank/batch/slot, initial, group width, packed rows, reused, producer, first token)")
    target=shape(focus)
    print("focus",focus,target)
    if target[-2] is not None:
        print("producer",target[-2],shape(target[-2]))
