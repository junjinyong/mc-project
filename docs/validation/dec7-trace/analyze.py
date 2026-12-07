"""Verify the actual online path, write an offline replay plan or compare per-layer routes on replay."""
from array import array
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import struct


def words(path):
    return [line.split() for line in path.read_text().splitlines()]


def key(values):
    h=14695981039346656037
    for x in values:
        h=((h ^ x)*1099511628211) & ((1<<64)-1)
    return h


def dataset(path):
    with path.open("rb") as f:
        count, maxlen=struct.unpack("<II",f.read(8))
        rows=[]
        for _ in range(count):
            n=struct.unpack("<I",f.read(4))[0]
            assert 0<n<=maxlen
            rows.append(struct.unpack(f"<{n}i",f.read(4*n)))
        return rows


def collect(path):
    macros={}
    details={}
    for rank in range(8):
        events=[]
        groups=defaultdict(list)
        for k,*fields in words(path/f"{rank}-events.txt"):
            batch,slot,a,b,x,y=map(int,fields)
            events.append((k,batch,slot,a,b,x,y))
            if k=="F":
                groups[a].append((batch,slot,b,x))
        routes=array("I")
        with (path/f"{rank}-routes.bin").open("rb") as f: routes.frombytes(f.read())
        offset=0
        batches={}
        for f,rows in groups.items():
            w=sum(n for _,_,n,_ in rows)
            sels=[]
            for layer in range(32):
                val=sorted(routes[offset:offset+w])
                offset+=w
                if len(val)!=w or any((v>>8)!=i for i,v in enumerate(val)):
                    raise ValueError(f"router trace truncated or out of sequence, rank={rank} forward={f}")
                sels.append(bytes(v&255 for v in val))
            batches[f]=(rows,sels)
        assert offset==len(routes)
        macros[rank]=events
        details[rank]=batches
    return macros,details


def compare(source, other):
    ev,detail=collect(source)
    rev,routes=collect(other)
    total=forward=layers=differ=0
    first=None
    eventcounts=Counter()
    for rank in range(8):
        for kind in "APFTW":
            a=[x for x in ev[rank] if x[0]==kind]
            b=[x for x in rev[rank] if x[0]==kind]
            eventcounts[kind]+=sum(x!=y for x,y in zip(a,b))+abs(len(a)-len(b))
        for idx,(rows,values) in detail[rank].items():
            otherrows,othervals=routes[rank][idx]
            if rows!=otherrows:
                raise ValueError(f"replay shape differs on rank {rank} forward {idx}")
            forward+=1
            for layer,(x,y) in enumerate(zip(values,othervals)):
                total+=len(x)
                layers+=1
                if x!=y:
                    counts=sum(a!=b for a,b in zip(x,y))
                    differ+=counts
                    if first is None: first=(rank,idx,layer,next(j for j in range(len(x)) if x[j]!=y[j]))
    print("replayed",sum(1 for x in ev.values() for e in x if e[0]=="A"),"requests",forward,"forwards",layers,
          "layer-calls",total,"per-token expert pairs; route differences",differ,"first",first)
    print("event differences",dict(eventcounts))
    return not any(eventcounts.values()) and differ==0


def analyze(path, focus=None, keep_raw=False):
    dispatch={tuple(map(int,r[:3])):int(r[3]) for r in words(path/"0-assignments.txt")}
    prompts={int(r[0]):tuple(map(int,r[1:])) for r in words(path/"0-inputs.txt")}
    submitted={int(r[0]):r[1:] for r in words(path/"0-results.txt")}
    assert len(dispatch)==len(prompts)==len(submitted)==1024
    source=dataset(Path("/mc/project-data/inputs.bin"))
    source_ids=defaultdict(list)
    for i,p in enumerate(source): source_ids[p].append(i)
    answer=Path("/mc/project-data/decode_answers.bin")
    with answer.open("rb") as f:
        rows,steps,vocab=struct.unpack("<III",f.read(12))
        assert rows==1024 and steps==8 and vocab==32064
        lengths=struct.unpack(f"<{rows}I",f.read(4*rows))
        tokens=struct.unpack(f"<{rows*steps}i",f.read(4*rows*steps))
    events,detail=collect(path)
    failures=Counter(); nrequests=refilled=restores=totalroutes=0
    raw=path/"0-first.bin"
    if raw.exists(): assert raw.stat().st_size==1024*vocab*4
    for rank,sequence in events.items():
        admitted={}
        planned=defaultdict(lambda: [[],[]])
        origins={}
        byslot={}
        for k,batch,slot,a,b,x,y in sequence:
            ident=(rank,batch,slot)
            if k=="A":
                rid=dispatch[ident]
                p=prompts[rid]
                assert key(p)==x and len(p)==b and a in (0,1)
                admitted[batch,slot]=rid
                byslot[batch,slot]=p
                planned[batch][int(not a)].append(p)
                refilled+=not a
            elif k=="P":
                origins[batch,slot]=(a,x)
                restores+=1
            elif k=="W":
                rid=admitted[batch,slot]
                out=submitted[rid]
                checksum,tok1,tok2=map(int,out[:3])
                ids=tuple(map(int,out[5:]))
                assert a==tok1 and b==tok2 and x==checksum and key(ids)==y
            elif k=="T":
                rid=admitted[batch,slot]
                ids=tuple(map(int,submitted[rid][5:]))
                assert ids[0]==a and len(ids)==b
                nrequests+=1
                p=byslot[batch,slot]
                public=source_ids[p]
                if not any(len(ids)==lengths[j] and ids==tokens[steps*j:steps*j+len(ids)] for j in public):
                    failures["official_tokens"]+=1
                    print("token mismatch public rows",public,"rank/batch/slot",ident,"tokens",ids)
                    if raw.exists():
                        with raw.open("rb") as f:
                            f.seek(rid*vocab*4)
                            (path/f"divergent-{rid}.bin").write_bytes(f.read(vocab*4))
                failures["submitted_argmax"]+=int(submitted[rid][1])!=ids[0]
                if focus is not None and focus in public:
                    print("focused public row",focus,"rank/batch/slot",ident,"prefix",origins.get((batch,slot)),
                          "result",submitted[rid][:5],"tokens",ids)
            elif k!="F": raise ValueError(k)
        with (path/f"{rank}.plan").open("w") as output:
            for batch in sorted(planned):
                first,extra=planned[batch]
                print(len(first),len(extra),file=output)
                for prompt in first+extra: print(len(prompt),*prompt,file=output)
        for rows,sels in detail[rank].values(): totalroutes+=sum(map(len,sels))
    print("validated worker-to-submission first-logit checksums, top two & token sequences",nrequests,
          "late",refilled,"restored",restores,"per-layer expert pairs",totalroutes,"disagreements",dict(failures))
    assert nrequests==1024
    if raw.exists() and not keep_raw:
        print("full first-logit file SHA256",hashlib.file_digest(raw.open("rb"),"sha256").hexdigest())
        raw.unlink()
    return failures


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path)
    p.add_argument("--replay",type=Path)
    p.add_argument("--public-row",type=int)
    p.add_argument("--retain-raw",action="store_true")
    args=p.parse_args()
    if args.replay:
        if not compare(args.capture,args.replay): raise SystemExit(1)
    else:
        analyze(args.capture,args.public_row,args.retain_raw)
