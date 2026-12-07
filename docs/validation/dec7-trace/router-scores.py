"""Replay two measured group shapes with identical kernels and extract the first raw router scores that split."""
import argparse
from array import array
from pathlib import Path
import shutil
import struct

from analyze import collect, dataset, key, words


def target(path,rid,layer,pos):
    public=dataset(Path('/mc/project-data/inputs.bin'))
    events,detail=collect(path)
    found=[]
    for rank,ev in events.items():
        for k,b,s,a,length,h,_ in ev:
            if k!='A' or h!=key(public[rid]):continue
            restore=next((t[3] for t in ev if t[:3]==('P',b,s)),0)
            assert pos>=restore, "choose a newly computed token"
            offset=0
            for idx,(group,columns) in detail[rank].items():
                total=sum(x[2] for x in group)
                within=0
                for batch,slot,n,step in group:
                    if (b,s,0)==(batch,slot,step):
                        row=within+pos-restore
                        found.append((rank,idx,total,row,offset+layer*total,columns[layer][row],restore))
                    within+=n
                offset+=32*total
    assert len(found)==1,found
    return found[0]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','extract'])
    p.add_argument('work',type=Path)
    p.add_argument('sources',nargs=2,type=Path)
    p.add_argument('row',type=int);p.add_argument('layer',type=int);p.add_argument('position',type=int)
    args=p.parse_args()
    score_rows=[]
    for i,source in enumerate(args.sources):
        rank,forward,width,row,start,choice,restore=target(source,args.row,args.layer,args.position)
        d=args.work/f'arm{i}'
        if args.action=='prepare':
            d.mkdir()
            shutil.copyfile(source/f'{rank}.plan',d/'0.plan')
            print(source.name,'replay original worker',rank,'forward',forward,'rows',width,'target offset',row,'restored',restore)
            continue
        with (d/'0-routes.bin').open('rb') as f:
            f.seek(start*4); segment=array('I');segment.fromfile(f,width)
        ordinal=next(j for j,x in enumerate(segment) if x>>8==row)
        assert (segment[ordinal]&255)==choice, "cannot reproduce recorded expert pair"
        loc=start+ordinal
        with (d/'0-routes.bin.raw').open('rb') as f:
            f.seek(loc*16*4); scores=struct.unpack('<16f',f.read(16*4))
        print('source',source.name,'rank',rank,'rows',width,'row',row,'selected',choice>>4,choice&15,
              'scores',*[f'{x:.9g}' for x in scores])
        score_rows.append(scores)
    if score_rows:
        print('maximum raw logit difference',max(abs(x-y) for x,y in zip(*score_rows)))
        for d in (args.work/'arm0',args.work/'arm1'):
            (d/'0-routes.bin.raw').unlink()

if __name__=='__main__':main()
