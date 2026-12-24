"""Makes and checks the sheets.   python make4.py train 6250 out_dir     python make4.py test 240 out_dir

train: five types, seeds from 84,000,000, webp with the program. test: the same five and the U-bracket that is never trained on, seeds from
83,000,000, png with the true solid as STEP. Each program is built with the safe builder and must give the part that was drawn. Can be
stopped and started again: finished sheets are kept.
"""
import json,os,random,sys,time,collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
SEED={'train':84_000_000,'test':83_000_000,'hub':85_000_000,'hubtest':86_000_000}; FAM=['slotplate','flange','bushing','angle','step','ubracket']

def one(job):
    split,i,out=job; out=Path(out); meta=out/'meta'/f'{i:05d}.json'
    if meta.exists(): return json.loads(meta.read_text())
    import cadquery as cq, gen4 as G, part4 as B
    fam='hub' if split.startswith('hub') else FAM[i%(5 if split=='train' else 6)]; r=random.Random(SEED[split]+i); why={}
    for _ in range(5):
        p,solid,code,img,proj,c=G.make(fam,r,why=why)
        try: b=B.solid(code)
        except Exception as e: why['program fails']=why.get('program fails',0)+1; continue
        va,vb=solid.Volume(),b.Volume(); bb,cc=solid.BoundingBox(),b.BoundingBox()
        if abs(va-vb)>1e-4*va or abs(solid.intersect(b).Volume()-va)>1e-4*va or max(abs(getattr(bb,k)-getattr(cc,k)) for k in ('xmin','xmax','ymin','ymax','zmin','zmax'))>1e-3:
            why['program differs']=why.get('program differs',0)+1; continue
        break
    else: raise RuntimeError(f'{split} {i} {fam} {why}')
    if split in ('train','hub'): img.save(out/f'{i:05d}.webp',quality=88)
    else: img.save(out/f'{i:03d}.png'); cq.exporters.export(cq.Workplane(obj=solid),str(out/f'{i:03d}.step'))
    why.pop('which',None)
    x={'id':i,'family':fam,'program':code,'inch':p.u.inch,'how':p.how,'scan':c.scan,'projection':proj,'volume':va,'bbox':[bb.xlen,bb.ylen,bb.zlen],
       'section':'"A' in str(0) or bool(getattr(p,'_',False)),'redone':sum(why.values())}
    x.pop('section'); meta.write_text(json.dumps(x)); return x
if __name__=='__main__':
    # python make4.py part train 0 1500 out_dir  makes only those sheets; a fresh program for each part keeps the memory low
    if sys.argv[1]=='part':
        split,i,k,out=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; (Path(out)/'meta').mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(int(os.environ.get('JOBS',4))) as ex: print('part',i,k,len(list(ex.map(one,[(split,j,out) for j in range(i,k)],chunksize=5))),flush=True)
        sys.exit()
    split,n,out=sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]); (out/'meta').mkdir(parents=True,exist_ok=True); t=time.time()
    have=len(list((out/'meta').glob('*.json'))); rows=[]
    with ProcessPoolExecutor(int(os.environ.get('JOBS',4))) as ex:
        for k,x in enumerate(ex.map(one,[(split,i,str(out)) for i in range(n)],chunksize=5)):
            rows.append(x)
            if k%250==249: print(k+1,'sheets',round(time.time()-t),'s',flush=True)
    (out/'items.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    C=collections.Counter(x['family'] for x in rows); print(len(rows),'sheets;',dict(C),'; inch',sum(x['inch'] for x in rows),'; copies',dict(collections.Counter(x['scan'] for x in rows)),'; redone',sum(x['redone'] for x in rows),';',round(time.time()-t),'s')
