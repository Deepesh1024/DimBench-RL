"""Scores answers on test4 or set2 without running them as code.   python score4.py ../test4 codes.jsonl [out.jsonl]"""
import json,math,sys,collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
def stock(x):
    a,b,c=x['bbox']
    return a*b*c if x['family'] not in ('flange','hub','bushing','shaft') else math.pi/4*(a*a*c if x['family'] in ('flange','hub') else a*b*b)
def one(j):
    x,text,step=j; import cadquery as cq, part4 as B; from solids import overlap
    r={'id':x['id'],'family':x['family'],'detail':0.0,'exact':False,'built':False,'why':''}
    corner=lambda q:(lambda b:q.translate(cq.Vector(-b.xmin,-b.ymin,-b.zmin)))(q.BoundingBox())
    try: s=corner(B.solid(B.program(text)))
    except B.Refused as e: return dict(r,why='refused: '+str(e))
    except Exception as e: return dict(r,why='geometry: '+type(e).__name__)
    t=corner(cq.importers.importStep(step).val()); vs,vt=s.Volume(),t.Volume(); c=overlap(s,t,vs,vt,max(x['bbox']))[1]; b,e=s.BoundingBox(),t.BoundingBox()
    wrong=max(0.0,vs+vt-2*c); d=max(0.0,min(1.0,1-wrong/min(stock(x)-vt,vt)))
    return dict(r,built=True,detail=d,exact=wrong<1e-4*vt,size_ok=all(abs(p-q)<=0.01*q+0.05 for p,q in zip((b.xlen,b.ylen,b.zlen),(e.xlen,e.ylen,e.zlen))))
def score(folder,codes,jobs=4):
    T=Path(folder); I={x['id']:x for x in map(json.loads,open(T/'items.jsonl'))}
    with ProcessPoolExecutor(jobs) as ex: return list(ex.map(one,[(I[r['id']],r['text'],str(T/f"{r['id']:03d}.step")) for r in codes],chunksize=4))
if __name__=='__main__':
    R=score(sys.argv[1],[json.loads(x) for x in open(sys.argv[2])]); G=collections.defaultdict(list)
    for r in R: G[r['family']].append(r); G['all'].append(r)
    for f,v in G.items(): print(f"{f:10s} {len(v):4d}  built {sum(r['built'] for r in v)/len(v):4.0%}  size ok {sum(r.get('size_ok',False) for r in v)/len(v):4.0%}  detail {sum(r['detail'] for r in v)/len(v):6.1%}  exact {sum(r['exact'] for r in v)}")
    if len(sys.argv)>3: Path(sys.argv[3]).write_text(''.join(json.dumps(r)+'\n' for r in R))
