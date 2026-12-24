"""Scores round 3 by the rules in PREREG.md.   python report4.py results_dir [out_dir]
results_dir holds the codes_r*.jsonl files. Nothing a model wrote is run as code: score4 and redraw use the safe builder."""
import collections,json,math,os,random,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent; T=H.parent; sys.path[:0]=[str(H),str(T)]
where=lambda s:T/'tests/set2' if s=='set2' else H/'tests'/s                    # each folder holds items.jsonl, the drawings (NNN.png) and the true parts (NNN.step)
import score4
FIVE=('slotplate','flange','bushing','angle','step'); PASS=0.75; JOBS=int(os.environ.get('JOBS',4)); N=int(os.environ.get('N',10**9))  # N: only the first drawings, for trying the script
rows=lambda f:[json.loads(x) for x in open(f)]
def mcnemar(a,b):
    """a, b: id -> bool. Only a right, only b right, two-sided exact p."""
    x=sum(a[i] and not b[i] for i in a); y=sum(b[i] and not a[i] for i in a); n=x+y
    return x,y,min(1.0,2*sum(math.comb(n,k) for k in range(min(x,y)+1))/2**n) if n else 1.0
def flips(d,n=100000):
    """Two-sided paired sign-flip test of the mean difference."""
    r=random.Random(0); d=[x for x in d if x]; t=abs(sum(d))
    return (sum(abs(sum(x if r.random()<.5 else -x for x in d))>=t-1e-9 for _ in range(n))+1)/(n+1) if d else 1.0
def wilson(k,n,z=1.96):
    p=k/n; c=p+z*z/2/n; h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n); return f"{(c-h)/(1+z*z/n):.0%} to {(c+h)/(1+z*z/n):.0%}"
def first(j):
    """Index of the first of several answers that agrees with its drawing (views as the standard puts them), else None."""
    import redraw as R; i,texts,png=j
    for k,t in enumerate(texts):
        if t in texts[:k]: continue            # the same answer again: it did not pass before
        try:
            if R.compare(R.B.solid(R.B.program(t)),png,False)['worst']>=PASS: return i,k
        except Exception: pass
    return i,None
def show(name,R,I):
    G=collections.defaultdict(list)
    for r in R:
        x=I[r['id']]; G['all'].append(r); G[x['family']].append(r)
        if 'scan' in x: G['copy '+str(x['scan'])].append(r); G['inch' if x.get('inch') else 'mm'].append(r)
        if 'projection' in x: G[x['projection']+'-angle'].append(r)
    print(f"\n{name}")
    for g,v in G.items():
        n=len(v); k=sum(r['exact'] for r in v)
        print(f"  {g:14s} {n:4d}  exact {k:3d} ({k/n:4.0%}, {wilson(k,n)})  detail {sum(r['detail'] for r in v)/n:6.1%}  built {sum(r['built'] for r in v):3d}  refused {sum(r['why'].startswith('refused') for r in v):3d}")
if __name__=='__main__':
    D=Path(sys.argv[1]); O=Path(sys.argv[2] if len(sys.argv)>2 else D); O.mkdir(exist_ok=True); S,I,C={},{},{}
    for s in ('test4','set2b','test4hub','real1','set2'): I[s]={x['id']:x for x in rows(where(s)/'items.jsonl') if x['id']<N}
    SETS={'test4':'test4','set2b':'set2b','hub':'test4hub','real1':'real1'}
    def get(n,s,f):
        if not f.exists(): print('MISSING',f.name); return
        c=[r for r in rows(f) if r['id']<N]; ids=[r['id'] for r in c]
        if sorted(ids)!=sorted(I[s]): print('NOT COMPLETE',f.name,len(set(ids)),'of',len(I[s])); return
        C[n]={r['id']:r['text'] for r in c}; t=time.time(); S[n]=score4.score(where(s),c,JOBS); (O/f'scores_{n}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in S[n]))
        show(f"{n} on {s} ({sum(r.get('cut_off',False) for r in c)} answers cut off, {time.time()-t:.0f} s)",S[n],I[s])
    get('v2_set2','set2',T/'results/codes_v2_set2.jsonl')
    for v in ('r3','r2'):
        for k,s in SETS.items():
            if (v,k)!=('r2','real1'): get(f'{v}_{k}',s,D/f'codes_{v}_{k}.jsonl')
    ex=lambda n,f=None,s='test4':{r['id']:r['exact'] for r in S[n] if f is None or I[s][r['id']]['family'] in f}
    line=lambda h,ok,t:print(f"{h} {'YES' if ok else 'NO '}  {t}"); print('\nTHE QUESTIONS SET BEFOREHAND')
    if {'r3_test4','r2_test4'}<=set(S):
        a,b=ex('r3_test4',FIVE),ex('r2_test4',FIVE); x,y,p=mcnemar(a,b)
        line('H1',x>y and p<.05,f"five trained types: version 3 {sum(a.values())}, version 2 {sum(b.values())} of {len(a)}; only one right {x} / {y}, p = {p:.2g}")
    if {'r3_set2b','v2_set2'}<=set(S):
        a,b=sum(ex('r3_set2b').values()),sum(ex('v2_set2').values()); line('H2',a>=b-6,f"old types: version 3 on corrected sheets {a}, version 2 on its own sheets {b} of 120; needs at least {b-6}")
    if {'r3_test4','r2_test4'}<=set(S):
        a,b=({r['id']:r['detail'] for r in S[n] if r['family']=='ubracket'} for n in ('r3_test4','r2_test4')); d=[a[i]-b[i] for i in a]; p=flips(d)
        line('H3',sum(d)>0 and p<.05,f"U-bracket, never trained: detail version 3 {sum(a.values())/len(a):.1%}, version 2 {sum(b.values())/len(b):.1%} on {len(a)}, p = {p:.2g}")
    if {'r3_hub','r2_hub'}<=set(S):
        a,b=ex('r3_hub'),ex('r2_hub'); x,y,p=mcnemar(a,b); line('H4',x>y and p<.05,f"hubs: version 3 {sum(a.values())}, version 2 {sum(b.values())} of {len(a)}, p = {p:.2g}")
    P={}
    for k,s in SETS.items():
        f=D/f'codes_r3_{k}_x8.jsonl'
        if k=='hub' or f'r3_{k}' not in S: continue
        if not f.exists(): print('MISSING',f.name); continue
        A=collections.defaultdict(list)
        for r in rows(f):
            if r['id']<N: A[r['id']].append(r['text'])
        if set(A)!=set(I[s]) or {len(v) for v in A.values()}!={8}: print('NOT COMPLETE',f.name); continue
        t=time.time()
        with ProcessPoolExecutor(JOBS) as e: F=dict(e.map(first,[(i,A[i],str(where(s)/f'{i:03d}.png')) for i in A]))
        took=[{'id':i,'text':C[f'r3_{k}'][i] if q is None else A[i][q],'took':q} for i,q in F.items()]; (O/f'codes_r3_{k}_checked.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in took))
        n=f'r3_{k}_checked'; S[n]=score4.score(where(s),took,JOBS); show(f"{n}: first of 8 that passes the redraw check; {sum(q is None for q in F.values())} had none ({time.time()-t:.0f} s)",S[n],I[s])
        P[k]=[q for q in F.values()]
        ok=[r['exact'] for r in S[n] if F[r['id']] is not None]; print(f"  of the {len(ok)} that passed, {sum(ok)} are exact")
    if {'r3_test4_checked','r3_set2b_checked'}<=set(S):
        a={('t',i):v for i,v in ex('r3_test4_checked',FIVE).items()}|{('s',i):v for i,v in ex('r3_set2b_checked').items()}
        b={('t',i):v for i,v in ex('r3_test4',FIVE).items()}|{('s',i):v for i,v in ex('r3_set2b').items()}; x,y,p=mcnemar(a,b)
        line('H5',x>y and p<.05,f"8 tries with the check {sum(a.values())}, one greedy answer {sum(b.values())} of {len(a)}; only one right {x} / {y}, p = {p:.2g}")
