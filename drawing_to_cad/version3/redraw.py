"""Does a part agree with its drawing? Checked by rule, without knowing the right answer and without a GPU.

The part is built from the model's program and its front, top and side views are computed. Each view is laid over the drawing at every
place, in one common scale, and every line of the view must lie on ink. A line that is not on the drawing means that the part is wrong.
The scale is not read from the sheet but tried: it must be the same for all views, and the sizes in the program must give it.
"""
import json,math,sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.fft import irfft2,rfft2,next_fast_len
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H),str(H.parent)]
import cadquery as cq
import part4 as B
from sheets4 import View4


def ink(path):
    from PIL import Image
    g=np.asarray(Image.open(path).convert('L')).astype(float)
    back=nd.uniform_filter(nd.maximum_filter(g[::4,::4],9),15)            # paper brightness, for scans with shade
    back=np.kron(back,np.ones((4,4)))[:g.shape[0],:g.shape[1]]
    if back.shape!=g.shape: back=np.pad(back,[(0,g.shape[0]-back.shape[0]),(0,g.shape[1]-back.shape[1])],mode='edge')
    return g<back-55


def edges(solid):
    """Visible lines of each view as point lists in mm. top_m: the mirrored plan view of our old first-angle sheets."""
    w=cq.Workplane(obj=solid); out={}
    for name,v in (('front',View4((0,-1,0),(1,0,0))),('top',View4((0,0,1),(1,0,0))),('right',View4((1,0,0),(0,1,0))),('left',View4((-1,0,0),(0,-1,0)))):
        L=[np.array(e) for e in v.lines(w)['visible']]; L=[e for e in L if np.hypot(*np.diff(e,axis=0).T).sum()>1e-3]
        lo=np.min([e.min(0) for e in L],axis=0); out[name]=[e-lo for e in L]
    # The front view cut open along the middle, as bushings and flanges are often drawn. Only when it has the same outline box.
    b=solid.BoundingBox(); W=np.max([e.max(0) for e in out['front']],axis=0)
    try:
        half=solid.intersect(cq.Solid.makeBox(b.xlen+2,b.ylen,b.zlen+2,cq.Vector(b.xmin-1,(b.ymin+b.ymax)/2,b.zmin-1)))
        L=[np.array(e) for e in View4((0,-1,0),(1,0,0)).lines(cq.Workplane(obj=half))['visible']]; L=[e for e in L if np.hypot(*np.diff(e,axis=0).T).sum()>1e-3]
        lo=np.min([e.min(0) for e in L],axis=0); L=[e-lo for e in L]
        if np.abs(np.max([e.max(0) for e in L],axis=0)-W).max()<1e-3*max(W): out['front_cut']=L
    except Exception: pass
    h=max(e[:,1].max() for e in out['top']); out['top_m']=[np.c_[e[:,0],h-e[:,1]] for e in out['top']]
    return out


def dense(e,s,step=1.0):
    """Points along a line every `step` pixels, y down."""
    q=e*s; d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]; n=max(2,int(d[-1]/step)+1); t=np.linspace(0,d[-1],n)
    return np.c_[np.interp(t,d,q[:,0]),-np.interp(t,d,q[:,1])]


class Sheet:
    def __init__(self,path):
        self.ink=ink(path); self.h,self.w=self.ink.shape
        self.far=nd.distance_transform_edt(~self.ink)                      # distance to the nearest ink
        small=self.ink[:self.h//2*2,:self.w//2*2].reshape(self.h//2,2,self.w//2,2).any((1,3)); self.small=nd.binary_dilation(small)
        self.shape=[next_fast_len(k) for k in self.small.shape]; self.F=rfft2(self.small.astype(np.float32),self.shape)

    def place(self,E,s,top=3):
        """Best places of a view at scale s (pixels per mm): share of its lines on ink, on the half-size sheet."""
        P=np.concatenate([dense(e,s/2,1.0) for e in E]); P-=P.min(0); hw=P.max(0)
        if hw[0]>=self.small.shape[1]-4 or hw[1]>=self.small.shape[0]-4: return []
        T=np.zeros(self.shape,np.float32); i=np.round(P).astype(int); T[i[:,1],i[:,0]]=1; n=T.sum()
        C=irfft2(self.F*np.conj(rfft2(T)),self.shape)[:self.small.shape[0]-int(hw[1]),:self.small.shape[1]-int(hw[0])]/n
        R=[]
        for _ in range(top):
            y,x=np.unravel_index(C.argmax(),C.shape); R.append((float(C[y,x]),x*2,y*2)); C[max(0,y-6):y+7,max(0,x-6):x+7]=0
        return R


def straight(path):
    """The drawing with its skew taken out: the angle at which the long lines fill the fewest rows."""
    from PIL import Image
    img=Image.open(path).convert('RGB'); a=ink(path); ys,xs=np.nonzero(a[::1]); best=(0,-1)
    if len(ys)>150000: k=np.random.default_rng(0).choice(len(ys),150000,replace=False); ys,xs=ys[k],xs[k]
    for grid in (np.arange(-2,2.01,0.2),None):
        if grid is None: grid=np.arange(best[0]-0.2,best[0]+0.21,0.04)
        for d in grid:
            t=math.radians(d); h=np.bincount(np.round(ys*math.cos(t)-xs*math.sin(t)+100).astype(int).clip(0)); v=float((h.astype(float)**2).sum())
            if v>best[1]: best=(d,v)
    if abs(best[0])<0.05: return img,0.0
    return img.rotate(best[0],resample=Image.BICUBIC,fillcolor=img.getpixel((2,2))),best[0]


def share(sheet,E,s,x,y,tol=1.6):
    """Per line: how much of it lies on ink."""
    out=[]
    lo=np.min([dense(e,s).min(0) for e in E],axis=0)
    for e in E:
        p=dense(e,s)-lo+(x,y); i=np.round(p).astype(int); i[:,0]=i[:,0].clip(0,sheet.w-1); i[:,1]=i[:,1].clip(0,sheet.h-1)
        out.append((float((sheet.far[i[:,1],i[:,0]]<=tol).mean()),len(p)))
    return out


def settle(sheet,E,s,x,y):
    """Best place near (x, y) at scale s: smallest mean distance to ink, cut off at 4 pixels."""
    P=np.concatenate([dense(e,s,2.0) for e in E]); P-=P.min(0); far=np.minimum(sheet.far,4); best=(9,x,y)
    for r,st in ((6,2),(2,1)):
        _,bx,by=best
        for dx in range(-r,r+1,st):
            for dy in range(-r,r+1,st):
                i=np.round(P+(bx+dx,by+dy)).astype(int); i[:,0]=i[:,0].clip(0,sheet.w-1); i[:,1]=i[:,1].clip(0,sheet.h-1); v=float(far[i[:,1],i[:,0]].mean())
                if v<best[0]: best=(v,bx+dx,by+dy)
    return best


def compare(solid,path,mirrored=True):
    """{ok-measure and what was found}. mirrored: also accept the plan view of our old first-angle sheets."""
    import tempfile,os
    img,skew=straight(path)
    with tempfile.NamedTemporaryFile(suffix='.png') as f: img.save(f.name); S=Sheet(f.name)
    E=edges(solid); size={k:np.max([e.max(0) for e in v],axis=0) for k,v in E.items()}; L={k:sum(np.hypot(*np.diff(e,axis=0).T).sum() for e in v) for k,v in E.items()}
    b=solid.BoundingBox(); tops=['top']+(['top_m'] if mirrored else []); W=max(size['front'][0],1e-6); s0,s1=110/max(W,size['top'][1]),1050/max(W,1e-6); best=(-9,)
    for s in np.geomspace(s0,max(s1,s0*1.5),int(math.log(max(s1/s0,1.5))/0.011)):
        A={k:S.place(E[k],s,4) for k in ['front','right','left']+tops}
        for f in A['front']:
            v,use=L['front']*s*(f[0]-0.7),{'front':f}
            for grp,ax in ((tops,1),(('right','left'),2)):
                # in line with the front view, and next to it: a view cannot lie on another one
                apart=lambda k,q: q[3-ax]>=f[3-ax]+size['front'][2-ax]*s-3 or q[3-ax]+size[k][2-ax]*s<=f[3-ax]+3
                c=[(L[k]*s*(q[0]-0.7),k,q) for k in grp for q in A[k] if abs(q[ax]-f[ax])<=8 and apart(k,q)]
                if c and max(c)[0]>0:
                    g=max(c); v+=g[0]; use[g[1]]=g[2]
                    other=[q for q in c if q[1]!=g[1] and q[0]>0]
                    if other: use['or '+g[1]]=(max(other)[1],max(other)[2])
            if v>best[0]: best=(v,s,use)
    if len(best)<3: return {'worst':0.0,'missing':1.0,'views':[],'scale':0,'skew':skew}
    _,s,use=best; fine=(9,); second={k[3:]:v for k,v in use.items() if k.startswith('or ')}; use={k:v for k,v in use.items() if not k.startswith('or ')}
    for q in s*(1+np.arange(-0.008,0.0081,0.001)):
        t=0; at={}
        for k,(_,x,y) in use.items(): m=settle(S,E[k],q,x,y); at[k]=m[1:]; t+=m[0]*L[k]
        t/=sum(L[k] for k in use)
        if t<fine[0]: fine=(t,q,at)
    _,s,at=fine; R={k:share(S,E[k],s,*at[k]) for k in use}
    lost=lambda v: sum((1-h)*n for h,n in v)/sum(n for _,n in v)
    for k,(k2,(_,x,y)) in second.items():                                   # left or right side view, plan view mirrored or not: the one that fits better
        _,x,y=settle(S,E[k2],s,x,y); v=share(S,E[k2],s,x,y)
        if lost(v)<lost(R[k]): del R[k],at[k]; R[k2]=v; at[k2]=(x,y)
    if 'front_cut' in E:                                                    # cut open or not: the one that fits better
        _,x,y=settle(S,E['front_cut'],s,*at['front']); v=share(S,E['front_cut'],s,x,y)
        if lost(v)<lost(R['front']): del R['front'],at['front']; R['front_cut']=v; at['front_cut']=(x,y)
    use=R
    big=[(h,k,n) for k,v in R.items() for h,n in v if n>=9]; n=sum(q[2] for q in big)
    return {'worst':min(q[0] for q in big),'missing':sum((1-h)*m for h,_,m in big)/n,'views':sorted(use),'scale':float(s),'skew':float(skew),'at':at,'bad':[(round(h,2),k,m) for h,k,m in big if h<0.8][:8]}


def circles(solid,view):
    """(x, y, radius) in mm of the full circles in a view, from its lower left corner."""
    out=[]
    for e in edges(solid)[view]:
        if np.hypot(*(e[0]-e[-1]))>1e-3 or len(e)<20: continue
        c=(e.max(0)+e.min(0))/2; r=np.hypot(*(e-c).T)
        if r.std()<0.01*r.mean()+1e-4: out.append((c[0],c[1],float(r.mean())))
    return out


def unexplained(solid,path,found,least=6):
    """Full circles on the drawing, inside the front and plan view, that the part does not have. found: the result of compare."""
    img,_=straight(path); a=np.asarray(img.convert('L')); import tempfile
    with tempfile.NamedTemporaryFile(suffix='.png') as f: img.save(f.name); I=ink(f.name)
    s=found['scale']; E=edges(solid); out=[]
    for k in found['views']:
        if k in ('right','left'): continue
        w,h=np.max([e.max(0) for e in E[k]],axis=0)*s; x,y=found['at'][k]; m=4
        C=I[max(0,int(y)-m):int(y+h)+m,max(0,int(x)-m):int(x+w)+m]; ox,oy=max(0,int(x)-m),max(0,int(y)-m)
        if min(C.shape)<14: continue
        near=nd.binary_dilation(C,np.ones((3,3))).astype(np.float32); hard=C.astype(np.float32); sh=[next_fast_len(q) for q in C.shape]; F,G=rfft2(near,sh),rfft2(hard,sh)
        have=[(x+cx*s,y+h-cy*s,r*s) for cx,cy,r in circles(solid,k)]; cand=[]
        def ring(r):
            n=int(r)+1; t=np.linspace(0,2*np.pi,int(8*r)+8,endpoint=False); T=np.zeros(sh,np.float32); T[np.round(n+r*np.sin(t)).astype(int),np.round(n+r*np.cos(t)).astype(int)]=1; return n,T
        for r in np.arange(least,min(C.shape)/2-2,0.5):
            n,T=ring(r); K=irfft2(F*np.conj(rfft2(T)),sh)[:C.shape[0]-2*n,:C.shape[1]-2*n]/T.sum()
            if K.size==0 or K.max()<0.97: continue
            for cy,cx in zip(*np.nonzero(K>=0.97)): cand.append((float(K[cy,cx]),r,cx+n,cy+n))
        cand.sort(reverse=True); kept=[]
        for v,r,cx,cy in cand:
            if any(math.hypot(cx-p,cy-q)<5 and abs(r-t)<4 for _,t,p,q in kept): continue
            t=np.linspace(0,2*np.pi,72,endpoint=False); clear=0                 # a drawn circle is a thin line: no ink a little inside and outside
            for d in (-3.5,3.5):
                xx,yy=np.round(cx+(r+d)*np.cos(t)).astype(int).clip(0,C.shape[1]-1),np.round(cy+(r+d)*np.sin(t)).astype(int).clip(0,C.shape[0]-1); clear=max(clear,float(C[yy,xx].mean()))
            if clear>0.35: continue
            kept.append((v,r,cx,cy))
            if len(kept)>60: break
        for v,r,cx,cy in kept:
            if any(math.hypot(cx+ox-p,cy+oy-q)<4 and abs(r-t)<3 for p,q,t in have): continue
            # inside a hole that the part has: corners of its centre mark, or a thread circle around it
            if any(math.hypot(cx+ox-p,cy+oy-q)<t and t<4*r and t>r for p,q,t in have) or any(math.hypot(cx+ox-p,cy+oy-q)<4 and t<r<1.45*t+2 for p,q,t in have): continue
            out.append((k,float(round((cx+ox-x)/s,2)),float(round((y+h-cy-oy)/s,2)),float(round(2*r/s,2))))
    return out
