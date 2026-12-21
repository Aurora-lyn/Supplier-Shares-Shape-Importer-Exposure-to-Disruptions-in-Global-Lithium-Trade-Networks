"""Rewire the 12 networks and run the original Figure 10 experiment.
All monetary quantities use the same units as the input. Rates returned in percent.
Run e.g. python simulate.py --models size --draws 1999 --workers 6
"""
from __future__ import annotations
import os
for _k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[_k]="1"
import argparse, ctypes as ct, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT=Path(__file__).resolve().parent
INP=ROOT/"inputs"
STAGES=("upstream","midstream","downstream")
YEARS=(2015,2018,2021,2025)
MODELS=("size","degree","shuffle","fixed")
SEED=721903
ALPHA=.007
BETA=.001
TOL=1e-10
CAP=3000
METRICS=("reach","global_pct","local_pct","local_p25_pct")
DIAG=("max_row_rel","max_col_rel","max_abs_usd","links","overlap","weight_TV",
      "mean_import_HHI","iterations","attempts","switch_accept","max_margin_gap_identity",
      "export_degree_diff","import_degree_diff","n_changed_buyers")
DLL=ROOT/("_swaps.dll" if sys.platform=="win32" else "_swaps.so")
swapper=None
if DLL.exists():
    swapper=ct.CDLL(str(DLL)).switches
    swapper.restype=ct.c_int
    swapper.argtypes=[ct.c_int,ct.c_int]+[np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")]*6+[ct.c_int]

def py_switches(n,k,pos,I,J,p,q,tri,nt):
    t=acc=0
    for h in range(k):
        a,b=p[h],q[h]
        i,j,u,v=I[a],J[a],I[b],J[b]
        if i!=v and u!=j and pos[i,v]<0 and pos[u,j]<0:
            pos[i,j]=pos[u,v]=-1
            pos[i,v],pos[u,j]=a,b
            J[a],J[b]=v,j
            acc+=1
        if (h+1)%20==0 and t<nt:
            x,y,z=tri[t]
            t+=1
            a1,a2,a3=pos[x,y],pos[y,z],pos[z,x]
            if min(a1,a2,a3)>=0 and max(pos[x,z],pos[y,x],pos[z,y])<0:
                pos[x,y]=pos[y,z]=pos[z,x]=-1
                pos[x,z],pos[y,x],pos[z,y]=a1,a2,a3
                J[a1],J[a2],J[a3]=z,x,y
    return acc

class Graph:
    def __init__(self,w):
        self.w=w
        self.n=len(w)
        self.L=np.count_nonzero(w)
        self.r=w.sum(1)
        self.c=w.sum(0)
        self.total=self.c.sum()
        self.sell=np.flatnonzero(self.r>0)
        self.buy=np.flatnonzero(self.c>0)
        self.mask=w>0
        self.i0,self.j0=(a.astype(np.int32) for a in np.nonzero(w))
        self.e=np.maximum(self.r,0)[:,None]*self.c[None,:]
        np.fill_diagonal(self.e,0)
        with np.errstate(divide="ignore"):
            self.base=np.log(self.e)
        self.valid=np.flatnonzero(self.e)
        self.log_scores=self.base.ravel()[self.valid]
        self.oth=np.where(self.c>0,self.c,np.inf)
        self.q25=(self.c>=np.quantile(self.c[self.buy],.25))
        self.th=BETA*(self.r+self.c)
        self.vals=w[self.mask]
        assert np.all(w>=0) and np.all(self.th>0) and not w.diagonal().any()

    def size_links(self,rng):
        # Fixed-size fitness construction, not independent Bernoulli edge draws.
        scores=np.full_like(self.w,-np.inf)
        scores.ravel()[self.valid]=self.log_scores+rng.logistic(size=len(self.valid))
        # Retain the best outgoing/incoming score per positive margin, then fill up to L.
        scores[self.sell,scores.argmax(1)[self.sell]]=np.inf
        scores[scores.argmax(0)[self.buy],self.buy]=np.inf
        assert np.isposinf(scores).sum()<=self.L
        ix=np.argpartition(scores.ravel(),-self.L)[-self.L:]
        return np.divmod(np.sort(ix),self.n)

    def degree_links(self,rng,factor):
        # A fresh directed switch process from the observed binary support at every draw.
        n,L=self.n,self.L
        k=factor*L
        pos=np.full((n,n),-1,dtype=np.int32)
        I,J=self.i0.copy(),self.j0.copy()
        pos[I,J]=np.arange(L,dtype=np.int32)
        p,q=rng.integers(0,L,(2,k),dtype=np.int32)
        tri=rng.integers(0,n,(k//20,3),dtype=np.int32)
        nacc=(swapper or py_switches)(n,k,pos,I,J,p,q,tri,len(tri))
        return np.nonzero(pos>=0),nacc/k

    def fit(self,i,j,w):
        # Sparse iterative proportional fitting. Only positive margins appear on edges.
        n,r,c=self.n,self.r,self.c
        if np.any(np.bincount(i,c[j],minlength=n)<r*(1-TOL)) or np.any(np.bincount(j,r[i],minlength=n)<c*(1-TOL)):
            return None
        for it in range(1,CAP+1):
            ro=np.bincount(i,w,minlength=n)
            if it>=3 and (it<25 or it%5==0):
                err=np.max(np.abs(ro[self.sell]/r[self.sell]-1))
                if err<TOL*.5:
                    if w.min()<=0:return None
                    out=np.zeros_like(self.w)
                    out[i,j]=w
                    return out,it-1
                if it>=80 and err>.1 and it%40==0 and np.min(w)<1e-150:return None
            if np.any(ro[self.sell]<=0):return None
            ro[self.sell]=r[self.sell]/ro[self.sell]
            w*=ro[i]
            co=np.bincount(j,w,minlength=n)
            if np.any(co[self.buy]<=0):return None
            co[self.buy]=c[self.buy]/co[self.buy]
            w*=co[j]
        return None

    def simulate(self,w):
        # All origins start independently. Recompute cumulative losses from active exporters.
        # No dynamics beyond the original fixed point, and no buffer or stock adjustment.
        seeds=self.sell
        loss=ALPHA*w[seeds]
        active=loss>=self.th
        expand=active[:,seeds].any(1)
        active[np.arange(len(seeds)),seeds]=True
        for s in np.flatnonzero(expand):
            a=active[s]
            while True:
                loss[s]=ALPHA*w[a].sum(0)
                new=(loss[s]>=self.th)&~a
                if not new.any():break
                a|=new
        reach=active.sum(1)-1
        global_rate=loss.sum(1)/self.total
        local=loss/self.oth
        max_local=local.max(1)
        result=np.column_stack((reach,100*global_rate,100*max_local,100*local[:,self.q25].max(1)))
        identity=float(abs(global_rate-ALPHA*(active@self.r)/self.total).max())
        assert identity<=ALPHA*TOL*1.1 and np.all(global_rate<=max_local+1e-12)
        assert max_local.max()<=ALPHA*(1+TOL*1.1) and np.all(np.isfinite(result))
        return result,identity

    def check(self,w,method,it,attempts,acc,ident):
        e1=abs(w.sum(1)-self.r)
        e2=abs(w.sum(0)-self.c)
        dr=max(e1[self.sell]/self.r[self.sell])
        dc=max(e2[self.buy]/self.c[self.buy])
        assert max(dr,dc)<=TOL and not np.any(e1[self.r==0]) and not np.any(e2[self.c==0])
        assert not w.diagonal().any() and (w>=0).all() and np.count_nonzero(w)==self.L
        a=w>0
        er=abs(a.sum(1)-self.mask.sum(1)).max()
        ec=abs(a.sum(0)-self.mask.sum(0)).max()
        if method in ("degree","fixed"):assert er==ec==0
        if method=="fixed":assert np.array_equal(a,self.mask)
        hhi=((w/self.oth)**2).sum()/len(self.buy)
        return [dr,dc,max(e1.max(),e2.max()),self.L,(a & self.mask).sum()/self.L,
            abs(w-self.w).sum()/(2*self.total),hhi,it,attempts,acc,ident,er,ec,(a!=self.mask).any(0).sum()]

def random_run(G,year,stage,method,draw,factor):
    sid=STAGES.index(stage)
    for attempt in range(1,151):
        # Shared size/shuffle support stream. Separate weight streams. No selection on cascade outcomes.
        link_rng=np.random.default_rng([SEED,year,sid,draw,attempt,int(method=="degree")])
        weight_rng=np.random.default_rng([SEED,year,sid,draw,attempt,7+MODELS.index(method)])
        if method=="fixed":
            i,j=G.i0.astype(int),G.j0.astype(int)
            acc=0.
        elif method=="degree":
            (i,j),acc=G.degree_links(link_rng,factor)
        else:
            i,j=G.size_links(link_rng)
            acc=0.
        x=weight_rng.permutation(G.vals) if method=="shuffle" else weight_rng.exponential(size=G.L)
        fitted=G.fit(i,j,x)
        if fitted is None:continue
        w,it=fitted
        a,iderr=G.simulate(w)
        return a,G.check(w,method,it,attempt,acc,iderr),w
    raise RuntimeError((year,stage,method,draw,"unable to balance"))

def job(task):
    year,stage,method,n,factor,folder=task
    t=time.perf_counter()
    with np.load(INP/f"{stage}_{year}.npz") as z:
        G=Graph(z["weights"])
        codes=z["codes"]
    observed,ident=G.simulate(G.w)
    audit=G.check(G.w,"observed",0,0,0,ident)
    sim=np.empty((n,len(G.sell),len(METRICS)))
    diag=np.empty((n,len(DIAG)))
    for m in range(n):
        sim[m],diag[m],w=random_run(G,year,stage,method,m,factor)
        if m==0:example=w
    outfile=folder/f"{method}_{stage}_{year}.npz"
    np.savez_compressed(outfile,year=year,stage=stage,model=method,seed=SEED,factor=factor,
        codes=codes,origins=codes[G.sell],observed=observed,sim=sim,metrics=METRICS,
        diagnostic_names=DIAG,diagnostics=diag,obs_diagnostics=audit,first_matrix=example)
    print(year,stage,method,n,"time %.2fs"%(time.perf_counter()-t),
        "avg tries %.3g"%diag[:,8].mean(),"max it",int(diag[:,7].max()),
        "obs",observed.mean(0).round(5),"null",sim.mean((0,1)).round(5),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--draws",type=int,default=1999)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--factor",type=int,default=20)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--folder",default="draws")
    a=p.parse_args()
    folder=ROOT/a.folder
    folder.mkdir(exist_ok=True,parents=True)
    tasks=[(y,s,m,a.draws,a.factor,folder) for m in a.models for y in YEARS for s in STAGES]
    tasks.sort(key=lambda v: v[:3]!=(2021,"midstream","fixed"))
    if a.workers==1:
        for task in tasks:job(task)
        return
    if swapper is None and "degree" in a.models:print("Using slower Python switches. See README for optional C acceleration.")
    with ProcessPoolExecutor(a.workers) as pool:list(pool.map(job,tasks))

if __name__=="__main__":main()
