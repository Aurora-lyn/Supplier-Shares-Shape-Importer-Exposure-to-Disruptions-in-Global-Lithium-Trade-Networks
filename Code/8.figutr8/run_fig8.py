"""Run both ranges from this folder with python run_fig8.py (GCC and SciPy).
The same scrambled Sobol points and exporter sets are used for both ranges.
"""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import time
import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT=Path(__file__).resolve().parent
YEARS=(2015,2018,2021,2025)
STAGES=("upstream","midstream","downstream")
PARAMS=("threshold","substitution","inventory_months","diversion","recycling","duration_months")
DEFAULT=np.array([.001,0,0,0,0,12.])
LOW=np.array([.0005,0,0,0,0,1.])
HIGH=np.array([.004,.5,6,.3,.15,12.])
DLL=ROOT/("fig8_engine.dll" if os.name=="nt" else "fig8_engine.so")
OUT=ROOT/"tables"
RANGES=("original","narrow")

@lru_cache(maxsize=3)
def make_design(scenario):
    low, high = LOW.copy(), HIGH.copy()
    if scenario == "narrow":
        quarter = (HIGH - LOW) / 4
        low[:5] += quarter[:5]
        high[:5] -= quarter[:5]
        low[5], high[5] = 4, 9
    frames=[]
    for rep in range(8):
        unit=qmc.Sobol(d=12,scramble=True,seed=19831+rep).random_base2(9)
        # A and B use disjoint dimensions within a 12-D scrambled Sobol net.
        a,b=np.split(unit,2,axis=1)
        for tag in ("A","B",*PARAMS):
            if tag in ("A","B"):
                u=a if tag=="A" else b
            else:
                u=a.copy(); col=PARAMS.index(tag);u[:,col]=b[:,col]
            p=low+u*(high-low)
            p[:,5]=low[5]+np.floor((high[5]-low[5]+1)*u[:,5])
            f=pd.DataFrame(p,columns=PARAMS)
            f.insert(0,"base_row",np.arange(len(f)))
            f.insert(0,"block",tag);f.insert(0,"scramble",rep)
            frames.append(f)
    base=pd.DataFrame([[*[-1,"default",-1],*DEFAULT]],columns=frames[0].columns)
    return pd.concat([*frames,base],ignore_index=True)

def compile_engine():
    cmd=["gcc","-O3","-std=c11","-shared",str(ROOT/"engine.c"),"-o",str(DLL)]
    if os.name!="nt":cmd+=["-fPIC","-lm"]
    subprocess.run(cmd,check=True)

def load_engine():
    lib=ct.CDLL(str(DLL))
    arr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    intarr=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    lib.benchmark.argtypes=[ct.c_int,arr,arr,arr,arr,intarr]
    lib.benchmark.restype=None
    lib.evaluate.argtypes=[ct.c_int,arr,arr,arr,arr,ct.c_int,arr,ct.c_int,arr]
    lib.evaluate.restype=ct.c_int
    return lib

def fit_group(job):
    stage,year=job
    tic=time.monotonic()
    source=ROOT/"inputs"/f"{stage}_{year}.npz"
    with np.load(source) as f:
        w=np.ascontiguousarray(f["weights"]/12); codes=f["codes"]
    m=w.sum(axis=0);x=w.sum(axis=1);n=len(w); exporters=x>0
    assert (w>=0).all() and (np.diag(w)==0).all() and ((m+x)>0).all()
    ref=np.zeros_like(w);sizes=np.empty(n,dtype=np.int32)
    lib=load_engine();lib.benchmark(n,w,m,x,ref,sizes)
    seeds=pd.read_csv(ROOT/"inputs"/"seeds.csv")
    original=seeds[(seeds.stage==stage)&(seeds.year==year)].set_index("code").loc[codes]
    np.testing.assert_array_equal(sizes,original.size_including_seed)
    cols=["unmet_usd","gross_loss_usd","new_supply_usd","recycled_usd","stock_used_usd","rerouted_usd"]
    for scenario in RANGES:
        design=make_design(scenario)
        p=np.ascontiguousarray(design[list(PARAMS)],dtype=float)
        res=np.zeros((len(p),len(cols)))
        rc=lib.evaluate(n,w,m,x,ref,len(p),p,0,res)
        if rc:raise RuntimeError(f"Model error {rc} in {stage}/{year}")
        # Dollar conservation. Diversion is backed by stock and never counted twice.
        np.testing.assert_allclose(res[:,1],res[:,0]+res[:,2]+res[:,3]+res[:,4],rtol=1e-10,atol=.0001)
        assert res.min()>=-1e-8 and np.all(res[:,5]<=res[:,4]+.00001)
        np.testing.assert_allclose(res[-1,0],ref[exporters].sum(axis=1).mean()*12,rtol=1e-11,atol=.00001)
        frame=pd.concat([design,pd.DataFrame(res,columns=cols)],axis=1)
        denom=m.sum()*12
        frame["fulfilment"]=1-frame.unmet_usd/denom
        frame["baseline_annual_imports_usd"]=denom
        frame["eligible_export_seeds"]=int(exporters.sum())
        assert frame.fulfilment.between(0,1).all()
        target = OUT / "raw" / f"{stage}_{year}_{scenario}.csv.gz"
        frame.to_csv(target,index=False,compression={"method":"gzip","compresslevel":3,"mtime":0})
        print("Completed",stage,year,scenario,round(time.monotonic()-tic,1),"seconds",flush=True)
    return (stage,year,int(exporters.sum()),n,len(p)-1,round(time.monotonic()-tic,1))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--year",type=int,choices=YEARS)
    parser.add_argument("--stage",choices=STAGES)
    args=parser.parse_args()
    (OUT/"raw").mkdir(parents=True,exist_ok=True)
    compile_engine()
    jobs=[(s,y) for y in YEARS for s in STAGES
          if (args.year is None or args.year==y) and (args.stage is None or args.stage==s)]
    for scenario in RANGES:
        make_design(scenario)
    with ThreadPoolExecutor(max_workers=min(args.workers,len(jobs))) as pool:
        for result in pool.map(fit_group,jobs):
            print("Complete",*result,flush=True)
