"""Regenerate all networks, check against the saved draws and measure structure.

python replay.py --workers 6
Specify --archive PATH if draws and long_check are in a separate directory.
Each result is one network. All rates with suffix _pct are in percent.
"""
from simulate import *
import csv, gzip, json, platform, hashlib

FEATURES=['buyer_hhi','buyer_top_pct','supplier_max_share_pct','suppliers_ge50_pct',
          'trigger_edges','trigger_edges_exporters','reach_first','reach_later',
          'global_direct','global_extra','local_direct','local_extra',
          'reach_chain','reach_joint']
TITLES=['model','stage','year','draw','attempt','reach','global_pct','local_pct','local_p25_pct',*FEATURES]
def strong_reach(trig,sell):
    # Bit sets implement exact directed graph reachability, counting each node once.
    # A path here requires each edge by itself to be sufficient for triggering.
    links=[int.from_bytes(row,'little') for row in np.packbits(trig,axis=1,bitorder='little')]
    out=[]
    for idx in sell.tolist():
        seen=1<<idx
        pending=links[idx]
        while pending:
            bit=pending & -pending
            seen |= bit
            pending=(pending|links[bit.bit_length()-1]) & ~seen
        out.append(seen.bit_count()-1)
    return np.array(out)

def features(g,w,r):
    shares=w/g.oth
    strongest=shares[g.sell].max(axis=1)
    trig=ALPHA*w>=g.th
    first=trig.sum(1)[g.sell]
    strong=strong_reach(trig,g.sell)
    assert np.all((first<=strong)&(strong<=r[:,0]))
    direct=100*ALPHA*strongest
    glob=100*ALPHA*g.r[g.sell]/g.total
    assert np.all(first<=r[:,0]) and np.min(r[:,2]-direct)>-1e-10 and np.min(r[:,1]-glob)>-1e-9
    return [(shares**2).sum()/len(g.buy),100*shares.max(axis=0)[g.buy].mean(),
            100*strongest.mean(),100*np.mean(strongest>=.5),int(trig.sum()),int(trig[:,g.sell].sum()),
            first.mean(),(r[:,0]-first).mean(),glob.mean(),(r[:,1]-glob).mean(),direct.mean(),(r[:,2]-direct).mean(),
            (strong-first).mean(),(r[:,0]-strong).mean()]

def check_one(job):
    path,stage,year,kind=job
    src='long_check' if kind=='degree60' else 'draws'
    model='degree' if kind=='degree60' else kind
    factor=60 if kind=='degree60' else 20
    g=Graph(np.load(INP/f'{stage}_{year}.npz')['weights'])
    with np.load(path/src/f'{model}_{stage}_{year}.npz') as z:
        assert int(z['seed'])==SEED and int(z['factor'])==factor
        assert (str(z['stage']),int(z['year']),str(z['model']))==(stage,year,model)
        sims,diag=z['sim'],z['diagnostics']
        assert sims.shape==(1999,len(g.sell),4) and list(z['metrics'])==list(METRICS)
        obs,_=g.simulate(g.w)
        np.testing.assert_allclose(obs,z['observed'],rtol=1e-11,atol=1e-12)
        assert np.array_equal(obs[:,0],z['observed'][:,0])
        example=z['first_matrix']
    rows=[]
    if kind=='size':
        rows.append(['observed',stage,year,-1,0,*obs.mean(0),*features(g,g.w,obs)])
    dev=0.; diff=0.; exact=0
    for d in range(len(sims)):
        r,a,w=random_run(g,year,stage,model,d,factor)
        if d==0: np.testing.assert_allclose(w,example,rtol=1e-11,atol=0)
        assert np.array_equal(r[:,0],sims[d,:,0])
        dev=max(dev,abs(r-sims[d]).max())
        exact+=int(np.array_equal(r,sims[d]))
        diff=max(diff,np.max(abs(np.array(a)-diag[d])))
        assert np.allclose(a,diag[d],rtol=1e-10,atol=1e-10) and dev<1e-10
        f=features(g,w,r)
        assert abs(f[0]-diag[d,6])<1e-12
        rows.append([kind,stage,year,d,int(a[8]),*r.mean(0),*f])
    audit=[kind,stage,year,len(sims),len(g.sell)*len(sims),int(diag[:,8].sum()),exact,dev,diff]
    return rows,audit

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--archive',type=Path,default=ROOT)
    a=p.parse_args()
    tasks=[(a.archive,s,y,m) for m in ('size','fixed','degree60','degree','shuffle') for s in STAGES for y in YEARS]
    tasks.sort(key=lambda z:z[1:]!=('midstream',2021,'fixed'))
    out=ROOT/'tables'
    out.mkdir(exist_ok=True)
    if not __debug__:raise RuntimeError('Do not run Python with -O')
    print('python',platform.python_version(),'numpy',np.__version__,'PCG',type(np.random.default_rng(0).bit_generator).__name__,'workers',a.workers,'switch_C',swapper is not None,flush=True)
    t=time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool, gzip.open(out/'structure_networks.csv.gz','wt',encoding='utf8',newline='') as fs, open(out/'replay.csv','w',encoding='utf-8-sig',newline='') as fa:
        w=csv.writer(fs); w.writerow(TITLES)
        c=csv.writer(fa); c.writerow(['model','stage','year','draws','origins_tested','attempts','bit_equal_draws','max_result_error','max_diagnostic_error'])
        for rows,record in pool.map(check_one,tasks):
            w.writerows(rows); c.writerow(record);fa.flush()
            print(*record,flush=True)
    print('Validated',len(tasks),'sets in',round(time.perf_counter()-t,2),'seconds.',flush=True)
if __name__=='__main__':main()
