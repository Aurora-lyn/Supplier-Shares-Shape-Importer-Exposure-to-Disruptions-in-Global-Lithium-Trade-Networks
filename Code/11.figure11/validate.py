"""Independent checks of the slow synchronous cascade and reproducibility on sample networks."""
from simulate import *
import pandas as pd

def slow(w):
    imports=w.sum(axis=0)
    exports=w.sum(axis=1)
    positive=imports>0
    keep=positive & (imports>=np.quantile(imports[positive],.25))
    rows=[]
    for seed in np.flatnonzero(exports>0):
        active={seed}
        while True:
            missed=w[sorted(active)].sum(axis=0)*.007
            now=set(np.where(missed>=.001*(imports+exports))[0])
            if now.issubset(active):break
            active.update(now)
        rows.append((len(active)-1,100*missed.sum()/imports.sum(),
            100*(missed[positive]/imports[positive]).max(),100*(missed[keep]/imports[keep]).max()))
    return np.array(rows)
def test():
    checks=[]
    for year in YEARS:
        for stage in STAGES:
            with np.load(INP/f'{stage}_{year}.npz') as z:G=Graph(z['weights'])
            for method in ['observed',*MODELS,'degree60']:
                m='size' if method=='observed' else 'degree' if method=='degree60' else method
                folder='long_check' if method=='degree60' else 'draws'
                with np.load(ROOT/folder/f'{m}_{stage}_{year}.npz') as z:
                    a=G.w if method=='observed' else z['first_matrix']
                    target=z['observed'] if method=='observed' else z['sim'][0]
                    route=slow(a)
                    assert np.array_equal(route[:,0],target[:,0])
                    np.testing.assert_allclose(route,target,atol=2e-10,rtol=0)
                    assert np.array_equal((G.w>0),(a>0))==(method in ['observed','fixed'])
                    assert np.count_nonzero(G.w)==np.count_nonzero(a)
                    assert (a>=0).all() and np.all(a.diagonal()==0)
                    for i in [0,1]:
                        np.testing.assert_allclose(G.w.sum(i),a.sum(i),rtol=TOL,atol=0)
                        if method in ('degree','degree60'):
                            np.testing.assert_array_equal((G.w>0).sum(i),(a>0).sum(i))
                    if method!='observed':
                        replicate=0
                        rec,diagn,w=random_run(G,year,stage,m,replicate,int(z['factor']))
                        np.testing.assert_allclose(w,a,rtol=1e-11,atol=0)
                        last=z["sim"].shape[0]-1
                        check,diag,w2=random_run(G,year,stage,m,last,int(z['factor']))
                        np.testing.assert_allclose(check,z["sim"][last],rtol=1e-11,atol=1e-12)
                    checks.append(dict(stage=stage,year=year,model=method,origins=len(target),
                        reach_errors=int((route[:,0]!=target[:,0]).sum()),max_rate_deviation_pp=abs(route[:,1:]-target[:,1:]).max()))
    # Spot-check optional C accelerator against the pure-Python reference on identical draws.
    if swapper is not None:
        import simulate
        for f in [20,60]:
            rg=[np.random.default_rng(38416) for _ in range(2)]
            out1=G.degree_links(rg[0],f)
            original=simulate.swapper
            simulate.swapper=None
            out2=G.degree_links(rg[1],f)
            simulate.swapper=original
            assert out1[1]==out2[1] and np.array_equal(out1[0],out2[0])
    table=pd.DataFrame(checks)
    table.to_csv(ROOT/'tables'/'validation.csv',index=False)
    print(len(table),table.origins.sum(),table.reach_errors.sum(),table.max_rate_deviation_pp.max())
if __name__=='__main__':test()
