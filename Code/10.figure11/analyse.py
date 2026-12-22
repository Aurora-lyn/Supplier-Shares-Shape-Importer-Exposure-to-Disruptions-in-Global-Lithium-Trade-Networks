"""Summarize at the network level, not by treating origins as independent replicates."""
from pathlib import Path
import numpy as np, pandas as pd
from simulate import ROOT,INP,STAGES,YEARS,MODELS,METRICS,ALPHA,TOL,SEED
O=ROOT/'tables'
O.mkdir(exist_ok=True)
def holm(p):
    v=np.asarray(p)
    ix=np.argsort(v)
    q=np.empty_like(v)
    q[ix]=np.minimum(1,np.maximum.accumulate(v[ix]*np.arange(len(v),0,-1)))
    return q
def save(frame,key):
    frame.to_csv(O/(key+'.csv'),index=False,encoding='utf-8-sig')
def main():
    truth=pd.read_csv(INP/'fig10_origins.csv',keep_default_na=False,float_precision='round_trip')
    results, quality, samples, nodes=[],[],[],[]
    for model in [*MODELS,'degree60']:
        direct=model.startswith("degree")
        folder='draws' if model!='degree60' else 'long_check'
        fname='degree' if direct else model
        for stage in STAGES:
            for year in YEARS:
                key=dict(model=model,stage=stage,year=year)
                with np.load(ROOT/folder/f'{fname}_{stage}_{year}.npz') as f:
                    assert str(f['model'])==fname and int(f['year'])==year and str(f['stage'])==stage
                    assert int(f['seed'])==SEED and list(f['metrics'])==list(METRICS)
                    assert int(f['factor'])==(60 if model=='degree60' else 20)
                    origin=f['origins']
                    runs=f['sim']
                    obs=f['observed']
                    first=f['first_matrix']
                    diag=pd.DataFrame(f['diagnostics'],columns=f['diagnostic_names'])
                    od=dict(zip(f['diagnostic_names'],f['obs_diagnostics']))
                    codes=f['codes']
                t=truth[(truth.stage==stage)&(truth.year==year)].set_index('code').loc[origin]
                np.testing.assert_equal(t.reach.to_numpy(),obs[:,0])
                for j,col in enumerate(['global_fraction','all_max_fraction','p25_max_fraction'],1):
                    np.testing.assert_allclose(t[col].to_numpy()*100,obs[:,j],rtol=1e-11,atol=1e-14)
                assert np.isfinite(runs).all() and np.all(runs>=0) and np.isfinite(diag).all().all()
                assert diag.max_row_rel.max()<TOL and diag.max_col_rel.max()<TOL
                assert diag.links.eq(od["links"]).all() 
                assert (diag.n_changed_buyers==0).all() if model=="fixed" else (diag.n_changed_buyers>0).all()
                if direct or model=="fixed":assert not (diag.export_degree_diff.any() or diag.import_degree_diff.any())
                n=len(runs)
                assert n==1999
                quality.append(dict(**key,nodes=len(codes),origins=len(origin),links=od["links"],
                   draws=n,attempts=int(diag.attempts.sum()),discarded=int(diag.attempts.sum()-n),
                   rejection_pct=100*(1-n/diag.attempts.sum()),max_ipf_steps=diag.iterations.max(),
                   max_row_rel=diag.max_row_rel.max(),max_col_rel=diag.max_col_rel.max(),
                   max_abs_usd=diag.max_abs_usd.max(),max_identity_gap=diag.max_margin_gap_identity.max(),
                   avg_rewired_pct=100*(1-diag.overlap.mean()),avg_reallocated_pct=100*diag.weight_TV.mean(),
                   avg_changed_buyers=diag.n_changed_buyers.mean(),avg_switch_accept_pct=100*diag.switch_accept.mean() if direct else np.nan,
                   max_outdegree_error=diag.export_degree_diff.max(),max_indegree_error=diag.import_degree_diff.max(),
                   actual_hhi=od['mean_import_HHI'],null_hhi=diag.mean_import_HHI.mean()))
                # Each draw repeats the same set of origins, giving one mean per network.
                draws=runs.mean(axis=1)
                d=pd.DataFrame(draws,columns=METRICS)
                samples.append(pd.concat([d.assign(**key,draw=np.arange(n)),diag],axis=1))
                assert np.all(draws[:,1]>=100*ALPHA/len(origin)-1e-11)
                for j,metric in enumerate(METRICS):
                    point=obs[:,j].mean()
                    v=draws[:,j]
                    low,med,high=np.quantile(v,[.025,.5,.975])
                    upper=(1+np.sum(v>=point-1e-12))/(n+1)
                    lower=(1+np.sum(v<=point+1e-12))/(n+1)
                    results.append(dict(**key,metric=metric,n_origins=len(origin),n_draws=n,
                       observed=point,null_mean=v.mean(),null_median=med,null_sd=v.std(ddof=1),
                       q025=low,q975=high,difference=point-v.mean(),ratio=point/v.mean(),
                       position="above" if point>high else ("below" if point<low else "inside"),
                       p_upper=upper,p_lower=lower,mc_two_sided=min(1,2*min(upper,lower)),
                       split_half_change=abs(v[:n//2].mean()-v[n//2:].mean())/v.mean(),
                       direct_only_pct=100*ALPHA/len(origin) if j==1 else np.nan))
                    left,mid,right=np.quantile(runs[:,:,j],[.025,.5,.975],axis=0)
                    z=pd.DataFrame(dict(code=origin,iso=t.iso.values,name=t.name.values,
                       observed=obs[:,j],null_mean=runs[:,:,j].mean(0),null_median=mid,q025=left,q975=right))
                    nodes.append(z.assign(**key,metric=metric))
    a=pd.DataFrame(results)
    for m,g in a.groupby('model'):
        ix=g[g.metric!='local_p25_pct'].index
        a.loc[ix,'holm36']=holm(a.loc[ix,'mc_two_sided'])
        ix=g[g.metric=='local_p25_pct'].index
        a.loc[ix,'holm12_p25']=holm(a.loc[ix,'mc_two_sided'])
    save(a,'comparison')
    save(a[(a.model=='size')&(a.metric!='local_p25_pct')],'primary')
    save(pd.DataFrame(quality),'checks')
    save(pd.concat(nodes,ignore_index=True),'origins')
    pd.concat(samples,ignore_index=True).to_csv(O/'networks.csv.gz',index=False,compression='gzip')
    b=[]
    for (m,k),g in a.groupby(['model','metric'],sort=False):
        b.append(dict(model=m,metric=k,above95=sum(g.position=='above'),inside95=sum(g.position=='inside'),
            below95=sum(g.position=='below'),greater_mean=sum(g.ratio>1),above_holm=sum(
              (g.holm36.fillna(g.holm12_p25)<.05)&(g.ratio>1)),below_holm=sum(
              (g.holm36.fillna(g.holm12_p25)<.05)&(g.ratio<1)),
            mean_observed=g.observed.mean(),mean_null=g.null_mean.mean(),
            ratio_of_equal_cell_means=g.observed.mean()/g.null_mean.mean(),
            median_ratio=g.ratio.median(),min_ratio=g.ratio.min(),max_ratio=g.ratio.max()))
    save(pd.DataFrame(b),'pattern')
    print(pd.DataFrame(b).round(5).to_string(index=False))
if __name__=='__main__':main()
