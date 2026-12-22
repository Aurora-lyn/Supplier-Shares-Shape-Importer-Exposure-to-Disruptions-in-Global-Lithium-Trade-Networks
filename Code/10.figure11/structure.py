"""Summarize the replay and reconcile all 240 network-level comparisons.
Run after analyse.py and replay.py. Does not treat origins as independent draws.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from replay import FEATURES
from analyse import holm
from simulate import METRICS,INP

P=Path(__file__).resolve().parent/'tables'
def read(name): return pd.read_csv(P/name,float_precision="round_trip")
def save(data,name): data.to_csv(P/name,index=False,encoding='utf-8-sig')
K=['model','stage','year']
def close(a,b,atol=1e-11):
    np.testing.assert_allclose(a,b,atol=atol,rtol=1e-11)
def main():
    assert __debug__
    t=read('structure_networks.csv.gz')
    rep=read('replay.csv')
    n=read('networks.csv.gz')
    comp=read('comparison.csv')
    ck=read('checks.csv')
    obs=t[t.model=='observed'].set_index(K[1:])
    x=t[t.model!='observed']
    assert len(n)==len(x)==119940 and len(obs)==12 and len(rep)==len(ck)==60
    assert len(comp)==240 and not comp.duplicated(K+['metric']).any()
    assert rep.origins_tested.sum()==1963*1999*5
    z=n.merge(x,on=K+['draw'],validate='1:1',suffixes=('','_r'))
    assert len(z)==len(x)
    for col in METRICS:close(z[col],z[col+'_r'])
    close(z.mean_import_HHI,z.buyer_hhi)
    close(z.attempts,z.attempt)
    close(t.reach,t.reach_first+t.reach_later)
    close(t.reach_later,t.reach_chain+t.reach_joint)
    close(t.global_pct,t.global_direct+t.global_extra)
    close(t.local_pct,t.local_direct+t.local_extra)
    # Shared draw and accepted attempt give identical seeds for link selection.
    pair=n[n.model=='size'].merge(n[n.model=='shuffle'],on=['stage','year','draw'],validate='1:1',suffixes=('_s','_w'))
    assert len(pair)==23988
    for k in ['attempts','links','overlap','export_degree_diff','import_degree_diff','n_changed_buyers']:
        assert (pair[k+'_s']==pair[k+'_w']).all()
    rows=[]; full=[]; logs=[]
    for _,q in ck.iterrows():
        m,s,y=q.model,q.stage,q.year
        a=obs.loc[(s,y)]
        g=x[(x.model==m)&(x.stage==s)&(x.year==y)]
        h=n[(n.model==m)&(n.stage==s)&(n.year==y)]
        assert len(g)==len(h)==1999 and sorted(g.draw)==list(range(1999))
        assert h.links.eq(q.links).all() and q.attempts==h.attempts.sum()
        assert q.discarded==q.attempts-q.draws and h.max_col_rel.max()<=1e-10 and h.max_row_rel.max()<=1e-10
        with np.load(INP/f'{s}_{y}.npz') as f: w=f['weights']
        assert len(w)==q.nodes and np.count_nonzero(w)==q.links and (w.sum(1)>0).sum()==q.origins
        assert np.all(w.diagonal()==0)
        logs.append(dict(**q.to_dict(),buyers=(w.sum(0)>0).sum(),density=q.links/(q.nodes*(q.nodes-1)),
                         ipf_max_attempt=h.attempts.max(),self_loops=0,seed=721903,
                         n_runs=int(q.draws*q.origins),min_row_rel=h.max_row_rel.min(),min_col_rel=h.max_col_rel.min()))
        for key in list(METRICS)+FEATURES:
            v=g[key].to_numpy(); point=a[key]
            low,med,high=np.quantile(v,[.025,.5,.975])
            up=int(sum(v>=point-1e-12));lo=int(sum(v<=point+1e-12))
            p=min(1,2*(1+min(up,lo))/2000)
            label='above' if point>high+1e-12 else ('below' if point<low-1e-12 else 'inside')
            record=dict(model=m,stage=s,year=y,metric=key,observed=point,null_mean=v.mean(),
                        q025=low,q975=high,difference=point-v.mean(),position=label)
            if key in METRICS:
                r=comp[(comp.model==m)&(comp.stage==s)&(comp.year==y)&(comp.metric==key)].iloc[0]
                close([r.observed,r.null_mean,r.null_median,r.null_sd,r.q025,r.q975,r.mc_two_sided],
                      [point,v.mean(),med,v.std(ddof=1),low,high,p])
                assert r.position==label
                full.append(dict(**r.to_dict(),upper_count=up,lower_count=lo))
            rows.append(record)
    summary=pd.DataFrame(rows)
    stats=pd.DataFrame(full)
    for _,group in stats.groupby('model'):
        for k,col in [(True,'holm36'),(False,'holm12_p25')]:
            g=group[(group.metric!='local_p25_pct')==k]
            close(holm(g.mc_two_sided.values),g[col])
    save(stats,'inference.csv')
    save(pd.DataFrame(logs).merge(rep[K+['bit_equal_draws','max_result_error','max_diagnostic_error']],on=K,validate='1:1'),'audit.csv')
    save(summary,'structure_groups.csv')
    agg=summary.assign(above=summary.position.eq('above').astype(int),below=summary.position.eq('below').astype(int),
              higher=(summary.difference>1e-12).astype(int)).groupby(['model','metric'],sort=False).agg(
              actual=('observed','mean'),random_mean=('null_mean','mean'),delta=('difference','mean'),
              higher=('higher','sum'),above=('above','sum'),below=('below','sum')).reset_index()
    save(agg,'structure_average.csv')
    pairs=[]
    for (s,y),v in pair.groupby(['stage','year']):
        for key in METRICS:
            d=v[key+'_w']-v[key+'_s']
            pairs.append(dict(stage=s,year=y,metric=key,n=len(d),shuffle_minus_size=d.mean(),
                       q025=d.quantile(.025),q975=d.quantile(.975),positive=(d>1e-12).sum(),negative=(d< -1e-12).sum()))
    save(pd.DataFrame(pairs),'paired_weights.csv')
    print('Checked',len(n),'random networks,',len(stats),'comparisons,',len(pair),'matched link sets.')
    print(agg[agg.model.isin(['size','fixed'])].round(7).to_string(index=False))
if __name__=='__main__':main()
