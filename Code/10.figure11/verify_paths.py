"""Check the path partition with a second algorithm on real and example graphs."""
from simulate import Graph, INP, ROOT, STAGES, YEARS, ALPHA, BETA, MODELS
from replay import strong_reach, features, FEATURES
import csv,gzip
import numpy as np
from collections import deque
def bfs(w):
    sellers=np.flatnonzero(w.sum(1)>0)
    cutoff=BETA*(w.sum(1)+w.sum(0))
    edges=[np.flatnonzero(row*ALPHA>=cutoff) for row in w]
    out=[]
    for s in sellers:
        seen={s}
        q=deque([s])
        while q:
            for v in edges[q.popleft()]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        out.append(len(seen)-1)
    return out
def main():
    if not __debug__:raise RuntimeError('Run without -O')
    with gzip.open(ROOT/'tables'/'structure_networks.csv.gz','rt',encoding='utf8') as f:
        ref={(r['model'],r['stage'],int(r['year'])):r for r in csv.DictReader(f) if int(r['draw']) in (-1,0)}
    assert len(ref)==72
    from simulate import random_run
    rows=[]
    for year in YEARS:
        for stage in STAGES:
            g=Graph(np.load(INP/f'{stage}_{year}.npz')['weights'])
            for m in ['observed',*MODELS,'degree60']:
                if m=='observed': w=g.w
                else: w=random_run(g,year,stage,'degree' if m=='degree60' else m,0,60 if m=='degree60' else 20)[2]
                ar=strong_reach(w*ALPHA>=g.th,g.sell)
                assert np.array_equal(ar,bfs(w))
                full=g.simulate(w)[0]
                f=features(g,w,full)
                v=ref[(m,stage,year)]
                np.testing.assert_allclose(f,[float(v[k]) for k in FEATURES],atol=1e-12,rtol=1e-11)
                rows.append((m,stage,year,len(ar),int((ar!=bfs(w)).sum())))
    with open(ROOT/'tables'/'path_checks.csv','w',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f)
        c.writerow(['model','stage','year','origins','path_mismatch_count'])
        c.writerows(rows)
    print('BFS cross-check:',len(rows),'networks,',sum(r[3] for r in rows),'origins,',sum(r[4] for r in rows),'mismatches')
if __name__=='__main__':main()
