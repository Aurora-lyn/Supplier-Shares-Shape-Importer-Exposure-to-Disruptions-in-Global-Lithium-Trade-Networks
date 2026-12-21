"""Inspect a single draw and write its matrix and every origin in CSV format."""
from simulate import *
import csv,gzip

def save(p,header,rows):
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        t=csv.writer(f); t.writerow(header); t.writerows(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=(*MODELS,'degree60'),default='size')
    parser.add_argument('--stage',choices=STAGES,default='midstream')
    parser.add_argument('--year',type=int,choices=YEARS,default=2025)
    parser.add_argument('--draw',type=int,default=0)
    opt=parser.parse_args()
    m,s,y,d=opt.model,opt.stage,opt.year,opt.draw
    if not __debug__ or not 0<=d<1999:raise ValueError('Use draw 0 to 1998 and do not use -O')
    with np.load(INP/f'{s}_{y}.npz') as z:
        g=Graph(z['weights']); codes=z['codes']
    r,a,w=random_run(g,y,s,'degree' if m=='degree60' else m,d,60 if m=='degree60' else 20)
    observed,_=g.simulate(g.w)
    with gzip.open(ROOT/'tables'/'networks.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
        row=next(v for v in csv.DictReader(f) if (v['stage'],v['year'],v['model'],v['draw'])==(s,str(y),m,str(d)))
    np.testing.assert_allclose(r.mean(0),[float(row[k]) for k in METRICS],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(a,[float(row[k]) for k in DIAG],rtol=1e-10,atol=1e-10)
    out=ROOT/'example'/f'{m}_{s}_{y}_{d}'
    out.mkdir(parents=True,exist_ok=True)
    save(out/'bilateral.csv',['exporter_code','importer_code','observed_usd','random_usd'],
        ([codes[i],codes[j],g.w[i,j],w[i,j]] for i,j in zip(*np.nonzero(g.w+w))))
    save(out/'origins.csv',['origin_code',*['observed_'+k for k in METRICS],*['random_'+k for k in METRICS]],
        ([code,*ref,*candidate] for code,ref,candidate in zip(codes[g.sell],observed,r)))
    save(out/'diagnostics.csv',DIAG,[a])
    print('Matched',m,s,y,d,'attempt',int(a[8]),'mean',r.mean(0))
if __name__=='__main__':main()
