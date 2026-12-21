"""Combine per-draw records and export an Excel-readable plain CSV."""
from pathlib import Path
import pandas as pd, numpy as np
from simulate import METRICS
from replay import FEATURES
P=Path(__file__).resolve().parent/'tables'
def main():
    read=lambda filename: pd.read_csv(P/filename,float_precision='round_trip')
    n=read('networks.csv.gz')
    t=read('structure_networks.csv.gz')
    key=['model','stage','year','draw']
    s=n.merge(t[key+FEATURES],on=key,validate='1:1')
    assert len(s)==119940
    cols=key+list(METRICS)+FEATURES+[v for v in n.columns if v not in key+list(METRICS)]
    s[cols].to_csv(P/'all_draws.csv',index=False,encoding='utf-8-sig')
    t[t.model.eq('observed')].to_csv(P/'observed_networks.csv',index=False,encoding='utf-8-sig')
    print(len(s),'draws.',len(t)-len(s),'original networks.')
if __name__=='__main__':main()
