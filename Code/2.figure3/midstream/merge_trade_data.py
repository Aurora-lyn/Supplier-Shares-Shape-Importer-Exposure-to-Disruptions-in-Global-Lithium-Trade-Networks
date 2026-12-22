"""Sum the six supplied trade workbooks in memory and draw all four years.

Run: python merge_trade_data.py --input-dir /path/to/workbooks
No merged Excel or CSV is written. --summary-only prints the merge audit.
"""
from pathlib import Path
import argparse
import hashlib
import importlib
import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np

YEARS = (2015, 2018, 2021, 2025)
EXPECTED_CODES = {280519, 282520, 282690, 282739, 283691, 293190}
KEYS = ['refYear','flowCode','reporterCode','partnerCode','cmdCode',
        'partner2Code','customsCode','motCode']
COLS = KEYS + ['reporterISO','reporterDesc','partnerISO','partnerDesc',
               'primaryValue','cmdDesc','classificationCode']


def read_input(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing input workbook: {path}')
    d = pd.read_excel(path, sheet_name=0, usecols=COLS, engine='openpyxl')
    for c in ['refYear','reporterCode','partnerCode','cmdCode','partner2Code','motCode']:
        d[c] = pd.to_numeric(d[c], errors='raise').astype(int)
    d['primaryValue'] = pd.to_numeric(d.primaryValue, errors='raise')
    if not np.isfinite(d.primaryValue).all() or d.primaryValue.lt(0).any():
        raise ValueError(f'Invalid trade amounts: {path.name}')
    return d, {'file':path.name,'rows':len(d),
               'hs_codes':sorted(d.cmdCode.unique().tolist()),
               'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def merge_trade_data(input_dir):
    paths=[Path(input_dir)/f'TradeData ({i}).xlsx' for i in range(1,7)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        loaded=list(pool.map(read_input,paths))
    raw=pd.concat([item[0] for item in loaded],ignore_index=True)
    if set(raw.cmdCode)!=EXPECTED_CODES or set(raw.refYear)!=set(YEARS):
        raise ValueError('The six product codes or four years differ from the supplied dataset.')
    if not (raw.flowCode.isin(['X','M']) & raw.partner2Code.eq(0) &
            raw.customsCode.eq('C00') & raw.motCode.eq(0)).all():
        raise ValueError('Inspect flow/partner2/customs/transport fields before aggregating.')
    if raw.duplicated(KEYS).any():
        raise ValueError('Overlapping product-level bilateral records: inspect duplicates before summing.')
    counts=raw.groupby(['refYear','flowCode']).size().to_dict()
    world=raw[raw.partnerCode.eq(0)]
    world_counts=world.groupby(['refYear','flowCode']).size().to_dict()
    detail=raw[raw.partnerCode.ne(0)].copy()
    group=['refYear','flowCode','reporterCode','partnerCode']
    merged=detail.groupby(group,as_index=False,sort=True).agg(
        primaryValue=('primaryValue','sum'), component_rows=('primaryValue','size'),
        product_count=('cmdCode','nunique'))
    for prefix in ('reporter','partner'):
        identity=['refYear',prefix+'Code']
        if detail.groupby(identity)[prefix+'ISO'].nunique().gt(1).any():
            raise ValueError(f'Conflicting {prefix} economy identifiers.')
        lookup=detail[identity+[prefix+'ISO',prefix+'Desc']].drop_duplicates(identity)
        merged=merged.merge(lookup,on=identity,how='left',validate='many_to_one')
    before=detail.groupby(['refYear','flowCode']).primaryValue.sum()
    after=merged.groupby(['refYear','flowCode']).primaryValue.sum()
    if not np.allclose(before,after,rtol=1e-12,atol=0.0001):
        raise AssertionError('Product aggregation changed monetary totals.')
    audit={'source_files':[item[1] for item in loaded], 'source_rows':len(raw),
           'world_rows_excluded':len(world),'bilateral_product_rows':len(detail),
           'aggregated_bilateral_rows':len(merged), 'hs_codes':sorted(EXPECTED_CODES),
           'sum_field':'primaryValue in USD','imports_and_exports_summed_separately':True,
           'same_year_flow_reporter_partner_products_summed':True,'duplicate_product_keys':0,
           'self_links_retained':True,'merged_table_exported':False,
           'totals':[{'year':int(y),'flow':f,'value_usd':float(v)} for (y,f),v in before.items()]}
    return merged,counts,world_counts,audit


def main():
    here=Path(__file__).resolve().parent
    default=here if all((here/f'TradeData ({i}).xlsx').is_file() for i in range(1,7)) else Path('D:/AI')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=default)
    parser.add_argument('--output',type=Path,default=here/'figures')
    parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    d,counts,world_counts,audit=merge_trade_data(args.input_dir)
    print(json.dumps(audit,ensure_ascii=False,indent=2))
    if not args.summary_only:
        for year in YEARS:
            module=importlib.import_module(f'plot_{year}')
            module.render_year(d,counts,world_counts,args.output)


if __name__=='__main__':
    main()
