from pathlib import Path
import argparse
import hashlib
import json
import textwrap
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MplPath
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_hex

YEAR=2021
STAGE='downstream'
PANEL_LETTER='c'
YEARS=[2015,2018,2021,2025]
OTHER='Other'
BASE_COLOR='#b15c25'
DPI=600
SEED=20251108
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':7,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'#E1E1E1','axes.facecolor':'#E1E1E1','savefig.facecolor':'#E1E1E1'})


AVAILABILITY_CHECKED_ON='2026-11-09'
AVAILABILITY_SOURCES=[{'year': 2015, 'url': 'https://comtradeapi.un.org/public/v1/getDA/C/A/HS?period=2015', 'sha256': '31096c3ccff766f33e165fe367348cc2fd1e6fcacbaec12fb2770a0410d9d662'}, {'year': 2018, 'url': 'https://comtradeapi.un.org/public/v1/getDA/C/A/HS?period=2018', 'sha256': '3e6e381ab5aee1f355b65c6198872b96894eb4783c42e326d966c28427032682'}, {'year': 2021, 'url': 'https://comtradeapi.un.org/public/v1/getDA/C/A/HS?period=2021', 'sha256': '76ae02c5e53bb51a7f4fece532dd47a9e476bd92e3be2bda22e29cbe26d5b90a'}, {'year': 2025, 'url': 'https://comtradeapi.un.org/public/v1/getDA/C/A/HS?period=2025', 'sha256': 'a7af3cd334a499ba6cbffd0c217095890d932a6a4941cdbd50f82d9b4f18f6da'}]
# Embedded public UN availability snapshot; no network call is needed to reproduce the figures.
PUBLISHED_REPORTERS={2015: [4, 8, 12, 20, 24, 28, 31, 32, 36, 40, 44, 48, 50, 51, 52, 56, 60, 68, 70, 72, 76, 84, 90, 96, 97, 100, 104, 108, 112, 116, 120, 124, 132, 136, 140, 144, 152, 156, 170, 174, 178, 180, 188, 191, 196, 203, 204, 208, 214, 218, 222, 231, 233, 242, 246, 251, 258, 266, 268, 270, 275, 276, 288, 296, 300, 304, 308, 320, 324, 328, 332, 340, 344, 348, 352, 360, 364, 368, 372, 376, 380, 384, 388, 392, 398, 400, 404, 410, 414, 417, 418, 422, 426, 428, 440, 442, 446, 450, 454, 458, 462, 470, 478, 480, 484, 490, 496, 498, 499, 500, 504, 508, 512, 516, 524, 528, 533, 540, 554, 558, 562, 566, 579, 585, 586, 591, 600, 604, 608, 616, 620, 624, 634, 642, 643, 646, 659, 662, 670, 678, 682, 686, 688, 690, 694, 699, 702, 703, 704, 705, 710, 716, 724, 729, 740, 748, 752, 757, 762, 764, 768, 780, 784, 788, 792, 800, 804, 807, 818, 826, 834, 842, 854, 858, 882, 887, 894, 975], 2018: [4, 8, 20, 24, 28, 31, 32, 36, 40, 44, 48, 50, 51, 52, 56, 60, 64, 68, 70, 72, 76, 84, 90, 96, 97, 100, 104, 108, 112, 116, 120, 124, 132, 140, 152, 156, 170, 174, 178, 180, 188, 191, 192, 196, 203, 204, 208, 212, 214, 218, 222, 231, 233, 242, 246, 251, 258, 266, 268, 270, 275, 276, 288, 296, 300, 304, 308, 320, 328, 340, 344, 348, 352, 360, 364, 372, 376, 380, 384, 388, 392, 398, 400, 404, 410, 414, 417, 418, 422, 426, 428, 430, 434, 440, 442, 446, 450, 454, 458, 462, 466, 470, 478, 480, 484, 490, 496, 498, 499, 500, 504, 508, 512, 516, 524, 528, 531, 533, 554, 558, 562, 566, 579, 585, 586, 591, 600, 604, 608, 616, 620, 624, 626, 634, 642, 643, 646, 662, 670, 678, 682, 686, 688, 690, 694, 699, 702, 703, 704, 705, 710, 716, 724, 729, 740, 748, 752, 757, 762, 764, 768, 776, 780, 784, 788, 792, 800, 804, 807, 818, 826, 834, 842, 854, 858, 860, 882, 887, 894, 975], 2021: [8, 20, 24, 28, 31, 32, 36, 40, 44, 48, 51, 52, 56, 60, 68, 70, 72, 76, 84, 96, 97, 100, 104, 108, 112, 116, 120, 124, 132, 136, 140, 144, 152, 156, 170, 174, 178, 180, 188, 191, 192, 196, 203, 204, 208, 212, 214, 218, 222, 231, 233, 242, 246, 251, 258, 262, 266, 268, 270, 275, 276, 288, 296, 300, 308, 320, 328, 340, 344, 348, 352, 360, 364, 368, 372, 376, 380, 384, 388, 392, 398, 400, 404, 410, 414, 417, 418, 422, 426, 428, 430, 440, 442, 446, 450, 454, 458, 462, 466, 470, 478, 480, 484, 490, 496, 498, 499, 500, 504, 508, 512, 516, 524, 528, 533, 554, 558, 562, 566, 579, 586, 591, 598, 600, 604, 608, 616, 620, 626, 634, 642, 643, 646, 670, 678, 682, 686, 688, 690, 699, 702, 703, 704, 705, 710, 716, 724, 740, 748, 752, 757, 762, 764, 768, 776, 780, 784, 788, 792, 800, 804, 807, 818, 826, 834, 842, 854, 858, 860, 882, 894, 975], 2025: [20, 24, 31, 32, 36, 40, 44, 51, 52, 56, 60, 64, 68, 70, 76, 84, 96, 97, 100, 104, 116, 124, 132, 144, 152, 156, 170, 174, 180, 188, 191, 196, 203, 204, 208, 214, 218, 222, 233, 234, 242, 246, 251, 258, 268, 276, 288, 300, 320, 328, 344, 348, 352, 360, 372, 376, 380, 384, 388, 392, 398, 404, 410, 414, 417, 428, 430, 440, 442, 446, 450, 454, 458, 462, 470, 478, 480, 484, 498, 499, 504, 508, 512, 516, 528, 554, 558, 562, 566, 579, 586, 591, 600, 604, 608, 616, 620, 642, 646, 678, 682, 686, 688, 690, 699, 702, 703, 705, 710, 716, 724, 728, 740, 752, 757, 764, 768, 776, 780, 792, 800, 807, 818, 826, 834, 842, 854, 858, 860, 882, 894]}

def read_product_sources(path):
    codes={'upstream':{253090},'midstream':{280519,282520,282690,282739,283691,293190},'downstream':{850760}}[STAGE]
    paths=[Path(path)/f'TradeData ({i}).xlsx' for i in range(1,7)] if STAGE=='midstream' else [Path(path)]
    required=['typeCode','freqCode','refYear','flowCode','reporterCode','reporterISO','reporterDesc',
              'partnerCode','partnerISO','partnerDesc','cmdCode','classificationCode',
              'partner2Code','customsCode','motCode','primaryValue','isReported','isAggregate']
    frames=[];files=[]
    for file in paths:
        d=pd.read_excel(file,sheet_name=0,usecols=required,engine='openpyxl')
        frames.append(d)
        files.append({'file':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'rows':len(d)})
    raw=pd.concat(frames,ignore_index=True)
    for column in ['refYear','reporterCode','partnerCode','cmdCode','partner2Code','motCode']:
        raw[column]=pd.to_numeric(raw[column],errors='raise').astype(int)
    raw['primaryValue']=pd.to_numeric(raw.primaryValue,errors='raise')
    if not np.isfinite(raw.primaryValue).all() or raw.primaryValue.lt(0).any():
        raise ValueError('Non-finite or negative source trade amount.')
    valid=(raw.typeCode.eq('C')&raw.freqCode.eq('A')&raw.refYear.isin(YEARS)&raw.cmdCode.isin(codes)&
           raw.flowCode.isin(['X','M'])&raw.partner2Code.eq(0)&raw.customsCode.eq('C00')&raw.motCode.eq(0))
    data=raw.loc[valid].copy()
    if set(data.refYear)!=set(YEARS) or set(data.cmdCode)!=codes:
        raise ValueError('Missing study years or product codes in input files.')
    if data[['reporterISO','partnerISO']].isna().any().any():
        raise ValueError('Missing economy identifiers: inspect before grouping.')
    keys=['refYear','cmdCode','flowCode','reporterCode','partnerCode']
    if data.duplicated(keys).any():
        raise ValueError('Duplicate product/direction/year reports; inspect before reconciliation.')
    audit={'source_files':files,'source_rows':len(raw),'rows_in_scope':len(data),
           'rows_outside_scope':int((~valid).sum()),'hs_codes':sorted(codes),'duplicate_product_keys':0,
           'valuation':'Source primaryValue in USD; original valuation retained, no CIF/FOB conversion.',
           'hs_versions':sorted(data.classificationCode.unique().tolist()),
           'world_rows_excluded':int(data.partnerCode.eq(0).sum())}
    return data,audit


def reconcile_reports(data):
    # Union of both report sets, with export priority per product/direction/year.
    # Availability is diagnostic only: an unmatched import is an observation,
    # not automatic proof that the exporting country failed to report.
    published={(int(y),int(c)) for y,codes in PUBLISHED_REPORTERS.items() for c in codes}
    local_export={(int(y),int(c)) for y,c in data.loc[data.flowCode.eq('X'),['refYear','reporterCode']].itertuples(index=False,name=None)}
    world=data.partnerCode.eq(0)
    domestic=data.reporterCode.eq(data.partnerCode)&~world
    # Preserve self-partner reports as loops without calling them domestic flows.
    detail=data.loc[~world].copy()
    keys=['refYear','cmdCode','source_code','target_code']
    fields=['refYear','cmdCode','source_code','target_code','source','target','source_name','target_name',
            'amount','hs_version','reported_flag','aggregate_flag']
    def orient(part,export):
        part=part.copy()
        a,b=('reporter','partner') if export else ('partner','reporter')
        part['source_code']=part[a+'Code'];part['target_code']=part[b+'Code']
        part['source']=part[a+'ISO'];part['target']=part[b+'ISO']
        part['source_name']=part[a+'Desc'];part['target_name']=part[b+'Desc']
        part=part.rename(columns={'primaryValue':'amount','classificationCode':'hs_version',
                                  'isReported':'reported_flag','isAggregate':'aggregate_flag'})
        return part[fields]
    x=orient(detail.loc[detail.flowCode.eq('X')],True)
    m=orient(detail.loc[detail.flowCode.eq('M')],False)
    joined=x.merge(m,on=keys,how='outer',suffixes=('_x','_m'),validate='one_to_one',indicator=True)
    has_x=joined.amount_x.notna();has_m=joined.amount_m.notna()
    both=has_x&has_m
    only_m=~has_x&has_m
    exporter_published=pd.Series([(int(r.refYear),int(r.source_code)) in published for r in joined.itertuples()],index=joined.index)
    exporter_locally_reported=pd.Series([(int(r.refYear),int(r.source_code)) in local_export for r in joined.itertuples()],index=joined.index)
    supplement=only_m
    conflicts=both&joined.amount_x.eq(0)&joined.amount_m.gt(0)
    if conflicts.any():
        raise ValueError('Explicit export zero conflicts with positive mirror imports; resolve before drawing a complete positive-flow graph.')
    chosen=joined.loc[has_x|supplement].copy()
    is_export=chosen.amount_x.notna()
    chosen['value_usd']=chosen.amount_x.where(is_export,chosen.amount_m)
    for name in ['source','target','source_name','target_name','hs_version','reported_flag','aggregate_flag']:
        chosen[name]=chosen[name+'_x'].where(is_export,chosen[name+'_m'])
    chosen['chosen_report']=np.where(is_export,'export','mirror_import')
    chosen['reported_by_code']=chosen.source_code.where(is_export,chosen.target_code)
    confirmed=(~exporter_published&~exporter_locally_reported).reindex(chosen.index)
    chosen['mirror_context']=np.where(is_export,'export_primary',np.where(confirmed,'no_published_exporter_year_dataset','unmatched_bilateral_import_only'))
    chosen['counterpart_value_usd']=chosen.amount_m.where(is_export,np.nan)
    chosen['raw_export_value_usd']=chosen.amount_x
    chosen['raw_import_value_usd']=chosen.amount_m
    records=chosen[keys+['source','target','source_name','target_name','value_usd','chosen_report',
                        'reported_by_code','mirror_context','hs_version','reported_flag','aggregate_flag',
                        'raw_export_value_usd','raw_import_value_usd']].copy()
    # Reconcile at HS6 level first; product sums are taken only after this step.
    records=records.sort_values(keys).reset_index(drop=True)
    summaries=[]
    for year in YEARS:
        take=joined.refYear.eq(year);use=records.refYear.eq(year)
        export_sum=float(joined.loc[take&has_x,'amount_x'].sum())
        addition=float(joined.loc[take&supplement,'amount_m'].sum())
        assert np.isclose(records.loc[use,'value_usd'].sum(),export_sum+addition,rtol=1e-12,atol=.001)
        unresolved=take&only_m&~supplement
        summaries.append({'year':year,'export_product_records':int((take&has_x).sum()),
            'matched_reports':int((take&both).sum()),'export_usd':export_sum,
            'mirror_product_records_added':int((take&supplement).sum()),'mirror_usd_added':addition,
            'reconciled_usd':float(records.loc[use,'value_usd'].sum()),
            'unresolved_import_only_records':int(unresolved.sum()),
            'unresolved_import_only_usd':float(joined.loc[unresolved,'amount_m'].sum()),
            'explicit_export_zero_import_positive_conflicts':int((take&both&joined.amount_x.eq(0)&joined.amount_m.gt(0)).sum()),
            'mirror_records_without_published_exporter_year':int((take&supplement&~exporter_published&~exporter_locally_reported).sum()),
            'mirror_records_with_available_exporter_year_or_local_exports':int((take&supplement&(exporter_published|exporter_locally_reported)).sum()),
            'matched_different_hs_versions':int((take&both&joined.hs_version_x.ne(joined.hs_version_m)).sum())})
    zero_conflicts=joined.loc[both&joined.amount_x.eq(0)&joined.amount_m.gt(0),keys+['amount_x','amount_m']]
    unresolved=joined.loc[only_m&~supplement,keys+['amount_m']].copy()
    unresolved['reason']='Annual dataset available or local export evidence exists; missing bilateral row not proven missing report.'
    source_switches=int(records.groupby(['cmdCode','source_code','target_code']).chosen_report.nunique().gt(1).sum())
    assert len(records)==len(joined)
    assert int(both.sum())+int(supplement.sum())==len(m)
    product_audit=records.to_dict('records')
    for record in product_audit:
        for field in ['raw_export_value_usd','raw_import_value_usd']:
            if pd.isna(record[field]):record[field]=None
    provenance={'availability_checked_on':AVAILABILITY_CHECKED_ON,'availability_sources':AVAILABILITY_SOURCES,
        'rule':'Full union of product/year/direction keys in supplied export and mirror-import reports. Keep export when present; otherwise keep the original mirror import, whether or not exporter annual data is available. Explicit zero/positive conflicts block rendering.',
        'availability_is_not_zero_trade':'Availability is diagnostic, not a condition for union inclusion. Unmatched bilateral imports are not labelled confirmed non-reporting unless annual dataset and local exports are both absent.',
        'matched_report_rule':'Keep export; never sum, average or select the maximum of mirror observations.',
        'pairing_key':keys,'product_reconciliation_precedes_aggregation':True,
        'coverage':'Every in-scope non-World export/import report, including self-partner reports, belongs to exactly one retained product/year/direction key; both reported amounts retained in provenance.',
        'unique_union_product_directions':len(records),'input_export_records_accounted_for':len(x),
        'input_import_records_accounted_for':len(m),
        'annual':summaries,'source_switching_product_directions':source_switches,
        'excluded_original_self_rows':[],'excluded_original_self_count':0,
        'original_self_rows_retained':data.loc[domestic].to_dict('records'),
        'original_self_count_retained':int(domestic.sum()),'zero_conflicts':zero_conflicts.to_dict('records'),
        'unresolved_import_only':unresolved.to_dict('records'),
        'selected_product_records':product_audit}
    return records,provenance


def load_source(path):
    data,audit=read_product_sources(path)
    records,provenance=reconcile_reports(data)
    audit['reconciliation']=provenance
    return records,audit


def prepare(path):
    data,source_audit=load_source(path)
    scores=pd.Series(dtype=float)
    for year,part in data.groupby('refYear'):
        strength=part.groupby('source').value_usd.sum().add(part.groupby('target').value_usd.sum(),fill_value=0)
        share=strength/(2*part.value_usd.sum())
        scores=scores.add(share/len(YEARS),fill_value=0)
    eligible=[c for c in scores.index if known_economy(str(c))]
    selected=sorted(eligible,key=lambda c:(-scores[c],c))[:60]
    labels={}
    for prefix in ['source','target']:
        for code,name in data[[prefix,prefix+'_name']].drop_duplicates().itertuples(index=False,name=None):
            labels[str(code)]=str(name)
    labels.update({'USA':'United States','KOR':'South Korea','HKG':'Hong Kong SAR','MAC':'Macao SAR',
        'RUS':'Russia','VNM':'Viet Nam','IRN':'Iran','BOL':'Bolivia','COD':'DR Congo','TZA':'Tanzania',
        'LAO':'Laos','MDA':'Moldova','VEN':'Venezuela','DOM':'Dominican Republic','GBR':'United Kingdom',
        'S19':'Other Asia, nes',OTHER:'Other'})
    pooled={};annual={}
    for year,part in data.groupby('refYear'):
        e=part[['source','target','value_usd']].copy()
        for field in ['source','target']:
            e[field]=e[field].where(e[field].isin(selected),OTHER)
        e=e.groupby(['source','target'],as_index=False).value_usd.sum()
        assert np.isclose(e.value_usd.sum(),part.value_usd.sum(),rtol=1e-12,atol=.001)
        pooled[int(year)]=e;annual[int(year)]=float(part.value_usd.sum())
    original_self=pd.DataFrame(source_audit['reconciliation']['excluded_original_self_rows'])
    return selected,labels,pooled,annual,scores,original_self,source_audit


def known_economy(code):
    return (len(code)==3 and code.isalpha() and code.isupper()) or code=='S19'


def common_positions(selected,pooled,annual):
    graph=nx.Graph()
    graph.add_nodes_from(selected+[OTHER])
    for year,edges in pooled.items():
        for s,t,value in edges.itertuples(index=False,name=None):
            if s!=t and value>0:
                graph.add_edge(s,t)
    positions=nx.spring_layout(graph,seed=SEED,iterations=1500,k=.28,weight=None,method='force')
    points=np.array(list(positions.values()))
    center=(points.min(axis=0)+points.max(axis=0))/2
    factor=2/(points.max(axis=0)-points.min(axis=0)).max()
    positions={c:(xy-center)*factor for c,xy in positions.items()}
    names=selected+[OTHER]
    maximum=0.0
    node_max={c:0.0 for c in names}
    for edges in pooled.values():
        strength=edges.groupby('source').value_usd.sum().add(edges.groupby('target').value_usd.sum(),fill_value=0)
        maximum=max(maximum,float(strength.max()))
        for c in names:
            node_max[c]=max(node_max[c],float(strength.get(c,0.0)))
    points_per_unit=(245/25.4*72*.905)/2.44
    radii={c:np.sqrt(2400*node_max[c]/maximum)/2/points_per_unit for c in names}
    for iteration in range(1000):
        changed=False
        for i,a in enumerate(names):
            for b in names[i+1:]:
                delta=positions[b]-positions[a]
                distance=float(np.linalg.norm(delta))
                needed=radii[a]+radii[b]+2/points_per_unit
                if distance<needed-1e-10:
                    direction=delta/distance if distance>1e-12 else np.array([1.,0.])
                    shift=direction*(needed-distance)*.501
                    positions[a]-=shift
                    positions[b]+=shift
                    changed=True
        if not changed:
            break
    else:
        raise RuntimeError('Node separation did not converge.')
    return positions


def rect_overlap(a,b,pad=1.8):
    return a.x0-pad<b.x1 and a.x1+pad>b.x0 and a.y0-pad<b.y1 and a.y1+pad>b.y0


def place_labels(fig,ax,names,positions,areas,values):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    occupied=[]; record={}
    node_pixels={c:ax.transData.transform(positions[c]) for c in names}
    radii={c:np.sqrt(areas[c])/2*fig.dpi/72 for c in names}
    frame=ax.get_window_extent(renderer)
    for code in sorted(names,key=lambda c:(-values[c],c)):
        label='Other' if code==OTHER else ax._country_names.get(code,code)
        label='\n'.join(textwrap.wrap(label,18,break_long_words=False))
        x,y=positions[code]
        text=ax.text(x,y,label,ha='center',va='center',fontsize=7,
            color='#1F1F1F',zorder=5,linespacing=1.30)
        box=text.get_window_extent(renderer)
        width,height=box.width,box.height
        center=node_pixels[code]
        candidates=[]
        if width+4*fig.dpi/72<2*radii[code] and height+3*fig.dpi/72<2*radii[code]:
            candidates.append((0.0,center))
        for distance_pt in [3,7,12,18,25,34,45,58,74]:
            distance=radii[code]+distance_pt*fig.dpi/72
            for angle in np.deg2rad([90,-90,0,180,45,135,-45,-135,67.5,112.5,22.5,157.5,-22.5,-157.5,-67.5,-112.5]):
                direction=np.array([np.cos(angle),np.sin(angle)])
                offset=distance+abs(direction[0])*width/2+abs(direction[1])*height/2
                candidate=center+direction*offset
                candidates.append((distance_pt+.8*abs(np.cos(angle)),candidate))
        chosen=None
        for cost,candidate in candidates:
            left,bottom=candidate-[width/2,height/2]
            from matplotlib.transforms import Bbox
            box=Bbox.from_bounds(left,bottom,width,height)
            if box.x0<frame.x0+4 or box.x1>frame.x1-4 or box.y0<frame.y0+4 or box.y1>frame.y1-4:
                continue
            if any(rect_overlap(box,old) for old in occupied):
                continue
            intersects=False
            for other,point in node_pixels.items():
                if other==code:continue
                nearest=np.clip(point,[box.x0,box.y0],[box.x1,box.y1])
                if np.linalg.norm(point-nearest)<radii[other]+2*fig.dpi/72:
                    intersects=True;break
            if not intersects:
                chosen=candidate;occupied.append(box);break
        if chosen is None:
            raise RuntimeError('No clear label position for '+code)
        xy=ax.transData.inverted().transform(chosen)
        text.set_position(xy)
        # Change ink color only for text centered inside its owning node.
        if np.linalg.norm(chosen-center)<1e-6:
            rgb=np.array(ax._node_colors[code][:3])
            linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            luminance=float(linear@np.array([.2126,.7152,.0722]))
            text.set_color('#FFFFFF' if luminance<.24 else '#39302A')
        # A displaced label is linked back to its exact owning node.
        displacement=np.linalg.norm(chosen-center)
        if displacement>radii[code]+12*fig.dpi/72:
            direction=(chosen-center)/displacement
            start=center+direction*(radii[code]+1*fig.dpi/72)
            # Stop the leader at the label's bounding rectangle.
            end=chosen-direction*min(width/2/max(abs(direction[0]),1e-9),height/2/max(abs(direction[1]),1e-9))
            segment=ax.transData.inverted().transform([start,end])
            ax.plot(segment[:,0],segment[:,1],color='#BBA69B',lw=.35,zorder=1)
        record[code]={'label':label,'xy':xy.tolist()}
    return record


def render(path,output,audit_dir):
    selected,labels,pooled,annual,scores,self_rows,source_audit=prepare(path)
    positions=common_positions(selected,pooled,annual)
    names=selected+[OTHER]
    edge=pooled[YEAR]
    outgoing=edge.groupby('source').value_usd.sum().reindex(names,fill_value=0)
    incoming=edge.groupby('target').value_usd.sum().reindex(names,fill_value=0)
    totals=outgoing+incoming
    assert np.isclose(totals.sum(),2*annual[YEAR],rtol=1e-12)
    maximum=0.0
    for year,e in pooled.items():
        strength=e.groupby('source').value_usd.sum().add(e.groupby('target').value_usd.sum(),fill_value=0)
        maximum=max(maximum,float(strength.max()))
    areas={c:2400*float(totals[c])/maximum for c in names}
    base=np.array(to_rgb(BASE_COLOR))
    cmap=LinearSegmentedColormap.from_list(f'year{YEAR}',[to_hex(.24+.76*base),to_hex(.12+.88*base),to_hex(.05+.95*base)])
    value_max=float(totals.max())
    node_color={c:cmap(float(totals[c])/value_max) for c in names}
    fig,ax=plt.subplots(figsize=(250/25.4,245/25.4))
    fig.subplots_adjust(left=.035,right=.965,top=.94,bottom=.035)
    ax.set_xlim(-1.22,1.22);ax.set_ylim(-1.22,1.22)
    ax.set_aspect('equal',adjustable='box');ax.axis('off')
    ax.set_rasterization_zorder(2)
    positive=edge[edge.value_usd.gt(0)].sort_values('value_usd')
    edge_max=float(positive.value_usd.max())
    for s,t,value in positive.itertuples(index=False,name=None):
        fraction=float(value)/edge_max
        color=BASE_COLOR
        width=.16+2.6*np.sqrt(fraction)
        alpha=.16+.78*fraction**.28
        if s==t:
            x,y=positions[s]
            center=np.array([x,y],dtype=float)
            norm=float(np.linalg.norm(center))
            normal=-center/norm if norm>.7 else np.array([0.,1.])
            tangent=np.array([normal[1],-normal[0]])
            radius=np.sqrt(areas[s])/2/((245/25.4*72*.905)/2.44)+.004
            start=center+normal*radius*.5-tangent*radius*.866
            end=center+normal*radius*.5+tangent*radius*.866
            control_a=center+normal*(radius+.22)-tangent*(radius+.12)
            control_b=center+normal*(radius+.22)+tangent*(radius+.12)
            loop=MplPath([start,control_a,control_b,end],
                [MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4])
            patch=FancyArrowPatch(path=loop,arrowstyle='-|>',mutation_scale=4+5*np.sqrt(fraction),
                color=color,lw=width,alpha=alpha,zorder=1)
        else:
            patch=FancyArrowPatch(positions[s],positions[t],connectionstyle='arc3,rad=0.10',
                arrowstyle='-|>',mutation_scale=3.2+5*np.sqrt(fraction),
                shrinkA=np.sqrt(areas[s])/2+.6,shrinkB=np.sqrt(areas[t])/2+.7,
                color=color,lw=width,alpha=alpha,zorder=1)
        ax.add_patch(patch)
    ordered=sorted(names,key=lambda c:totals[c])
    ax.scatter([positions[c][0] for c in ordered],[positions[c][1] for c in ordered],
        s=[areas[c] for c in ordered],c=[node_color[c] for c in ordered],edgecolors='none',zorder=3)
    ax._country_names=labels
    ax._node_colors=node_color
    label_positions=place_labels(fig,ax,names,positions,areas,totals)
    fig.text(.055,.955,PANEL_LETTER,ha='left',va='center',fontsize=12,fontweight='bold')
    fig.text(.10,.955,str(YEAR),ha='left',va='center',fontsize=10,fontweight='bold')
    fig.canvas.draw()
    output.mkdir(parents=True,exist_ok=True)
    stem=output/f'{STAGE}_{YEAR}_combined_force'
    if audit_dir:
        audit_dir.mkdir(parents=True,exist_ok=True)
        import os,sys
        qa=os.environ.get('FIGURE_QA_SCRIPTS')
        if qa:
            sys.path.insert(0,qa)
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig,json_out=str(audit_dir/'alignment.json'),strict=True)
    fig.savefig(stem.with_suffix('.png'),dpi=DPI)
    fig.savefig(stem.with_suffix('.pdf'),dpi=DPI)
    fig.savefig(stem.with_suffix('.svg'),dpi=DPI)
    plt.close(fig)
    if audit_dir:
        report={'year':YEAR,'stage':STAGE,'source_audit':source_audit,
            'report_basis':'Export-priority union of both report sets; unmatched mirror imports retained without claiming proven non-reporting','selection_years':YEARS,
            'selection_rule':'mean of four annual endpoint-strength shares; eligible economies ranked descending, ISO ties',
            'selected':selected,'selection_scores':{c:float(scores[c]) for c in scores.index},
            'year_total_usd':annual[YEAR],'all_year_totals':annual,
            'excluded_original_self_rows':self_rows.to_dict('records'),
            'pooling':'All nonselected endpoints pooled to Other; Other internal trade shown as an aggregate loop',
            'area_rule':'area = 2400 * (outgoing+incoming) / common four-year maximum; no minimum size added',
            'common_maximum_usd':maximum,'layout':'unweighted FR force layout of four-year union; fixed seed; positions reusable across years',
            'positions':{c:np.asarray(positions[c]).tolist() for c in names},'labels':label_positions,
            'nodes':[{'code':c,'name':labels.get(c,c),'outgoing_usd':float(outgoing[c]),'incoming_usd':float(incoming[c]),'total_usd':float(totals[c]),'area_pt2':areas[c]} for c in names],
            'edges':edge.to_dict('records'),'positive_edges_drawn':len(positive)}
        (audit_dir/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(str(stem.with_suffix('.png')),flush=True)
    print('Nodes:',len(names),'positive directed links:',len(positive),'total USD:',annual[YEAR],flush=True)


def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=Path('D:/AI/3.xlsx'))
    parser.add_argument('--output',type=Path,default=here)
    parser.add_argument('--audit-dir',type=Path)
    args=parser.parse_args()
    render(args.input,args.output,args.audit_dir)


if __name__=='__main__':
    main()
