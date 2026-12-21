from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


STAGE = 'downstream'
YEARS = (2015, 2018, 2021, 2025)
GAMMAS = (2, 4, 7, 10)
BETA = 0.001
COLORS = ('#2d6334', '#a52524', '#b15c25', '#003152')
BACKGROUND = '#FFFFFF'
HS_CODES = {
    'upstream': {253090},
    'midstream': {280519, 282520, 282690, 282739, 283691, 293190},
    'downstream': {850760},
}


def identifiable_economy(iso):
    # S19 is Comtrade's separately identified reporting economy "Other Asia, nes".
    # Anonymous regional and residual categories are not individual economies.
    return (len(iso) == 3 and iso.isalpha() and iso.isupper()) or iso == 'S19'


def read_and_reconcile(input_dir):
    input_dir = Path(input_dir)
    if STAGE == 'upstream':
        paths = [input_dir / '1.xlsx']
    elif STAGE == 'downstream':
        paths = [input_dir / '3.xlsx']
    else:
        paths = [input_dir / f'TradeData ({i}).xlsx' for i in range(1, 7)]
    columns = ['typeCode', 'freqCode', 'refYear', 'flowCode', 'reporterCode',
               'reporterISO', 'reporterDesc', 'partnerCode', 'partnerISO',
               'partnerDesc', 'cmdCode', 'partner2Code', 'customsCode',
               'motCode', 'primaryValue']
    frames, files = [], []
    for path in paths:
        frame = pd.read_excel(path, sheet_name=0, usecols=columns, engine='openpyxl')
        frames.append(frame)
        files.append({'path': str(path), 'rows': len(frame),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    raw = pd.concat(frames, ignore_index=True)
    for field in ['refYear', 'reporterCode', 'partnerCode', 'cmdCode', 'partner2Code', 'motCode']:
        raw[field] = pd.to_numeric(raw[field], errors='raise').astype(int)
    raw['primaryValue'] = pd.to_numeric(raw['primaryValue'], errors='raise')
    if not np.isfinite(raw.primaryValue).all() or raw.primaryValue.lt(0).any():
        raise ValueError('Source contains non-finite or negative trade values.')
    scope = (raw.typeCode.eq('C') & raw.freqCode.eq('A') & raw.refYear.isin(YEARS)
             & raw.cmdCode.isin(HS_CODES[STAGE]) & raw.flowCode.isin(['X', 'M'])
             & raw.partner2Code.eq(0) & raw.customsCode.eq('C00') & raw.motCode.eq(0))
    data = raw.loc[scope].copy()
    if set(data.refYear) != set(YEARS) or set(data.cmdCode) != HS_CODES[STAGE]:
        raise ValueError('Missing study years or product codes.')
    if data[['reporterISO', 'partnerISO']].isna().any().any():
        raise ValueError('Missing economy identifiers.')
    if data.duplicated(['refYear', 'cmdCode', 'flowCode', 'reporterCode', 'partnerCode']).any():
        raise ValueError('Duplicate product/year/direction reports require inspection.')
    world = data.partnerCode.eq(0)
    detail = data.loc[~world].copy()

    def orient(part, export):
        part = part.copy()
        a, b = ('reporter', 'partner') if export else ('partner', 'reporter')
        part['source_code'], part['target_code'] = part[a+'Code'], part[b+'Code']
        part['source'], part['target'] = part[a+'ISO'], part[b+'ISO']
        part['source_name'], part['target_name'] = part[a+'Desc'], part[b+'Desc']
        return part.rename(columns={'primaryValue': 'amount'})[
            ['refYear', 'cmdCode', 'source_code', 'target_code', 'source',
             'target', 'source_name', 'target_name', 'amount']]

    x = orient(detail.loc[detail.flowCode.eq('X')], True)
    m = orient(detail.loc[detail.flowCode.eq('M')], False)
    keys = ['refYear', 'cmdCode', 'source_code', 'target_code']
    joined = x.merge(m, on=keys, how='outer', suffixes=('_x', '_m'), validate='one_to_one')
    has_x, has_m = joined.amount_x.notna(), joined.amount_m.notna()
    if (has_x & has_m & joined.amount_x.eq(0) & joined.amount_m.gt(0)).any():
        raise ValueError('Explicit zero export conflicts with positive mirror import.')
    result = joined[keys].copy()
    result['value_usd'] = joined.amount_x.where(has_x, joined.amount_m)
    for field in ['source', 'target', 'source_name', 'target_name']:
        result[field] = joined[field+'_x'].where(has_x, joined[field+'_m'])
    result['chosen_report'] = np.where(has_x, 'export', 'mirror_import')
    result['raw_export_value_usd'], result['raw_import_value_usd'] = joined.amount_x, joined.amount_m
    result = result.sort_values(keys).reset_index(drop=True)
    assert len(x) + int((~has_x & has_m).sum()) == len(result)
    assert int((has_x & has_m).sum()) + int((~has_x & has_m).sum()) == len(m)
    audit = {'stage': STAGE, 'source_files': files, 'raw_rows': len(raw),
             'scope_rows': len(data), 'outside_scope_rows': int((~scope).sum()),
             'world_rows_not_recounted': int(world.sum()),
             'export_rows': len(x), 'import_rows': len(m), 'union_records': len(result),
             'matched_pairs': int((has_x & has_m).sum()),
             'import_only_pairs': int((~has_x & has_m).sum()),
             'reconciliation': 'Keep export when present; otherwise use the observed mirror import. Reconcile per HS6 before summing products; never sum mirror reports.',
             'all_in_scope_non_world_reports_accounted_for': True}
    return result, audit


def build_matrix(records, year):
    part = records.loc[records.refYear.eq(year)].copy()
    self_report = part.source_code.eq(part.target_code)
    named = part.source.map(identifiable_economy) & part.target.map(identifiable_economy)
    unnamed = ~self_report & ~named
    eligible = ~self_report & named
    selected = part.loc[eligible & part.value_usd.gt(0)]
    codes = sorted(set(selected.source_code) | set(selected.target_code))
    index = {code: i for i, code in enumerate(codes)}
    names, isos = {}, {}
    for side in ['source', 'target']:
        for code, iso, name in selected[[side+'_code', side, side+'_name']].itertuples(index=False, name=None):
            if code in isos and isos[code] != iso:
                raise ValueError('Inconsistent identifiers for one economy code.')
            isos[code], names[code] = str(iso), str(name)
    w = np.zeros((len(codes), len(codes)), dtype=np.float64)
    for source, target, value in selected[['source_code', 'target_code', 'value_usd']].itertuples(index=False, name=None):
        w[index[source], index[target]] += value
    assert not np.any(np.diag(w)) and np.all(w >= 0)
    np.testing.assert_allclose(w.sum(), selected.value_usd.sum(), rtol=1e-12, atol=.001)
    accounted = part.loc[self_report, 'value_usd'].sum() + part.loc[unnamed, 'value_usd'].sum() + w.sum()
    np.testing.assert_allclose(accounted, part.value_usd.sum(), rtol=1e-12, atol=.001)
    audit = {'year': year, 'nodes': len(codes), 'positive_directed_edges': int((w > 0).sum()),
             'union_usd_before_model_filters': float(part.value_usd.sum()),
             'self_partner_records': int(self_report.sum()),
             'self_partner_usd_not_used_as_cross_border_exposure': float(part.loc[self_report, 'value_usd'].sum()),
             'unidentified_category_records': int(unnamed.sum()),
             'unidentified_category_usd_not_modelled_as_economies': float(part.loc[unnamed, 'value_usd'].sum()),
             'model_usd': float(w.sum()),
             'model_share_of_reconciled_value': float(w.sum()/part.value_usd.sum()),
             'zero_value_eligible_records': int((eligible & part.value_usd.eq(0)).sum()),
             'unidentified_categories': sorted(set(part.loc[unnamed, 'source_name'].where(~part.loc[unnamed, 'source'].map(identifiable_economy)).dropna())
                                              | set(part.loc[unnamed, 'target_name'].where(~part.loc[unnamed, 'target'].map(identifiable_economy)).dropna())),
             'nodes_data': [{'code': c, 'iso': isos[c], 'name': names[c]} for c in codes],
             'top60_selection': False, 'other_pooling': False}
    exclusions = part.loc[self_report | unnamed].copy()
    exclusions['reason'] = np.where(self_report.loc[exclusions.index], 'self_partner_not_cross_border', 'unidentified_statistical_category')
    return w, codes, isos, names, audit, exclusions


def simulate(w, gamma, beta=BETA):
    # Each source country is shocked once in a separate, reset experiment.
    # alpha*sum_i(W_ij for failed suppliers i) >= beta*(initial_import_j+initial_export_j)
    alpha = gamma * beta
    if not 0 < alpha <= 1 or beta <= 0:
        raise ValueError('Invalid shock or threshold parameter.')
    n = len(w)
    imports = w.sum(axis=0)
    exports = w.sum(axis=1)
    threshold = beta * (imports + exports)
    if n == 0 or np.any(threshold <= 0):
        raise ValueError('Every simulated node must have positive observed trade.')
    shock = alpha * w
    results = []
    for seed in range(n):
        failed = np.zeros(n, dtype=bool)
        failed[seed] = True
        failure_round = np.full(n, -1, dtype=int)
        failure_round[seed] = 0
        frontier = np.array([seed], dtype=int)
        import_loss = np.zeros(n, dtype=np.float64)
        rounds = 0
        while len(frontier):
            # A newly abnormal supplier reduces each export edge once.
            import_loss += shock[frontier].sum(axis=0)
            new = np.flatnonzero((~failed) & (import_loss >= threshold))
            if not len(new):
                break
            rounds += 1
            failed[new] = True
            failure_round[new] = rounds
            frontier = new
        size = int(failed.sum())
        assert 1 <= size <= n and size == int((failure_round >= 0).sum())
        results.append({'seed_index': seed, 'size': size, 'rounds': rounds,
                        'failure_round': failure_round.tolist()})
    return results


def cumulative_counts(sizes):
    sizes, counts = np.unique(np.asarray(sizes, dtype=int), return_counts=True)
    cumulative = np.cumsum(counts[::-1])[::-1]
    assert np.all(np.diff(cumulative) <= 0)
    return sizes, cumulative



YEAR=2025
SOURCE_CODE=842
SOURCE_RANK=3

import os
import sys
import textwrap
import networkx as nx
from matplotlib.collections import LineCollection,PolyCollection
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox


GAMMA=7
MAX_DISPLAY_ROUND=3
MAX_AFFECTED_DISPLAY=60
RANK_PALETTES={1: {0: '#3C3B8B', 1: '#3C3B8B', 2: '#917BBD', 3: '#E5CBE1'}, 2: {0: '#213468', 1: '#213468', 2: '#4392C6', 3: '#C6DBEE'}, 3: {0: '#046B38', 1: '#046B38', 2: '#58B668', 3: '#CCEA9C'}}
PALETTE=RANK_PALETTES[SOURCE_RANK].copy()
WHITE='#FFFFFF'
INK='#202B33'
IMPORT_REFERENCE=25e9
LOSS_REFERENCE=100e6
LAYOUT_SEED=20261116


def display_name(name):
    return {'USA':'United States','Rep. of Korea':'South Korea','Russian Federation':'Russia',
            'China, Hong Kong SAR':'Hong Kong SAR','China, Macao SAR':'Macao SAR',
            'Viet Nam':'Vietnam','Br. Virgin Isds':'British Virgin Islands','Cayman Isds':'Cayman Islands',
            'Cook Isds':'Cook Islands','Turks and Caicos Isds':'Turks and Caicos Islands',
            'Saint Vincent and the Grenadines':'St Vincent and the Grenadines',
            'Saint Kitts and Nevis':'St Kitts and Nevis','Saint Lucia':'St Lucia'}.get(name,name)


def node_area(value):
    return 18+1482*np.sqrt(np.asarray(value,dtype=float)/IMPORT_REFERENCE)


def edge_width(loss):
    return .38+2.2*np.sqrt(np.asarray(loss,dtype=float)/LOSS_REFERENCE)


def choose_sources(results,codes):
    return sorted(results,key=lambda r:(-r['size'],codes[r['seed_index']]))[:3]


def build_positions(codes,imports,areas,edges,source,points_per_unit,round_by_code):
    # Radial distance encodes the first affected round; amounts stay unchanged.
    graph=nx.Graph()
    graph.add_nodes_from(codes)
    graph.add_edges_from((a,b) for a,b,loss in edges)
    initial={source:np.zeros(2)}
    for j,c in enumerate(sorted(c for c in codes if c!=source),1):
        angle=j*np.pi*(3-np.sqrt(5))
        initial[c]=np.array([np.cos(angle),np.sin(angle)])
    desired=nx.spring_layout(graph,pos=initial,fixed=[source],seed=LAYOUT_SEED,
                             iterations=300,k=.45,weight=None,method='force')
    angle_by_code={c:float(np.arctan2(desired[c][1],desired[c][0])) for c in codes if c!=source}
    radii={c:float(np.sqrt(areas[c])/2/points_per_unit) for c in codes}
    layers=[t for t in [1,2,3] if any(round_by_code[c]==t for c in codes)]
    grouped={t:sorted([c for c in codes if round_by_code[c]==t],key=lambda c:(-areas[c],c)) for t in layers}
    # Preserve topology-based circular order while spreading each layer over 360 degrees.
    for t in layers:
        circular=sorted(grouped[t],key=lambda c:(angle_by_code[c],c))
        spacing=np.array([2*radii[c]+.14 for c in circular])
        base=2*np.pi*(np.cumsum(spacing)-spacing/2)/spacing.sum()
        base_by_code=dict(zip(circular,base))
        alignment=0j
        for a,b,loss in edges:
            if b in base_by_code and a!=source and round_by_code[a]<t:
                alignment+=np.sqrt(loss)*np.exp(1j*(angle_by_code[a]-base_by_code[b]))
        if abs(alignment)<1e-12:
            alignment=sum(np.exp(1j*(angle_by_code[c]-base_by_code[c])) for c in circular)
        phase=float(np.angle(alignment))
        for c in circular:
            angle_by_code[c]=float(base_by_code[c]+phase)
    demand={t:sum((radii[c]+.10)**2 for c in grouped[t]) for t in layers}
    start_radius=max(.42,radii[source]+.23)
    outer_radius=2.02
    radial_gap=.15
    minimum_band=.16
    theta=np.linspace(0,2*np.pi,480,endpoint=False)

    def make_bands(weights):
        def bounds(scale):
            cursor=start_radius
            bands={}
            for t in layers:
                edge=max(cursor+minimum_band,np.sqrt(cursor**2+scale*weights[t]))
                bands[t]=(cursor,edge)
                cursor=edge+radial_gap
            return bands,cursor-radial_gap
        low,high=0.,100.
        for _ in range(70):
            middle=(low+high)/2
            if bounds(middle)[1]>outer_radius:
                high=middle
            else:
                low=middle
        return bounds(low)[0]

    weights=demand.copy()
    for attempt in range(12):
        bands=make_bands(weights)
        for clearance in [.14,.11,.085,.065]:
            positions={source:np.zeros(2)}
            failed_layer=None
            for t in layers:
                inner,outer=bands[t]
                rr=np.linspace(inner,outer,25)
                grid=np.vstack([np.column_stack([r*np.cos(theta),r*np.sin(theta)]) for r in rr])
                norm=np.linalg.norm(grid,axis=1)
                for c in grouped[t]:
                    existing=list(positions)
                    centers=np.array([positions[v] for v in existing])
                    distance=np.linalg.norm(grid[:,None,:]-centers[None,:,:],axis=2)
                    required=np.array([radii[c]+radii[v]+clearance+(.23 if v==source else 0.) for v in existing])
                    available=np.all(distance>=required[None,:],axis=1)
                    if not available.any():
                        failed_layer=t
                        break
                    candidates=grid[available]
                    candidate_norm=norm[available]
                    target_angle=angle_by_code[c]
                    target_radius=(inner+outer)/2
                    target=target_radius*np.array([np.cos(target_angle),np.sin(target_angle)])
                    score=np.sum((candidates-target)**2,axis=1)+.15*(candidate_norm-target_radius)**2
                    positions[c]=candidates[int(np.argmin(score))].copy()
                if failed_layer is not None:
                    break
            if failed_layer is None:
                return positions
        weights[failed_layer]*=1.4
    raise RuntimeError('Unable to fit all unchanged-size nodes into ordered round layers.')


def boxes_overlap(a,b,pad):
    return a.x0-pad<b.x1 and a.x1+pad>b.x0 and a.y0-pad<b.y1 and a.y1+pad>b.y0


def label_countries(fig,ax,codes,positions,areas,imports,names,isos,source):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    frame=ax.get_window_extent(renderer)
    centers={c:ax.transData.transform(positions[c]) for c in codes}
    radii={c:np.sqrt(areas[c])/2*fig.dpi/72 for c in codes}
    full=set(codes) if len(codes)<=61 else set(sorted(codes,key=lambda c:(-imports[c],c))[:12])|{source}
    occupied=[]
    record={}
    def find_position(c,text,global_search=False):
        box=text.get_window_extent(renderer)
        width,height=box.width,box.height
        center=centers[c]
        choices=[]
        if c==source and np.hypot(width/2,height/2)+2*fig.dpi/72<radii[c]:
            choices.append(center)
        angle=np.arctan2(positions[c][1],positions[c][0]) if c!=source else np.pi/2
        directions=[angle,angle+.8,angle-.8,np.pi/2,-np.pi/2,0,np.pi,angle+1.6,angle-1.6,angle+np.pi]
        for gap in [2.2,4,7,11,17,24,33,45,60,78]:
            for theta in directions:
                unit=np.array([np.cos(theta),np.sin(theta)])
                distance=radii[c]+gap*fig.dpi/72+abs(unit[0])*width/2+abs(unit[1])*height/2
                choices.append(center+unit*distance)
        if global_search:
            gx=np.linspace(frame.x0+width/2+2,frame.x1-width/2-2,80)
            gy=np.linspace(frame.y0+height/2+2,frame.y1-height/2-2,65)
            grid=np.array([(x,y) for y in gy for x in gx])
            choices.extend(grid[np.argsort(np.linalg.norm(grid-center,axis=1),kind='stable')])
        for candidate in choices:
            test=Bbox.from_bounds(*(candidate-[width/2,height/2]),width,height)
            if test.x0<frame.x0+1 or test.x1>frame.x1-1 or test.y0<frame.y0+1 or test.y1>frame.y1-1:
                continue
            if any(boxes_overlap(test,old,.7*fig.dpi/72) for old in occupied):
                continue
            hit=False
            for other,point in centers.items():
                if other==c:
                    continue
                nearest=np.clip(point,[test.x0,test.y0],[test.x1,test.y1])
                if np.linalg.norm(point-nearest)<radii[other]+.6*fig.dpi/72:
                    hit=True
                    break
            if not hit:
                occupied.append(test)
                return candidate,width,height
        return None,width,height
    for c in [source]+sorted([c for c in codes if c!=source],key=lambda c:(c not in full,-imports[c],c)):
        label='\n'.join(textwrap.wrap(display_name(names[c]),18,break_long_words=False)) if c in full else isos[c]
        size=7.4 if c==source else 6.3 if c in full else 5.5
        text=ax.text(*positions[c],label,ha='center',va='center',fontsize=size,
                     fontweight='bold' if c==source or (c in full and imports[c]>=1e8) else 'normal',
                     color=INK,linespacing=1.35,zorder=8)
        picked,width,height=find_position(c,text)
        full_name_shown=c in full
        if picked is None and c!=source and c in full:
            label=isos[c]
            text.set_text(label)
            text.set_fontsize(5.5)
            picked,width,height=find_position(c,text)
            full_name_shown=False
        if picked is None:
            picked,width,height=find_position(c,text,global_search=True)
        if picked is None:
            raise RuntimeError('No clear label position: '+str(c)+' '+label)
        center=centers[c]
        inside=np.linalg.norm(picked-center)<1e-6
        xy=ax.transData.inverted().transform(picked)
        text.set_position(xy)
        if inside:
            text.set_color(WHITE)
        else:
            text.set_bbox({'facecolor':WHITE,'edgecolor':'none','pad':.22,'alpha':.98})
        distance=np.linalg.norm(picked-center)
        if distance>radii[c]+10*fig.dpi/72:
            unit=(picked-center)/distance
            begin=center+unit*(radii[c]+.5*fig.dpi/72)
            offset=min(width/2/max(abs(unit[0]),1e-8),height/2/max(abs(unit[1]),1e-8))
            end=picked-unit*(offset+1.2*fig.dpi/72)
            line=ax.transData.inverted().transform([begin,end])
            ax.add_collection(LineCollection([line],colors='#AAB3BA',linewidths=.25,
                              linestyles=(0,(1,2)),zorder=6,rasterized=True))
        record[str(c)]={'text':label,'full_name':display_name(names[c]),'xy':xy.tolist(),'full_name_shown':full_name_shown}
    assert len(record)==len(codes)
    return record


def arrow_layers(fig,ax,codes,positions,areas,edges,round_by_code):
    pixels_to_pt=72/fig.dpi
    centers={c:ax.transData.transform(positions[c])*pixels_to_pt for c in codes}
    radii={c:np.sqrt(areas[c])/2 for c in codes}
    to_data=lambda p:ax.transData.inverted().transform(np.asarray(p)/pixels_to_pt)
    segments=[]
    triangles=[]
    colors=[]
    widths=[]
    records=[]
    density=len(edges)
    base_alpha=.62 if density<=100 else .25 if density<=300 else .11 if density<=700 else .075
    strongest={}
    for a,b,loss in edges:
        strongest[b]=max(strongest.get(b,0.),loss)
    for a,b,loss in sorted(edges,key=lambda e:e[2]):
        start,end=centers[a],centers[b]
        vector=end-start
        length=np.linalg.norm(vector)
        radial=.045 if density<=100 else .025*(-1 if (a+b)%2 else 1)
        control=(start+end)/2+radial*np.array([vector[1],-vector[0]])
        def bezier(t):
            t=np.asarray(t)[:,None]
            return (1-t)**2*start+2*(1-t)*t*control+t**2*end
        grid=np.linspace(0,1,35)
        points=bezier(grid)
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        begin=radii[a]+1.0
        stop=arc[-1]-radii[b]-1.2
        if stop<=begin+2:
            raise RuntimeError('Arrow too short after node shrinkage.')
        t0,t1=np.interp([begin,stop],arc,grid)
        path=bezier(np.linspace(t0,t1,19))
        tangent=(path[-1]-path[-2])/np.linalg.norm(path[-1]-path[-2])
        perp=np.array([-tangent[1],tangent[0]])
        width=float(edge_width(loss))
        head_length=(4.6 if density<=100 else 3.2)+width*.7
        head_length=min(head_length,(stop-begin)*.35)
        tip=path[-1]
        triangle=[tip,tip-tangent*head_length+perp*head_length*.36,
                  tip-tangent*head_length-perp*head_length*.36]
        from matplotlib.colors import to_rgb
        alpha=min(.9,base_alpha+.7*np.sqrt(loss/LOSS_REFERENCE))
        if a==SOURCE_CODE:
            alpha=max(alpha,.62)
        elif loss==strongest[b]:
            alpha=max(alpha,.36)
        color=(*to_rgb(PALETTE[round_by_code[b]]),alpha)
        segments.append(to_data(path))
        triangles.append(to_data(triangle))
        widths.append(width)
        colors.append(color)
        records.append({'source':a,'target':b,'modeled_loss_usd':loss,'color':PALETTE[round_by_code[b]],
                        'width_pt':width,'alpha':alpha})
    ax.add_collection(LineCollection(segments,colors=colors,linewidths=widths,zorder=1,rasterized=True))
    ax.add_collection(PolyCollection(triangles,facecolors=colors,edgecolors='none',zorder=2,rasterized=True))
    return records


def select_affected(w,codes,rounds,source):
    # Import loss accumulated before each economy first crosses its threshold.
    # Every supplier in the complete simulated network contributes to this value.
    prior=(rounds[:,None]>=0)&(rounds[:,None]<rounds[None,:])
    losses=GAMMA*BETA*np.sum(np.where(prior,w,0.),axis=0)
    eligible=np.flatnonzero((rounds>=1)&(rounds<=MAX_DISPLAY_ROUND))
    ordered=sorted(eligible.tolist(),key=lambda i:(-float(losses[i]),codes[i]))
    chosen=ordered[:MAX_AFFECTED_DISPLAY]
    visible=np.zeros(len(codes),dtype=bool)
    visible[chosen]=True
    visible[codes.index(source)]=True
    return visible,losses,ordered


def render(year,net,result,rank,output_dir,audit_dir=None):
    global YEAR,SOURCE_CODE,PALETTE
    YEAR=year
    PALETTE=RANK_PALETTES[rank].copy()
    w,all_codes=net['w'],net['codes']
    SOURCE_CODE=all_codes[result['seed_index']]
    source=SOURCE_CODE
    rounds=np.array(result['failure_round'])
    index={c:i for i,c in enumerate(all_codes)}
    visible,loss_at_failure,selection_order=select_affected(w,all_codes,rounds,source)
    codes=[c for c,yes in zip(all_codes,visible) if yes]
    round_by_code={c:int(rounds[index[c]]) for c in codes}
    imports={c:float(w[:,index[c]].sum()) for c in codes}
    areas={c:float(node_area(imports[c])) for c in codes}
    mask=(w>0)&(rounds[:,None]>=0)&(rounds[:,None]<rounds[None,:])&visible[:,None]&visible[None,:]
    edges=[(all_codes[i],all_codes[j],float(GAMMA*BETA*w[i,j])) for i,j in np.argwhere(mask)]
    omitted=int((rounds>MAX_DISPLAY_ROUND).sum())
    omitted_by_rank=max(0,len(selection_order)-MAX_AFFECTED_DISPLAY)
    assert len(codes)+omitted+omitted_by_rank==result['size']
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                         'font.size':7,'pdf.fonttype':42,'svg.fonttype':'none',
                         'figure.facecolor':WHITE,'axes.facecolor':WHITE,'savefig.facecolor':WHITE})
    fig=plt.figure(figsize=(180/25.4,180/25.4))
    ax=fig.add_axes([.035,.06,.93,.84])
    ax.set_xlim(-2.65,2.65)
    ax.set_ylim(-2.5,2.5)
    ax.set_aspect('equal',adjustable='box')
    ax.set_axis_off()
    fig.canvas.draw()
    ppu=(ax.transData.transform([1,0])[0]-ax.transData.transform([0,0])[0])*72/fig.dpi
    positions=build_positions(codes,imports,areas,edges,source,ppu,round_by_code)
    records=arrow_layers(fig,ax,codes,positions,areas,edges,round_by_code)
    for t in [1,2,3,0]:
        group=[c for c in codes if round_by_code[c]==t]
        if group:
            xy=np.array([positions[c] for c in group])
            ax.scatter(xy[:,0],xy[:,1],s=[areas[c] for c in group],c=PALETTE[t],
                       edgecolors=WHITE,linewidths=.65,zorder=4,rasterized=True)
    ax.scatter(0,0,s=areas[source]+100,facecolors='none',edgecolors=PALETTE[0],
               linewidths=.8,zorder=4,rasterized=True)
    labels=label_countries(fig,ax,codes,positions,areas,imports,net['names'],net['isos'],source)
    fig.text(.045,.95,str(year),ha='left',va='center',fontsize=10,fontweight='bold',color=INK)
    note=f'First three rounds only; up to 60 largest import-loss exposures plus source. Omitted by ranking: {omitted_by_rank}; omitted in rounds 4+: {omitted}. Full simulation retained.'
    # Retain the existing network geometry; remove unused header/footer whitespace.
    export_box=Bbox.from_bounds(0,0,fig.get_figwidth(),fig.get_figheight())
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    iso=net['isos'][source].lower()
    family={1:'purple',2:'blue',3:'green'}[rank]
    stem=f'{STAGE}_{year}_{rank:02d}_{family}_{iso}_network'
    fig.savefig(output/f'{stem}.png',dpi=600,facecolor=WHITE,bbox_inches=export_box,pad_inches=0)
    if audit_dir:
        folder=Path(audit_dir)
        folder.mkdir(parents=True,exist_ok=True)
        fig.savefig(folder/f'{stem}.pdf',dpi=600,facecolor=WHITE,bbox_inches=export_box,pad_inches=0)
        fig.savefig(folder/f'{stem}.svg',dpi=600,facecolor=WHITE,bbox_inches=export_box,pad_inches=0)
        figure={'stage':STAGE,'year':year,'source_code':source,'source_iso':net['isos'][source],
                'source_name':net['names'][source],'rank':rank,'gamma':GAMMA,'beta':BETA,
                'A_full':result['size'],'T_full':result['rounds'],'N_full_network':len(all_codes),
                'shown_nodes':len(codes),'shown_edges':len(edges),'omitted_later_nodes':omitted,
                'omitted_by_rank':omitted_by_rank,'eligible_affected_count':len(selection_order),
                'selection_ranking':[{'code':all_codes[i],'round':int(rounds[i]),'loss_at_failure_usd':float(loss_at_failure[i])} for i in selection_order],
                'selected_affected_codes':[all_codes[i] for i in selection_order[:MAX_AFFECTED_DISPLAY]],
                'palette':PALETTE,'family':{1:'purple',2:'blue',3:'green'}[rank],
                'display_cutoff':MAX_DISPLAY_ROUND,'note':note,'single_panel_alignment':'not applicable',
                'nodes':[{'code':c,'name':net['names'][c],'round':round_by_code[c],'color':PALETTE[round_by_code[c]],
                          'imports_usd':imports[c],'area_pt2':areas[c],'xy':positions[c].tolist(),
                          'loss_at_failure_usd':float(loss_at_failure[index[c]])} for c in codes],
                'edges':records,'labels':labels,
                'node_area':'18+1482*sqrt(imports/25e9)','width':'.38+2.2*sqrt(modeled_loss/100e6)',
                'points_per_unit':float(ppu),'radial_layout':True,
                'position_semantics':'First affected round fixes radial band: dark round1 inside, medium round2 middle, pale round3 outside. Source at zero; not geography or economic-core status.',
                'edge_semantics':'Observed supply links contributing cumulative loss before target failure; not unique causal paths.'}
        (folder/f'{stem}.json').write_text(json.dumps(figure,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.close(fig)
    print(output/f'{stem}.png',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-dir',type=Path,default=Path('D:/AI'))
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--audit-dir',type=Path,default=None)
    parser.add_argument('--all-years',action='store_true')
    parser.add_argument('--top-three',action='store_true')
    args=parser.parse_args()
    if args.audit_dir:
        args.audit_dir.mkdir(parents=True,exist_ok=True)
    records,source_audit=read_and_reconcile(args.input_dir)
    annual=[]
    for year in YEARS if args.all_years else [YEAR]:
        w,codes,isos,names,audit,exclusions=build_matrix(records,year)
        results=simulate(w,GAMMA)
        net={'w':w,'codes':codes,'isos':isos,'names':names}
        chosen=choose_sources(results,codes)
        jobs=list(enumerate(chosen,1)) if args.top_three else [(SOURCE_RANK,next(r for r in results if codes[r['seed_index']]==SOURCE_CODE))]
        for rank,result in jobs:
            render(year,net,result,rank,args.output_dir,args.audit_dir)
        annual.append(audit)
        if args.audit_dir:
            np.savez_compressed(args.audit_dir/f'{year}_network.npz',weights=w,codes=codes)
            (args.audit_dir/f'{year}_results.json').write_text(json.dumps(results),encoding='utf-8')
    if args.audit_dir:
        (args.audit_dir/'audit.json').write_text(json.dumps({'source':source_audit,'annual':annual,'gamma':GAMMA,
            'beta':BETA,'display_only_rounds_0_to_3':True,'top60_display_only':True,'full_simulations_not_truncated':True},
            ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
