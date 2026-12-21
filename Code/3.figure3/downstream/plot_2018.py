"""Draw one annual pair of HS850760 lithium-ion battery trade chord diagrams.

Run: python plot_YEAR.py
Or:  python plot_YEAR.py --input /path/to/input.xlsx --output /path/to/results
Only numpy, pandas, matplotlib, and openpyxl (for Excel input) are needed.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Wedge
from matplotlib.colors import to_rgb, to_hex

YEAR = 2018
TOP_N = 60
DPI = 600
FIGSIZE = (300 / 25.4, 160 / 25.4)
FONT_SIZE = 6.0
OTHER = 'Other'
BASE_COLORS = [
    '#0058A3', '#34C5A4', '#786EB8', '#77B73D', '#9153AA',
    '#61AAD1', '#00A073', '#9BDF85', '#8996CA', '#00B8C7',
    '#009A5B', '#9BCDD9', '#BDD5E9', '#00A073', '#E79255',
    '#BAD3E6', '#C7EDF1', '#FFE4E3', '#FDEEE4', '#97BCDD',
]
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': FONT_SIZE,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'savefig.facecolor': 'white',
    'axes.unicode_minus': False,
})


FRONT_COLORS = ['#0058A3', '#34C5A4', '#786EB8', '#77B73D', '#9153AA', '#61AAD1', '#00A073', '#00B8C7', '#009A5B', '#00A073', '#E79255', '#61AAD1']
LIGHT_COLORS = ['#8996CA', '#9BDF85', '#97BCDD', '#BAD3E6', '#BDD5E9', '#C7EDF1', '#FFE4E3', '#FDEEE4']


def panel_colors(names):
    """Use the same ranked dark-to-light palette in both panels.

    Strong colors distinguish the largest twelve economies. Lighter colors
    follow, and only light colors repeat for the remaining small economies.
    Other keeps its neutral gray and does not consume a color rank.
    """
    palette = FRONT_COLORS + LIGHT_COLORS
    tail = LIGHT_COLORS[-6:]
    colors = {}
    rank = 0
    for code in names:
        if code == OTHER:
            colors[code] = '#B7BEC4'
        else:
            colors[code] = palette[rank] if rank < len(palette) else tail[(rank-len(palette)) % len(tail)]
            rank += 1
    return colors


def load_data(path):
    if path.suffix.lower() == '.xlsx':
        d = pd.read_excel(path, sheet_name=0, engine='openpyxl')
    else:
        d = pd.read_csv(path, dtype={'reporterISO': str, 'partnerISO': str})
    required = ['refYear', 'flowCode', 'reporterCode', 'reporterISO',
                'reporterDesc', 'partnerCode', 'partnerISO', 'partnerDesc',
                'primaryValue', 'cmdCode', 'partner2Code', 'customsCode', 'motCode']
    missing = set(required) - set(d)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    for c in ['refYear', 'reporterCode', 'partnerCode', 'cmdCode', 'partner2Code', 'motCode']:
        d[c] = pd.to_numeric(d[c], errors='raise').astype(int)
    d['primaryValue'] = pd.to_numeric(d.primaryValue, errors='raise')
    valid = (d.cmdCode.eq(850760) & d.flowCode.isin(['M', 'X']) &
             d.partner2Code.eq(0) & d.customsCode.eq('C00') & d.motCode.eq(0))
    d = d.loc[valid].copy()
    counts = d.groupby(['refYear', 'flowCode']).size().to_dict()
    world_counts = d.loc[d.partnerCode.eq(0)].groupby(['refYear', 'flowCode']).size().to_dict()
    # World is a margin; isAggregate can also mean aggregation of national
    # commodity lines. Do NOT filter records by isAggregate/isReported.
    d = d.loc[d.partnerCode.ne(0)].copy()
    if not np.isfinite(d.primaryValue).all() or (d.primaryValue < 0).any():
        raise ValueError('Trade values must be finite and non-negative.')
    key = ['refYear', 'flowCode', 'reporterCode', 'partnerCode', 'cmdCode']
    if d.duplicated(key).any():
        raise ValueError('Duplicate bilateral records: inspect source before summing.')
    return d, counts, world_counts


def known_economy(iso):
    # Keep the source's separately identifiable reporting area S19. Do not
    # relabel it to a different economy. Other special/unspecified codes go
    # into Other, so their trade values remain represented.
    return (len(str(iso)) == 3 and str(iso).isalpha() and str(iso).isupper()) or iso == 'S19'


def rank_economies(d):
    r = d.groupby('reporterISO').primaryValue.sum()
    p = d.groupby('partnerISO').primaryValue.sum()
    strength = r.add(p, fill_value=0)
    strength = strength.loc[[known_economy(x) for x in strength.index]]
    return sorted(strength.index, key=lambda x: (-float(strength[x]), x)), strength


def rank_reporting_economies(d):
    """Rank only the reporting economy's own export OR import value."""
    values=d.groupby('reporterISO').primaryValue.sum()
    values=values.loc[[known_economy(x) for x in values.index]]
    return sorted(values.index,key=lambda x:(-float(values[x]),x)),values


def color_mapping(d):
    ranked, _ = rank_economies(d)
    return {}, ranked


def directed_edges(d, flow):
    t = d.loc[d.flowCode.eq(flow)].copy()
    if flow == 'M':
        source, target = 'partnerISO', 'reporterISO'
    else:
        source, target = 'reporterISO', 'partnerISO'
    e = t[[source, target, 'primaryValue']].copy()
    e.columns = ['source', 'target', 'value_usd']
    return e


def pool_edges(edges, selected):
    e = edges.copy()
    for c in ['source', 'target']:
        e[c] = e[c].where(e[c].isin(selected), OTHER)
    pooled = e.groupby(['source', 'target'], sort=True, as_index=False).value_usd.sum()
    if not np.isclose(pooled.value_usd.sum(), edges.value_usd.sum(), rtol=1e-12, atol=0.01):
        raise AssertionError('Pooling failed to preserve total trade value.')
    return pooled


def polar(angle, radius):
    return np.array([np.cos(angle) * radius, np.sin(angle) * radius])


def arc_points(a, b, radius, maximum_step=0.06):
    n = max(2, int(np.ceil(abs(b-a) / maximum_step)) + 1)
    return [polar(t, radius) for t in np.linspace(a, b, n)]



def economy_labels(d):
    labels = {}
    for prefix in ['reporter', 'partner']:
        for row in d[[prefix+'ISO', prefix+'Desc']].drop_duplicates().itertuples(index=False,name=None):
            labels[str(row[0])] = str(row[1])
    labels.update({'USA':'United States', 'KOR':'South Korea', 'HKG':'Hong Kong SAR',
        'MAC':'Macao SAR', 'RUS':'Russia', 'VNM':'Viet Nam', 'IRN':'Iran',
        'BOL':'Bolivia', 'COD':'DR Congo', 'TZA':'Tanzania', 'LAO':'Laos',
        'MDA':'Moldova', 'VEN':'Venezuela', 'DOM':'Dominican Republic',
        'GBR':'United Kingdom', 'S19':'Other Asia, nes', OTHER:'Other'})
    return labels

def proportional_sector_layout(degree):
    """Preserve proportional arcs; add only the spacing needed for exact labels.

    Labels are never shifted away from their own sector midpoints. An adaptive
    gap is added between tiny sectors so their directly aligned names remain
    readable. Gap sizes do not encode trade values.
    """
    proportions=degree/degree.sum()
    minimum_gap=np.deg2rad(0.58)
    minimum_center_spacing=np.deg2rad(2.9)
    low,high=0.0,2*np.pi
    for _ in range(90):
        total_span=(low+high)/2
        spans=proportions*total_span
        gaps=np.maximum(minimum_gap,minimum_center_spacing-(spans+np.roll(spans,-1))/2)
        if total_span+gaps.sum()>2*np.pi:
            high=total_span
        else:
            low=total_span
    scale=(low+high)/2/degree.sum()
    spans=degree*scale
    gaps=np.maximum(minimum_gap,minimum_center_spacing-(spans+np.roll(spans,-1))/2)
    assert np.isclose(spans.sum()+gaps.sum(),2*np.pi,atol=1e-10)
    return spans,gaps,scale

def alignment_gate(fig, axes, target):
    fig.canvas.draw()
    qa_dir = os.environ.get('FIGURE_QA_SCRIPTS')
    if qa_dir:
        sys.path.insert(0, qa_dir)
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=str(target),
                    tolerance_pt=1.5, gutter_tolerance_pt=1.5,
                    require_panel_labels=True, strict=True)
    else:
        rects = [a.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
                 for a in axes]
        values = np.array([[b.x0,b.y0,b.x1,b.y1] for b in rects])*72
        assert abs(values[0,1]-values[1,1]) < 1.5
        assert abs(values[0,3]-values[1,3]) < 1.5
        assert abs((values[0,2]-values[0,0])-(values[1,2]-values[1,0])) < 1.5
        target.write_text(json.dumps({'status':'PASS','rectangles_pt':values.tolist()},indent=2))


def select_common_economies(d):
    """Equal-weight eight normalized country participation distributions."""
    shares=[]
    for year in (2015,2018,2021,2025):
        for flow in ('X','M'):
            e=directed_edges(d.loc[d.refYear.eq(year)],flow)
            strength=e.groupby('source').value_usd.sum().add(
                e.groupby('target').value_usd.sum(),fill_value=0)
            shares.append(strength/(2*e.value_usd.sum()))
    score=pd.concat(shares,axis=1).fillna(0).mean(axis=1)
    ranked=sorted([k for k in score.index if known_economy(k)],
                  key=lambda k:(-float(score[k]),k))
    selected=ranked[:TOP_N]
    colors=panel_colors(selected+[OTHER])
    return selected,score,colors


def arrow_ribbon(ax,a0,a1,b0,b1,color,alpha,self_link=False):
    """Flat source; pointed target; both angular slots encode the same amount."""
    radius=0.952
    shoulder=0.921
    source=arc_points(a0,a1,radius,maximum_step=0.012)
    q0=polar(b0,shoulder)
    q1=polar(b1,shoulder)
    tip=polar((b0+b1)/2,radius)
    bend=0.66 if self_link else 0.32
    verts=source+[source[-1]*bend,q0*bend,q0,tip,q1,
                  q1*bend,source[0]*bend,source[0],source[0]]
    codes=[MplPath.MOVETO]+[MplPath.LINETO]*(len(source)-1)+[
        MplPath.CURVE4]*3+[MplPath.LINETO]*2+[
        MplPath.CURVE4]*3+[MplPath.CLOSEPOLY]
    # Apply a fixed tint once, then render opaquely to avoid alpha darkening.
    # The supplier's original hue, amount, shape and endpoints are preserved.
    ribbon_color=to_hex(np.asarray(to_rgb(color))*0.55+np.ones(3)*0.45)
    patch=PathPatch(MplPath(verts,codes),facecolor=ribbon_color,edgecolor='none',alpha=1.0,zorder=1)
    patch.set_gid(f'flow_arrow_{arrow_ribbon.counter}')
    arrow_ribbon.counter+=1
    ax.add_patch(patch)

arrow_ribbon.counter=0


def draw_directed_chord(ax,matrix,names,colors,labels):
    outgoing=matrix.sum(axis=1)
    incoming=matrix.sum(axis=0)
    strength=outgoing+incoming
    total=float(matrix.sum())
    assert np.all(strength>0)
    assert np.all(np.diff(strength)<=max(strength)*1e-12)
    spans,gaps,scale=proportional_sector_layout(strength)
    bounds=[]
    angle=np.pi/2
    for span,gap in zip(spans,gaps):
        bounds.append((angle,angle-span))
        angle-=span+gap
    sources,targets={},{}
    boundaries=[]
    n=len(names)
    for i in range(n):
        start,end=bounds[i]
        cursor=start
        for j in range(n-1,-1,-1):
            w=matrix[i,j]*scale
            if w>0:
                sources[i,j]=(cursor,cursor-w)
                cursor-=w
        split=cursor
        for j in range(n-1,-1,-1):
            w=matrix[j,i]*scale
            if w>0:
                targets[j,i]=(cursor,cursor-w)
                cursor-=w
        assert np.isclose(cursor,end,atol=1e-10)
        boundaries.append((start,split,end))
    assert set(sources)==set(targets)
    links=[]
    for i,j in sorted(sources,key=lambda ij:-matrix[ij]):
        value=float(matrix[i,j])
        share=value/total
        alpha=1.0  # Same opacity for every ribbon.
        arrow_ribbon(ax,*sources[i,j],*targets[i,j],colors[names[i]],alpha,i==j)
        assert np.isclose(sources[i,j][0]-sources[i,j][1],value*scale)
        assert np.isclose(targets[i,j][0]-targets[i,j][1],value*scale)
        links.append({'source':names[i],'target':names[j],'value_usd':value,
                      'source_slot_radians':sources[i,j],'target_slot_radians':targets[i,j],
                      'arrow_tip_angle':sum(targets[i,j])/2})
    node_rows=[]
    for i,(start,split,end) in enumerate(boundaries):
        if start>split:
            ax.add_patch(Wedge((0,0),1.018,np.degrees(split),np.degrees(start),
                width=.055,facecolor=colors[names[i]],edgecolor='none',zorder=3))
        if split>end:
            ax.add_patch(Wedge((0,0),1.018,np.degrees(end),np.degrees(split),
                width=.055,facecolor=colors[names[i]],alpha=.43,edgecolor='none',zorder=3))
        mid=(start+end)/2
        deg=np.degrees(mid)%360
        left=90<deg<270
        ax.text(*polar(mid,1.13),labels.get(names[i],names[i]),fontsize=FONT_SIZE,
            color='#30383E',ha='right' if left else 'left',va='center',
            rotation=deg+180 if left else deg,rotation_mode='anchor',zorder=5)
        node_rows.append({'code':names[i],'name':labels.get(names[i],names[i]),
            'outgoing_usd':float(outgoing[i]),'incoming_usd':float(incoming[i]),
            'participation_usd':float(strength[i]),'sector_radians':[start,end],
            'outgoing_incoming_boundary':split,'label_radians':mid,'color':colors[names[i]]})
    ax.set_xlim(-1.65,1.65)
    ax.set_ylim(-1.65,1.65)
    ax.set_aspect('equal',adjustable='box')
    ax.axis('off')
    return node_rows,links


def render_year(d,counts,world_counts,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    selected,score,colors=select_common_economies(d)
    labels=economy_labels(d)
    fig,axes=plt.subplots(1,2,figsize=FIGSIZE)
    fig.subplots_adjust(left=.012,right=.988,bottom=.025,top=.975,wspace=.065)
    stats={'year':YEAR,'hs_code':'850760','selection':'mean of eight annual-flow normalized two-end participation shares',
           'common_economies':selected,'selection_scores':{k:float(score[k]) for k in selected},
           'colors':colors,'arc_metric':'outgoing plus incoming within each separate report dataset',
           'ribbon_fill':'original supplier hue at fixed 55 percent color plus 45 percent white; opaque fill',
           'outgoing_arc':'solid country color','incoming_arc':'same color at alpha 0.43',
           'arrow_direction':'physical supplier to receiver; arrowhead at receiver',
           'panels':{}}
    for ax,flow,letter in zip(axes,['X','M'],['a','b']):
        edges=directed_edges(d[d.refYear.eq(YEAR)],flow)
        pooled=pool_edges(edges,set(selected))
        names=selected+[OTHER]
        matrix=pooled.pivot(index='source',columns='target',values='value_usd').reindex(
            index=names,columns=names,fill_value=0).fillna(0).to_numpy(float)
        strength=matrix.sum(axis=0)+matrix.sum(axis=1)
        order=sorted([i for i in range(len(names)) if strength[i]>0],
                     key=lambda i:(-float(strength[i]),names[i]))
        names=[names[i] for i in order]
        matrix=matrix[np.ix_(order,order)]
        nodes,links=draw_directed_chord(ax,matrix,names,colors,labels)
        ax.text(.005,.995,letter,transform=ax.transAxes,ha='left',va='top',
            fontsize=8,fontweight='bold',color='black')
        total=float(edges.value_usd.sum())
        known_source=edges.source.isin(selected)
        known_target=edges.target.isin(selected)
        stats['panels'][letter]={'flow':flow,'total_usd':total,'raw_bilateral_rows':len(edges),
            'world_rows_removed':int(world_counts.get((YEAR,flow),0)),
            'both_endpoints_individual_pct':float(edges.loc[known_source&known_target,'value_usd'].sum()/total*100),
            'other_as_source_pct':float(edges.loc[~known_source,'value_usd'].sum()/total*100),
            'other_as_target_pct':float(edges.loc[~known_target,'value_usd'].sum()/total*100),
            'not_drawn_zero_participation':[k for k in selected if k not in names],
            'self_link_usd':float(edges.loc[edges.source.eq(edges.target),'value_usd'].sum()),
            'node_order':names,'nodes':nodes,'links':links}
    fig.text(.5,.035,str(YEAR),ha='center',va='center',fontsize=11,fontweight='bold',color='#30383E')
    alignment_gate(fig,axes,out/f'trade_{YEAR}.alignment.json')
    fig.savefig(out/f'trade_{YEAR}.png',dpi=DPI)
    fig.savefig(out/f'trade_{YEAR}.pdf')
    fig.savefig(out/f'trade_{YEAR}.svg')
    plt.close(fig)
    (out/f'trade_{YEAR}.stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'year':YEAR,'common_economies':len(selected),
        'panels':{k:{n:v[n] for n in ('total_usd','both_endpoints_individual_pct','other_as_source_pct','other_as_target_pct','not_drawn_zero_participation')} for k,v in stats['panels'].items()}},ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    parser.add_argument('--input',type=Path,default=Path('D:/AI/3.xlsx'))
    parser.add_argument('--output',type=Path,default=here/'figures')
    args=parser.parse_args()
    d,counts,world_counts=load_data(args.input)
    render_year(d,counts,world_counts,args.output)


if __name__=='__main__':
    main()
