"""Rebuild the four-year Figure 7 and its data tables using the supplied inputs.

Run python figure7.py next to the inputs folder. Requires numpy, pandas, matplotlib.
Recompute each full cascade and check the published point coordinates against
the source matrices and archived cascade sizes. A score is required for display
only. Run with --wgi-workbook PATH to also verify the original World Bank file.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.lines import Line2D
from matplotlib.path import Path as PlotPath

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
YEARS = (2015, 2018, 2021, 2025)
STAGES = ("upstream", "midstream", "downstream")
CASE_ISO = "ARG"
CASE_COLOR = "#753F80"
EXPORT_CUT = .007
LOSS_THRESHOLD = .001
SPEC = {
    "equal": ("HHI", (1/3, 1/3, 1/3)),
    "top_supplier": ("top_supplier_share", (1/3, 1/3, 1/3)),
    "import_half": ("HHI", (.5, .25, .25)),
    "concentration_half": ("HHI", (.25, .5, .25)),
    "politics_half": ("HHI", (.25, .25, .5)),
}
SHORT_NAMES = {"USA":"United States", "United Kingdom":"UK", "Rep. of Korea":"South Korea",
               "Russian Federation":"Russia", "United Rep. of Tanzania":"Tanzania",
               "United Arab Emirates":"UAE", "China, Hong Kong SAR":"Hong Kong SAR",
               "Dem. Rep. of the Congo":"DR Congo", "Viet Nam":"Vietnam"}

# Preferred text offsets in points for nearby markers. Coordinates of the data
# always stay fixed, including the observations with zero reach.
LABEL_OFFSETS = {
    ("upstream", 2018, "USA"): (11, 0),
    ("upstream", 2018, "ESP"): (-12, -10),
    ("midstream", 2015, "DEU"): (-5, -13),
    ("midstream", 2021, "DEU"): (3, -19),
    ("midstream", 2021, "CHN"): (7, -4),
    ("midstream", 2025, "DEU"): (-8, -12),
    ("downstream", 2025, "DEU"): (-6, 9),
    ("downstream", 2025, "USA"): (-7, -1),
    ("downstream", 2025, "ZAF"): (18, 25),
    ("downstream", 2025, "ARG"): (15, 10),
}

def verify_wgi(path, wgi):
    from openpyxl import load_workbook
    source_info = (INPUT / "sources.txt").read_text(encoding="utf-8")
    expected = source_info.split("SHA-256: ")[-1].strip()
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("The WGI source file does not match the archived workbook.")
    book = load_workbook(path, read_only=True, data_only=True)
    rows = iter(book["pv"].values)
    headings = list(next(rows))
    code = headings.index("Economy (code)")
    year = headings.index("Year")
    score = headings.index("Governance score (0-100)")
    source = {(r[code], r[year]): r[score] for r in rows if r[year] in YEARS}
    book.close()
    if len(source) != len(wgi):
        raise ValueError("Unexpected WGI sample size.")
    for row in wgi.itertuples():
        if abs(source[row.iso, row.year] - row.score) > 1e-10:
            raise ValueError(f"Score mismatch for {row.iso} in {row.year}.")
    print(f"Verified {len(wgi)} WGI scores against the 0-100 column of sheet pv.")


def cascade_membership(weights, trade):
    """One row per origin. The origin itself is excluded from its final reach."""
    reached = np.zeros(weights.shape, dtype=bool)
    for origin in range(len(trade)):
        active = np.zeros(len(trade), dtype=bool)
        active[origin] = True
        while True:
            losses = EXPORT_CUT * weights[active].sum(axis=0)
            new = (~active) & (losses >= LOSS_THRESHOLD * trade)
            if not new.any():
                break
            active |= new
        active[origin] = False
        reached[origin] = active
    return reached


def compute(wgi_workbook=None):
    seeds = pd.read_csv(INPUT/"seeds.csv", keep_default_na=False)
    wgi = pd.read_csv(INPUT/"wgi_political_stability.csv",keep_default_na=False)
    assert not wgi.duplicated(["iso","year"]).any() and wgi.score.between(0,100).all()
    if wgi_workbook:
        verify_wgi(wgi_workbook, wgi)
    groups=[]
    for stage in STAGES:
        for year in YEARS:
            rows=seeds.loc[(seeds.stage==stage)&(seeds.year==year)].set_index("code")
            with np.load(INPUT/f"{stage}_{year}.npz") as z:
                w=z["weights"]
                codes=z["codes"]
            assert set(codes)==set(rows.index) and len(rows)==len(codes)==len(set(codes))
            assert w.shape==(len(codes),len(codes)) and np.isfinite(w).all() and (w>=0).all()
            assert not np.any(np.diag(w))
            df=rows.loc[codes].reset_index().copy()
            imports=w.sum(axis=0)
            exports=w.sum(axis=1)
            assert np.all(imports+exports>0)
            shares=np.divide(w, imports, out=np.full_like(w,np.nan,dtype=float),where=imports>0)
            df["imports_usd"]=imports
            df["exports_usd"]=exports
            df["D"]=imports/(imports+exports)
            df["HHI"]=(shares**2).sum(axis=0)
            df["top_supplier_share"]=shares.max(axis=0)
            df["S_other_share"]=1-df["top_supplier_share"]
            reached = cascade_membership(w, imports + exports)
            df["affected_others"] = reached.sum(axis=1)
            np.testing.assert_array_equal(df.affected_others, df.size_including_seed - 1)
            scored_codes = wgi.loc[wgi.year.eq(year), "iso"]
            eligible = (imports > 0) & df.iso.isin(scored_codes).to_numpy()
            df["affected_plotted"] = reached[:, eligible].sum(axis=1)
            df["affected_unplotted"] = reached[:, ~eligible].sum(axis=1)
            assert (df.affected_plotted + df.affected_unplotted).equals(df.affected_others)
            df["positive_exports"] = exports > 0
            assert df.loc[~df.positive_exports, "affected_others"].eq(0).all()
            df["affected_fraction"]=df.affected_others/(len(codes)-1)
            groups.append(df)
    data=pd.concat(groups,ignore_index=True).merge(wgi[["iso","year","score"]],on=["iso","year"],how="left",validate="many_to_one")
    data.rename(columns={"score":"WGI_PV_0_100"},inplace=True)
    data["G"]=1-data.WGI_PV_0_100/100
    data["wgi_matched"] = data.G.notna()
    data["reason_excluded"]=["; ".join(reasons) for reasons in (
        [msg for cond,msg in [(zero,"no recorded imports"),(missing,"no matching WGI score")] if cond]
        for zero,missing in zip(data.imports_usd.eq(0),data.G.isna()))]
    data["plotted"]=data.reason_excluded.eq("")
    for spec,(concentration,(wd,wc,wg)) in SPEC.items():
        data["score_"+spec]=wd*data.D+wc*data[concentration]+wg*data.G
        assert data["score_"+spec].notna().equals(data.plotted)
    thresholds=[]
    for stage in STAGES:
        eligible=data[data.stage.eq(stage)&data.plotted]
        positive_reach = eligible.loc[eligible.affected_others > 0, "affected_others"]
        impact = float(positive_reach.quantile(.75, interpolation="linear"))
        for spec in SPEC:
            xcol="score_"+spec
            cutoff=float(eligible[xcol].quantile(.75, interpolation="linear"))
            flagged=(data[xcol]>=cutoff)&(data.affected_others>=impact)
            data.loc[data.stage.eq(stage),"flag_"+spec]=flagged[data.stage.eq(stage)]
            thresholds.append(dict(stage=stage,spec=spec,score_n=len(eligible),
                                   positive_reach_n=len(positive_reach),
                                   vulnerability_cutoff=cutoff,affected_cutoff=impact))
    for spec in SPEC:
        data["flag_"+spec]=data["flag_"+spec].astype(bool)
    flag_cols=["flag_"+spec for spec in SPEC]
    data["flagged_in_n_specs"]=data[flag_cols].sum(axis=1).where(data.plotted)
    coverage=[]; sensitivity=[]
    for (stage,year),g in data.groupby(["stage","year"],sort=False):
        plotted=g[g.plotted]
        positives=plotted[plotted.affected_others>0]
        zero_imports = g.imports_usd.eq(0)
        no_score = ~g.wgi_matched
        leader = plotted.loc[plotted.affected_others.idxmax()]
        coverage.append(dict(
            stage=stage, year=year, network=len(g), all_seeds=len(g),
            exporting_origins=int(g.positive_exports.sum()),
            wgi_matched=int(g.wgi_matched.sum()), missing_WGI=int(no_score.sum()),
            zero_imports=int(zero_imports.sum()),
            zero_imports_with_WGI=int((zero_imports & g.wgi_matched).sum()),
            zero_imports_missing_WGI=int((zero_imports & no_score).sum()),
            plotted=len(plotted), excluded=len(g)-len(plotted),
            plotted_exporters=int(plotted.positive_exports.sum()),
            plotted_zero_exports=int((~plotted.positive_exports).sum()),
            zero_impact_plotted=len(plotted)-len(positives), positive_impact_plotted=len(positives),
            flagged=int(g.flag_equal.sum()), top_plotted_origin=leader["name"],
            top_plotted_reach=leader.affected_others,
            max_impact_excluded=g.loc[~g.plotted,"affected_others"].max()))
        assert len(plotted) == int(g.wgi_matched.sum()) - int((zero_imports & g.wgi_matched).sum())
        base=set(plotted.loc[plotted.flag_equal,"code"])
        for spec in SPEC:
            flags=set(plotted.loc[plotted["flag_"+spec],"code"])
            overlap=base&flags
            names=lambda codes:" | ".join(sorted(plotted.loc[plotted.code.isin(codes),"name"]))
            sensitivity.append(dict(stage=stage,year=year,spec=spec,flagged=len(flags),common_with_base=len(overlap),
                                    added=names(flags-base),removed=names(base-flags),
                                    jaccard=len(overlap)/len(base|flags) if base|flags else np.nan,
                                    rank_correlation=plotted.score_equal.rank().corr(plotted["score_"+spec].rank())))
    return data,pd.DataFrame(thresholds),pd.DataFrame(coverage),pd.DataFrame(sensitivity)

def label_points(ax, selected, visible):
    renderer=ax.figure.canvas.get_renderer()
    bounds=ax.get_window_extent().padded(-2)
    anchors=ax.transData.transform(visible[["score_equal","affected_others"]].values)
    occupied=[text.get_window_extent(renderer).padded(2) for text in ax.texts]
    leaders=[]
    labels=selected.assign(case=selected.iso.eq(CASE_ISO),
                           leader=selected.affected_others.eq(visible.affected_others.max())).sort_values(
        ["leader","case","flag_equal","affected_others","code"],ascending=[False,False,False,False,True])
    for row in labels.itertuples():
        x,y=row.score_equal,row.affected_others
        name=SHORT_NAMES.get(row.name,row.name)
        if row.leader:
            name = f"{name} ({row.affected_others})"
        point=ax.transData.transform((x,y))
        offsets=[(6,6),(-6,6),(6,-7),(-6,-7),(12,1),(-12,1),
                 (6,14),(-6,14),(6,-15),(-6,-15),(12,22),(-12,22),(12,-22),(-12,-22),
                 (10,30),(-10,30),(10,-30),(-10,-30),(30,8),(-30,8),(30,-8),(-30,-8)]
        offsets.extend((dx,dy) for dy in (4,12,-12,21,-21,32,-32,41,-41,51,-51)
                       for dx in (8,-8,22,-22,40,-40,60,-60))
        if row.case:
            offsets=[(8,13),(-8,13),(8,19),(-8,19),(8,26),(-8,26)]
        ink=CASE_COLOR if row.case else "#9B4426" if row.flag_equal else "#1C4057"
        if row.leader:
            offsets=[(5,8),(-5,8),(5,14),(-5,14)] + offsets
        preferred = LABEL_OFFSETS.get((row.stage, row.year, row.iso))
        if preferred:
            offsets.insert(0, preferred)
        label=ax.annotate(name,(x,y),xytext=offsets[0],textcoords="offset points",va="center",
                          fontsize=8.9 if row.case or row.leader else 8.6,
                          fontweight="bold" if row.flag_equal or row.case or row.leader else "normal",
                          color=ink,zorder=7,
                          path_effects=[effects.withStroke(linewidth=1.6, foreground="white", alpha=.9)])
        candidates=[]
        for rank,(dx,dy) in enumerate(offsets):
            label.set_position((dx,dy))
            label.set_ha("left" if dx>0 else "right")
            box=label.get_window_extent(renderer).padded(1.5)
            if not (bounds.contains(*box.min) and bounds.contains(*box.max)):
                continue
            prior=sum(box.overlaps(p) for p in occupied)
            hits=((anchors[:,0]>=box.x0)&(anchors[:,0]<=box.x1)&
                  (anchors[:,1]>=box.y0)&(anchors[:,1]<=box.y1)).sum()
            endpoint=np.clip(point,box.min,box.max)
            segment=PlotPath([point,endpoint])
            crosses=sum(segment.intersects_bbox(other,filled=True) for other in occupied)
            crosses+=sum(line.intersects_bbox(box,filled=True) or line.intersects_path(segment,filled=False)
                         for line in leaders)
            candidates.append((prior,int(hits),crosses,rank,dx,dy,box,segment))
        if not candidates:
            raise RuntimeError(f"No on-panel label position for {name}")
        prior,_,_,_,dx,dy,box,segment=min(candidates,key=lambda item:item[:4])
        if prior:
            raise RuntimeError(f"Overlapping country labels for {name}")
        label.set_position((dx,dy))
        label.set_ha("left" if dx>0 else "right")
        occupied.append(box)
        if row.case or abs(dy)>=12 or abs(dx)>=10:
            leaders.append(segment)
            ax.annotate("",(x,y),xytext=(dx,dy),textcoords="offset points",
                        arrowprops=dict(arrowstyle="-",lw=.75 if row.case else .55,
                                        color=CASE_COLOR if row.case else "#80919B",
                                        shrinkA=1.7,shrinkB=4.4 if row.case else 2.3),zorder=4)

def draw(data,thresholds):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.linewidth":.65,
                         "pdf.fonttype":42,"ps.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#253945",
                         "xtick.color":"#526571","ytick.color":"#526571","savefig.facecolor":"white"})
    grey,blue,orange="#8295A1","#336F9C","#D36329"
    fig,panels=plt.subplots(4,3,figsize=(12.4,11.9),sharex=True,sharey=True,dpi=120)
    fig.subplots_adjust(left=.119,right=.981,bottom=.065,top=.823,hspace=.18,wspace=.116)
    fig.text(.025,.982,"Supply vulnerability and the reach of export shocks",
             fontsize=18,fontweight="bold",va="top",color="#1D3545")
    fig.text(.026,.948,"Export cut of 0.7% per activated economy     |     Loss threshold of 0.1% of each buyer’s imports plus exports",
             fontsize=10.6,va="top",color="#405B6C")
    handles=[Line2D([],[],marker="o",lw=0,ms=4.8,color=grey,label="Below reach cut-off"),
             Line2D([],[],marker="o",lw=0,ms=5.3,color=blue,label="High reach only"),
             Line2D([],[],marker="o",lw=0,ms=6,color=orange,label="High vulnerability and high reach"),
             Line2D([],[],marker="D",lw=0,ms=6.5,markerfacecolor="none",markeredgecolor=CASE_COLOR,
                    markeredgewidth=1.25,label="Argentina (Fig. 9)"),
             Line2D([],[],color="#82909A",ls=(0,(3,3)),lw=1,label="75th percentiles")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.019,.926),frameon=False,ncol=5,
               fontsize=9.9,handlelength=1.2,columnspacing=1.7,handletextpad=.42,labelcolor="#263E4C")
    fig.add_artist(Line2D([.026,.981],[.892,.892],color="#CFDAE1",lw=.8,transform=fig.transFigure))
    fig.supxlabel("Supply vulnerability score",x=.55,y=.012,fontsize=12,color="#233D4E")
    fig.supylabel("Other economies affected",x=.011,y=.443,fontsize=12,color="#233D4E")
    upper=max(25,int(np.ceil(data.loc[data.plotted,"affected_others"].max()/25))*25)
    selected_panels=[]
    base=thresholds[thresholds.spec=="equal"].set_index("stage")
    for row,year in enumerate(YEARS):
        pos=panels[row,0].get_position()
        fig.text(.079,(pos.y0+pos.y1)/2,str(year),ha="right",va="center",fontsize=12,
                 fontweight="bold",color="#344D59")
        for column,stage in enumerate(STAGES):
            ax=panels[row,column]
            network = data[data.year.eq(year) & data.stage.eq(stage)]
            g = network[network.plotted]
            cx=base.at[stage,"vulnerability_cutoff"]
            cy=base.at[stage,"affected_cutoff"]
            distant=g[g.affected_others>=cy]
            high_only=distant[~distant.flag_equal]
            focal=distant[distant.flag_equal]
            remaining=g[g.affected_others<cy]
            ax.set(xlim=(-.015,1.015),ylim=(-10,upper+4),yticks=np.arange(0,upper+1,50))
            ax.set_xticks([0,.25,.5,.75,1],["0","0.25","0.50","0.75","1"])
            ax.tick_params(length=2.8,width=.65,labelsize=8.8,pad=3)
            for side in ("bottom","left"):
                ax.spines[side].set_color("#A8B3BA")
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#E5E9EA",lw=.55)
            ax.fill_between([cx,1],[cy,cy],[upper+4,upper+4],color="#FCF3EB",zorder=0,lw=0)
            ax.axhline(cy,color="#7C8F9C",lw=.75,ls=(0,(3,3)),zorder=1)
            ax.axvline(cx,color="#AA9381",lw=.75,ls=(0,(3,3)),zorder=1)
            ax.scatter(remaining.score_equal,remaining.affected_others,s=11,c=grey,alpha=.50,
                       linewidths=0,zorder=2)
            ax.scatter(high_only.score_equal,high_only.affected_others,s=22,c=blue,alpha=.93,
                       edgecolors="white",linewidths=.35,zorder=3)
            ax.scatter(focal.score_equal,focal.affected_others,s=42,c=orange,
                       edgecolors="white",linewidths=.65,zorder=5)
            case=g[g.iso.eq(CASE_ISO)]
            if not case.empty:
                ax.scatter(case.score_equal,case.affected_others,s=56,marker="D",facecolors="none",
                           edgecolors="white",linewidths=2.8,zorder=5.1,clip_on=False)
                ax.scatter(case.score_equal,case.affected_others,s=56,marker="D",facecolors="none",
                           edgecolors=CASE_COLOR,linewidths=1.25,zorder=5.2,clip_on=False)
            if row==0:
                pos = ax.get_position()
                mid = (pos.x0 + pos.x1) / 2
                fig.text(mid,.865,stage.capitalize(),ha="center",va="center",fontsize=14,
                         fontweight="bold",color="#1D3545")
                fig.text(mid,.842,f"Score ≥ {cx:.3f}     Reach ≥ {cy:g}",
                         ha="center",va="center",fontsize=9.6,color="#536A79")
            ax.text(.966,.942,f"{len(g)} plotted\n{len(network)} in network",
                    transform=ax.transAxes,ha="right",va="top",linespacing=1.35,
                    color="#495F6E",fontsize=8.45)
            left_labels=high_only.sort_values(["affected_others","score_equal","code"],
                                              ascending=[False,False,True]).head(4)
            chosen=pd.concat([focal,left_labels,case]).drop_duplicates("code")
            selected_panels.append((ax,chosen,g))
    fig.canvas.draw()
    for ax,chosen,g in selected_panels:
        label_points(ax,chosen,g)
    fig.savefig(ROOT/"Figure_7.png",dpi=450)
    fig.savefig(ROOT/"Figure_7.pdf",metadata={"Title":"Supply vulnerability and the reach of export shocks"})
    plt.close(fig)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wgi-workbook", type=Path, help="Original WGI 2026 Excel file, requires openpyxl")
    args = parser.parse_args()
    data,thresholds,coverage,sensitivity=compute(args.wgi_workbook)
    tables=ROOT/"tables"
    tables.mkdir(exist_ok=True)
    for frame,name in [(data,"country_results"),(thresholds,"thresholds"),(coverage,"coverage"),(sensitivity,"sensitivity")]:
        frame.to_csv(tables/(name+".csv"),index=False,encoding="utf-8-sig")
    print(f"Recalculated {len(data)} cascades, verified against the archived sizes. Plotted {int(data.plotted.sum())} observations.")
    draw(data,thresholds)
