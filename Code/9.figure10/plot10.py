"""Draw Figure 10 and summarise robustness of the most exposed buyer."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

ROOT=Path(__file__).resolve().parent
TABLES=ROOT/"tables"
STAGES=["upstream","midstream","downstream"]
YEARS=[2015,2018,2021,2025]
INK,SECOND,GRID="#1D3545","#496273","#E0E8EC"
COLORS=["#2675AB","#C45E21","#148375"]
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
      "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,
      "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,
      "axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True})

def screening(data):
    rows=[]
    for (year,stage),g in [*data.groupby(["year","stage"]), (("pooled","all"),data)]:
        for key in ["all","p10","p25"]:
            ratio=g[key+"_max_fraction"]
            rows.append(dict(year=year,stage=stage,screen=key,origins=len(g),
                cutoff_usd=g[key+"_cutoff_usd"].iat[0] if year!="pooled" else None,
                eligible_buyers=g[key+"_n"].iat[0] if year!="pooled" else None,
                changed_from_all=int((g.all_max_fraction-ratio>1e-12).sum()),
                at_cut_ceiling=int((ratio>=.007-1e-12).sum()),
                median_peak_pct=100*ratio.median(),
                median_imports_of_peak_buyers_usd=g[key+"_imports_usd"].median()))
    pd.DataFrame(rows).to_csv(TABLES/"buyer_screening.csv",index=False)

def label(ax,row,offset):
    x,y=np.sqrt([row.reach,100*row.global_fraction])
    ax.scatter([x],[y],s=35,facecolor="white",edgecolor=INK,lw=1.1,zorder=5)
    ax.annotate(row.iso,(x,y),xytext=offset,textcoords="offset points",
        ha="center",va="center",weight="bold",size=8.2,zorder=6,
        arrowprops=dict(arrowstyle="-",lw=.7,color=INK,shrinkA=1,shrinkB=3))

def draw():
    df=pd.read_csv(TABLES/"origins.csv",float_precision="round_trip",keep_default_na=False)
    ranks=pd.read_csv(TABLES/"rankings.csv").set_index(["year","stage"])
    assert len(df)==ranks.exporters.sum()
    np.testing.assert_allclose(df.global_fraction,.007*df.activated_export_fraction,atol=1e-14,rtol=0)
    screening(df)
    fig=plt.figure(figsize=(12.7,12.8))
    def title(x,y,letter,txt):
        fig.text(x,y,letter,size=18,weight="bold",va="top")
        fig.text(x+.038,y-.002,txt,size=13.8,weight="bold",va="top")
    title(.018,.984,"a","Cascade reach and global import shortfall")
    fig.text(.056,.951,"Each point represents one exporting economy as the origin of a 0.7% export cut lasting 12 months, with no buffers.",
             color=SECOND,size=10)
    gs=fig.add_gridspec(4,3,left=.107,right=.982,top=.884,bottom=.41,hspace=.275,wspace=.145)
    for r,year in enumerate(YEARS):
        for col,stage in enumerate(STAGES):
            area=df[(df.year==year)&(df.stage==stage)]
            q=ranks.loc[year,stage]
            ax=fig.add_subplot(gs[r,col])
            if r==0:
                ax.set_title(stage.title(),color=COLORS[col],weight="bold",size=12.5,pad=10)
            if col==0:ax.text(-.211,.47,str(year),ha="center",va="center",size=11.1,
                              weight="bold",transform=ax.transAxes)
            # Square-root axes retain zero reach and allow smaller losses to be seen.
            ax.set(xlim=(-.52,15.65),ylim=(-.039,.907))
            ax.set_xticks(np.sqrt([0,10,50,100,150,225]),["0","10","50","100","150","225"],size=8.3)
            ax.set_yticks(np.sqrt([0,.05,.25,.70]),["0","0.05","0.25","0.70"] if col==0 else [""]*4,size=8.2)
            ax.grid(color=GRID,lw=.6)
            ax.scatter(np.sqrt(area.reach),np.sqrt(100*area.global_fraction),s=16,alpha=.67,
                       facecolor=COLORS[col],edgecolor="white",lw=.31)
            ax.text(.019,.94,f"ρ = {q.spearman:.2f}     Shared top 10: {q.common_top10}/10",
                    va="top",ha="left",size=8.5,transform=ax.transAxes,
                    bbox=dict(fc="white",ec="none",pad=1.3,alpha=.93))
            if not q.same_first:
                label(ax,area[area.iso==q.loss_leader].iloc[0],(-21,-4))
                label(ax,area[area.iso==q.reach_leader].iloc[0],(21,11))
    fig.text(.013,.642,"Global import shortfall (%)",rotation=90,ha="center",va="center",size=10.6)
    fig.text(.54,.364,"Other economies reaching the loss threshold",ha="center",weight="bold",size=10.4)
    fig.text(.54,.34,"Both axes use square-root spacing. ρ is the Spearman rank correlation. Overlap counts origins in both top-ten lists.",
             ha="center",size=9.05,color=SECOND)
    title(.018,.304,"b","Export share and global shortfall")
    title(.518,.304,"c","Global and largest buyer shortfalls")
    fig.text(.056,.272,"The activated group includes the origin.",size=9.5,color=SECOND)
    fig.text(.556,.272,"Each buyer’s loss is divided by its own baseline imports.",size=9.5,color=SECOND)
    ab=fig.add_axes([.083,.084,.383,.166])
    ac=fig.add_axes([.581,.084,.388,.166])
    ab.set(xlim=(-2,102),ylim=(-.018,.74))
    ab.set_xticks([0,20,40,60,80,100])
    ab.set_xlabel("Activated group’s share of exports (%)",labelpad=8)
    ab.set_ylabel("Global import shortfall (%)",labelpad=6)
    ab.plot([0,100],[0,.7],ls=(0,(4,3)),lw=1.1,color=INK,zorder=4)
    ab.text(.052,.88,"Theoretical line",transform=ab.transAxes,size=9.7,weight="bold")
    ab.text(.052,.762,"y = 0.007 × x",transform=ab.transAxes,size=11.2)
    ac.set_xscale("log")
    ac.set_xlim(1e-12,1.25);ac.set_ylim(-.018,.74)
    ac.set_xticks([1e-12,1e-9,1e-6,1e-3,1],[r"$10^{-12}$",r"$10^{-9}$",r"$10^{-6}$","0.001","1"])
    ac.xaxis.set_minor_locator(NullLocator())
    ac.set_xlabel("Global import shortfall (%, log scale)",labelpad=6)
    ac.set_ylabel("Largest buyer shortfall (%)",labelpad=6)
    for ax in (ab,ac):
        ax.set_yticks([0,.2,.4,.6,.7],["0","0.2","0.4","0.6","0.7"])
        ax.grid(color=GRID,lw=.75)
        ax.tick_params(labelsize=9)
    for stage,color in zip(STAGES,COLORS):
        a=df[df.stage==stage]
        ab.scatter(100*a.activated_export_fraction,100*a.global_fraction,s=27,color=color,ec="white",lw=.35,alpha=.8)
        ac.scatter(100*a.global_fraction,100*a.all_max_fraction,s=12,color=color,ec="white",lw=.2,alpha=.51)
    ex=df.query("year==2021 and stage=='midstream' and iso=='ZAF'").iloc[0]
    assert ex.all_buyer==ex.p25_buyer=="SWZ"
    xy=(ex.global_fraction*100,ex.all_max_fraction*100)
    ac.scatter(*xy,s=58,fc="none",lw=1.2,ec=INK,zorder=4)
    ac.annotate("2021 midstream\nSouth Africa to Eswatini",xy,xytext=(1.9e-12,.54),ha="left",
                fontsize=8.9,weight="bold",arrowprops=dict(arrowstyle="-",lw=.9,color=INK,shrinkB=5),
                bbox=dict(facecolor="white",edgecolor="none",alpha=.91,pad=2))
    fig.legend(handles=[Line2D([],[],lw=0,marker="o",ms=7,color=c,label=s.title())
                       for s,c in zip(STAGES,COLORS)],loc="lower center",bbox_to_anchor=(.5,.006),
               ncol=3,columnspacing=2.7,handlelength=1.4,frameon=False)
    for ext in ["png","pdf"]:
        fig.savefig(ROOT/("Figure_10."+ext),dpi=400,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    draw()
