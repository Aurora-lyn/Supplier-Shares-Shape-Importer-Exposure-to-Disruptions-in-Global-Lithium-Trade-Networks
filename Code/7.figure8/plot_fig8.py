"""Render both Figure 8 panels from the checked tables, without a new simulation."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
T = ROOT / "tables"
YEARS = [2015,2018,2021,2025]
STAGES = ["upstream","midstream","downstream"]
INK, SECOND, GRID = "#1D3545", "#496273", "#DCE6EB"
BLUE, EDGE, GREEN, LIGHT, RED = "#A3CFE8","#3E7CA5","#09766B","#88CEBD","#C64830"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
      "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,
      "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,
      "axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0})
PARAMS=[
 ("duration_months","H","Shock duration","1–12 months","4–9 months","12 months"),
 ("inventory_months","I","Cover of the monthly reference gap","0–6 months","1.5–4.5 months","0 months"),
 ("substitution","S","Alternative supply","0–50%","12.5–37.5%","0%"),
 ("threshold","β","Loss threshold (% of monthly trade)","0.05–0.40%","0.1375–0.3125%","0.10%"),
 ("recycling","R","Recycling share","0–15%","3.75–11.25%","0%"),
 ("diversion","T","Trade diversion share","0–30%","7.5–22.5%","0%")]

def layout(letter,title,subtitle,handles,height):
    fig=plt.figure(figsize=(12,height))
    fig.text(.022,.977,letter,size=20,weight="bold",va="top")
    fig.text(.086,.975,title,size=17,weight="bold",va="top")
    fig.text(.086,.975-.365/height,subtitle,va="top",size=10.4,color=SECOND)
    fig.legend(handles=handles,ncol=len(handles),loc="upper left",bbox_to_anchor=(.086,.975-.68/height),
               frameon=False,borderaxespad=0,borderpad=0,handlelength=1.6,
               handletextpad=.6,columnspacing=2,fontsize=10)
    ax=fig.add_axes([.055,.024, .917,1.77/height]);ax.set_axis_off()
    labels=[("","Parameter","Original range","Narrower range","Reference")]
    labels.extend(p[1:] for p in PARAMS)
    for r,row in enumerate(labels):
        y=1-(r+1)/7
        col="#E2ECF2" if not r else ("#F3F7F9" if r%2==0 else "white")
        ax.add_patch(Rectangle((0,y),1,1/7,facecolor=col,lw=0))
        for i,(x,val) in enumerate(zip([.021,.065,.446,.646,.865],row)):
            ax.text(x,y+.5/7,val,va="center",weight="bold" if not r or i==0 else "normal",size=9.4)
    ax.plot([0,1],[0,0],color=GRID,lw=1)
    ax.set(xlim=(0,1),ylim=(0,1))
    return fig

def save(fig,name):
    for ext in ["png","pdf"]:
        fig.savefig(ROOT/(name+"."+ext),dpi=400,facecolor="white")
    plt.close(fig)

def ycoord(percent):
    # Square-root spacing expands very small shortfalls, leaving tick labels in percent.
    return -np.sqrt(np.maximum(100-percent,0)*1000)

def violin(ax,x,y,fill,edge,row):
    # Reflected Gaussian kernel at full fulfilment. Same bandwidth for every group.
    grid=np.linspace(y.min(),0,256)
    b=.095
    z=(grid[:,None]-y)/b
    density=np.exp(-.5*z*z).mean(axis=1)+np.exp(-.5*((grid[:,None]+y)/b)**2).mean(axis=1)
    width=.155*density/density.max()
    ax.fill_betweenx(grid,x-width,x+width,facecolor=fill,edgecolor=edge,lw=.86,zorder=2)
    p5,med,p95=ycoord(np.array([row.q05_pct,row.median_pct,row.q95_pct]))
    ax.vlines(x,p5,p95,lw=2.15,color=INK,zorder=3)
    ax.scatter([x],[med],s=27,facecolor="white",edgecolor=INK,lw=1.1,zorder=4)

def panel_a():
    sample=pd.read_csv(T/"distribution.csv.gz")
    stats=pd.read_csv(T/"summary.csv").set_index(["year","stage","scenario"])
    handles=[Patch(facecolor=BLUE,edgecolor=EDGE,label="Original range"),
             Patch(facecolor=LIGHT,edgecolor=GREEN,label="Narrower range"),
             Line2D([],[],marker="o",mfc="white",ms=6,color=INK,lw=1.8,label="Median and 5th–95th percentiles"),
             Line2D([],[],marker="D",mfc=RED,mec="white",ms=8,lw=0,label="Reference")]
    fig=layout("a","Annual import fulfilment across supply scenarios",
               "0.7% export cut  ·  12-month horizon  ·  2,048 parameter sets per range, stage and year",handles,9.6)
    gs=fig.add_gridspec(2,2,left=.109,right=.98,top=.822,bottom=.31,wspace=.235,hspace=.37)
    ticks=np.array([100,99.9995,99.998,99.995,99.990,99.985,99.980])
    for n,year in enumerate(YEARS):
        ax=fig.add_subplot(gs[n//2,n%2])
        ax.set_title(str(year),weight="bold",color=INK,loc="left",size=12,pad=6)
        ax.set(xlim=(-.51,2.51),ylim=(-4.57,.14))
        ax.set_xticks(range(3),[s.title() for s in STAGES],size=10)
        ax.set_yticks(ycoord(ticks),["100","99.9995","99.998","99.995","99.990","99.985","99.980"],size=8.4)
        ax.grid(axis="y",color=GRID,lw=.7)
        for j,s in enumerate(STAGES):
            for offset,sc,fill,edge in [(-.185,"original",BLUE,EDGE),(.185,"narrow",LIGHT,GREEN)]:
                rows=sample[(sample.year==year)&(sample.stage==s)&(sample.scenario==sc)]
                assert len(rows)==2048
                row=stats.loc[year,s,sc]
                violin(ax,j+offset,ycoord(rows.fulfilment.to_numpy()*100),fill,edge,row)
            ax.scatter([j],[ycoord(row.reference_pct)],marker="D",s=48,facecolor=RED,edgecolor="white",lw=.9,zorder=6)
    fig.text(.022,.565,"Annual import fulfilment (%)",rotation=90,ha="center",va="center",size=11)
    fig.text(.055,.235,"The vertical scale uses the square root of the shortfall to show differences close to 100% fulfilment.",
             color=SECOND,size=9.4)
    save(fig,"Figure_8a")

def panel_b():
    data=pd.read_csv(T/"sobol.csv").set_index(["year","stage","scenario","parameter"])
    handles=[Patch(facecolor=BLUE,label="Original range"),
             Line2D([],[],marker="o",mfc=GREEN,mec=GREEN,ms=6,lw=0,label="Narrower range"),
             Line2D([],[],color=INK,marker="|",ms=7,lw=1.1,label="Approx. 95% numerical interval")]
    fig=layout("b","Sensitivity of annual import fulfilment",
               "0.7% export cut  ·  12-month horizon  ·  32,768 paired design rows per range, stage and year",handles,11.4)
    gs=fig.add_gridspec(4,3,left=.115,right=.975,top=.843,bottom=.25,wspace=.12,hspace=.285)
    x=np.arange(6)
    for r,year in enumerate(YEARS):
        for c,s in enumerate(STAGES):
            ax=fig.add_subplot(gs[r,c])
            ax.set(xlim=(-.55,5.55),ylim=(-.049,.759))
            ax.set_axisbelow(True)
            ax.set_yticks([0,.2,.4,.6],["0","0.2","0.4","0.6"] if not c else [""]*4,size=8.8)
            ax.set_xticks(x,[p[1] for p in PARAMS],size=9.4)
            ax.grid(axis="y",lw=.64,color=GRID)
            ax.axhline(0,color="#95AAB7",lw=.75)
            if not r:ax.set_title(s.title(),weight="bold",color=INK,size=12.5,pad=7)
            if not c:ax.text(-.205,.51,str(year),va="center",ha="center",weight="bold",size=11,transform=ax.transAxes)
            for sc,offset,col in [("original",-.123,INK),("narrow",.198,GREEN)]:
                a=data.loc[[(year,s,sc,p[0]) for p in PARAMS]]
                if sc=="original":ax.bar(x+offset,a.ST,width=.44,color=BLUE,zorder=2)
                ax.errorbar(x+offset,a.ST,yerr=a.halfwidth,fmt="o" if sc=="narrow" else "none",
                            ms=4.4,mew=.9,capsize=2,capthick=1,color=col,lw=1.1,zorder=4,ecolor=col)
    fig.text(.012,.55,"Total-order Sobol index",rotation=90,va="center",size=10.6)
    fig.text(.055,.205,"Both series show total effects, including interactions. Intervals use eight independently scrambled Sobol samples.",
             color=SECOND,size=9.4)
    save(fig,"Figure_8b")

if __name__=="__main__":
    panel_a()
    panel_b()
