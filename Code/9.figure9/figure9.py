"""Recompute and draw Figure 9 from monthly UN Comtrade extracts and company reports."""
from pathlib import Path
from datetime import date
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import dates as dates
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import numpy as np
from quarters import quarters
from trade import read_argentina_imports, import_changes, BUYERS
from panel_d import read_imports, history, calculate, COVERS, ENDS, SHOCK, START

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"data"/"trade.xlsx"
TABLES=ROOT/"tables"
INK,SLATE,GRID="#1D3545","#476171","#DFE7ED"
BLUE,ORANGE,GOLD,GRAY,SHADE="#1178AB","#D6611A","#E6A422","#A3B2C1","#E8EFF4"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,"axes.labelcolor":INK,
 "xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,"axes.spines.right":False,
 "axes.spines.top":False,"axes.spines.left":False,"axes.spines.bottom":False,
 "xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True})

def compute():
    TABLES.mkdir(exist_ok=True)
    trade=pd.read_excel(INPUT,sheet_name="月度双边贸易记录")
    bilateral=trade.loc[trade.flowCode.eq("M")&trade.cmdCode.eq(283691)&
        trade.partnerCode.eq(32)&trade.reporterCode.ne(32)&trade.period.between(201801,201912)].copy()
    bilateral["tonnes"]=bilateral.netWgt.where(bilateral.netWgt>0)/1000
    order=bilateral.groupby(["reporterCode","reporterName_lookup"],dropna=False).tonnes.sum(
        min_count=1).sort_values(ascending=False).reset_index()
    assert set(order.reporterCode[:4])==set(BUYERS)
    order.to_csv(TABLES/"b_markets_2018_2019.csv",encoding="utf-8-sig",index=False)
    b=read_argentina_imports(INPUT)
    c=import_changes(INPUT)
    records=read_imports(INPUT)
    nets,obs=history(records)
    table,country,monthly=calculate(nets,obs)
    windows=[]
    for end in [4,6]:
        data=b.reset_index().query("3<=month<=@end").groupby("reporterCode")[["reference","observed"]].sum()
        data.loc[0]=data.sum()
        for code,row in data.iterrows():
            windows.append([end,BUYERS.get(code,"All four"),row.reference,row.observed,
                            row.observed-row.reference,100*(row.observed/row.reference-1)])
    starts=pd.DataFrame(windows,columns=["end_month","market","baseline_t","actual_t","change_t","change_pct"])
    full=starts[starts.end_month==6].set_index("market")
    c.index=c.index.map(BUYERS)
    c.index.name="market"
    np.testing.assert_allclose(full.loc[c.index,"change_t"],c["Argentina"])
    c["Total"]=c.sum(axis=1)
    np.testing.assert_allclose(c.Total,-obs.groupby("country").observed_gap_t.sum().loc[c.index])
    missing=records.loc[records.reporterCode.isin(BUYERS)&records.tonnes.isna()]
    assert not missing.partnerCode.eq(32).any()
    assert len(missing)==3
    np.testing.assert_allclose(table.difference_pp,table.direct_nmae_pct-table.cascade_nmae_pct,atol=1e-12)
    assert SHOCK==.15
    q=pd.DataFrame(quarters,columns=["year","quarter","production_t","sales_t"])
    for filename,frame in [("a_olaroz",q),("b_from_argentina",b.reset_index()),
       ("b_c_windows",starts),("c_changes_t",c.reset_index()),("c_d_missing_weights",missing),
       ("d_nine_scenarios",table),("d_errors_by_buyer",country),("d_monthly",monthly),
       ("d_observations",obs)]:
        frame.to_csv(TABLES/(filename+".csv"),encoding="utf-8-sig",index=False)
    print(starts.to_string(index=False))
    print(c.to_string())
    return b,c,full.at["All four","change_pct"],table

def head(fig,x,y,letter,title,subtitle):
    fig.text(x,y,letter,va="top",weight="bold",size=17)
    fig.text(x+.033,y-.002,title,va="top",weight="bold",size=13.4)
    fig.text(x+.033,y-.040,subtitle,va="top",size=9.8,color=SLATE)

def key(fig,x,y,items):
    fig.legend(handles=[Patch(fc=color,label=text) for color,text in items],
               loc="upper left",bbox_to_anchor=(x,y),ncol=len(items),frameon=False,
               handlelength=1.4,handletextpad=.55,borderpad=0,borderaxespad=0,columnspacing=1.55,fontsize=9)

def shade(ax):
    ax.axvspan(*dates.date2num([START,ENDS["20 days"]]),color=SHADE,lw=0,zorder=-1)

def plot():
    b,c,pct,summary=compute()
    fig=plt.figure(figsize=(14.9,10.45))
    head(fig,.017,.977,"a","Olaroz production and sales","Lithium carbonate, 2019–2020  ·  Plant shutdown from 20 March to 9 April 2020")
    key(fig,.050,.904,[(BLUE,"Production"),(GOLD,"Sales"),(SHADE,"Plant shutdown")])
    ax=fig.add_axes([.084,.599,.391,.275])
    xx=dates.date2num([date(y,q*3-2,1) for y,q,_,_ in quarters]+[date(2021,1,1)])
    centers=(xx[:-1]+xx[1:])/2
    shade(ax)
    ax.bar(centers-15,[row[2] for row in quarters],width=27,color=BLUE)
    ax.bar(centers+15,[row[3] for row in quarters],width=27,color=GOLD)
    ax.set_xlim(xx[0],xx[-1]);ax.set_ylim(0,5000)
    ax.set_yticks(range(0,5001,1000),[f"{v:,}" for v in range(0,5001,1000)],size=9)
    ax.set_ylabel("Lithium carbonate (tonnes)",labelpad=8)
    ax.set_xticks(centers,[f"Q{q}" for y,q,_,_ in quarters],size=9)
    ax.grid(axis="y",lw=.7,color=GRID);ax.axvline(xx[4],lw=.7,color=GRID)
    for x,y in [(.25,"2019"),(.75,"2020")]:
        ax.text(x,-.135,y,weight="bold",ha="center",transform=ax.transAxes)
    head(fig,.514,.977,"b","Imports from Argentina by destination","Monthly lithium carbonate imports in tonnes, January–June 2020")
    key(fig,.547,.904,[(ORANGE,"2020"),(GRAY,"2018–2019 same-month mean"),(SHADE,"Plant shutdown")])
    days=dates.date2num([date(2020,m,1) for m in range(1,8)])
    centers=(days[1:]+days[:-1])/2
    for k,(code,name) in enumerate(BUYERS.items()):
        ax=fig.add_axes([.566+(k%2)*.225,.753-(k//2)*.178,.184,.097])
        ax.set_title(name,color=INK,size=10.4,weight="bold",loc="left",pad=4)
        shade(ax)
        wk=b.loc[code]
        ax.bar(centers-5.2,wk.observed,width=9.6,color=ORANGE)
        ax.bar(centers+5.2,wk.reference,width=9.6,color=GRAY)
        for x,v in zip(centers-5.2,wk.observed):
            ax.annotate(f"{v:,.0f}",(x,v),xytext=(0,2),textcoords="offset points",ha="center",size=7.3)
        ax.set_xticks(centers,["Jan","Feb","Mar","Apr","May","Jun"],size=8.4)
        step=[500,200,200,500][k]
        ax.set_yticks(np.arange(0,[1500,600,400,1000][k]+1,step),
                      [f"{i:,}" for i in np.arange(0,[1500,600,400,1000][k]+1,step)],size=7.6)
        ax.set_ylim(0,[1950,780,455,1090][k]);ax.set_xlim(*days[[0,-1]])
        ax.grid(axis="y",color=GRID,lw=.65)
    head(fig,.017,.486,"c","Change in imports by source","March–June 2020 compared with the March–June mean for 2018–2019")
    key(fig,.050,.413,[(ORANGE,"Argentina"),(BLUE,"Other sources")])
    ax=fig.add_axes([.106,.116,.303,.264])
    ax.axvline(0,color="#6C8493",lw=1)
    ax.grid(axis="x",color=GRID,lw=.65)
    ax.set(xlim=(-5600,12600),ylim=(3.52,-.52))
    ax.set_yticks(range(4),list(BUYERS.values()),size=9.4)
    ax.set_xticks([-4000,0,4000,8000,12000],["−4,000","0","4,000","8,000","12,000"],size=8.5)
    ax.set_xlabel("Change in imports (tonnes)",labelpad=6)
    signed=lambda x:f"{x:+,.0f}".replace("-","−")
    ax.text(1.15,1.035,"Total (t)",transform=ax.transAxes,size=9.3,ha="center",weight="bold")
    for i,(_,row) in enumerate(c.iterrows()):
        for j,(src,col) in enumerate([("Argentina",ORANGE),("Other sources",BLUE)]):
            y=i+(.155 if j else -.155);v=row[src]
            ax.barh(y,v,height=.275,color=col)
            ax.annotate(signed(v),(v,y),xytext=(3 if v>0 else -3,0),textcoords="offset points",
                        size=8.3,ha="left" if v>0 else "right",va="center")
        ax.text(1.15,i,signed(row.Total),weight="bold",va="center",ha="center",size=9.4,transform=ax.get_yaxis_transform())
    fig.text(.05,.033,f"Together, the four markets imported {abs(pct):.2f}% less from Argentina.",size=10,color=INK,weight="bold")
    head(fig,.514,.486,"d","Model errors under an Argentine supply shock","Assumed 15% supply cut from 20 March  ·  Errors evaluated over March–June 2020")
    fig.text(.547,.399,"Direct minus cascade error (percentage points)",color=SLATE,size=9.8)
    grid=summary.pivot(index="cover",columns="duration",values="difference_pp").loc[COVERS,list(ENDS)].to_numpy()
    ax=fig.add_axes([.638,.106,.196,.2795])
    cmap=LinearSegmentedColormap.from_list("diverging",["#4474B3","#F6F7F7","#F88951"])
    heat=ax.imshow(grid,origin="lower",aspect="equal",cmap=cmap,vmin=-.7,vmax=.7)
    ax.set_xticks(range(3),list(ENDS),size=9);ax.set_yticks(range(3),["None","½ month","1 month"],size=9)
    for axis in [ax.xaxis,ax.yaxis]:axis.set_ticks(np.arange(-.5,3.1),minor=True)
    ax.grid(which="minor",color="white",lw=2.6)
    ax.tick_params(which="both",length=0,pad=5)
    ax.set_xlabel("Duration of supply cut",labelpad=8)
    ax.set_ylabel("Partner inventory cover",labelpad=9)
    for i,j in np.ndindex(grid.shape):
        val=grid[i,j]
        ax.text(j,i,"0.00" if abs(val)<.005 else f"{val:+.2f}",ha="center",va="center",size=12.5,
                weight="bold" if val==grid.max() else "normal")
    cm=fig.add_axes([.855,.106,.011,.2795])
    bar=fig.colorbar(heat,cax=cm,ticks=[-.7,-.35,0,.35,.7],format="%.2f")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8.5,pad=4)
    for y,txt,color,align in [(.384,"Cascade\ncloser","#A1451A","top"),(.246,"Equal\nerrors",SLATE,"center"),(.106,"Direct\ncloser","#345E95","bottom")]:
        fig.text(.915,y,txt,size=9.3,color=color,weight="bold",va=align)
    for ext in ["png","pdf"]:
        fig.savefig(ROOT/f"Figure_9.{ext}",dpi=400,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    plot()
