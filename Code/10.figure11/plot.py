"""Main diagram with the actual yearly scales, no rescaling by the null mean."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager as fm
ROOT=Path(__file__).resolve().parent
out=ROOT/'plots'
out.mkdir(exist_ok=True)
rc={"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
"axes.spines.left":False,"axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0,
"pdf.fonttype":42,"ps.fonttype":42,"axes.unicode_minus":False}
mpl.rcParams.update(rc)
ink,sub,grid,mu,bar="#1D3545","#466174","#E0E8ED","#374F62","#8FA7BA"
colors=["#2675AB","#C45E21","#148375"]
stages=['upstream','midstream','downstream']
metrics=['reach','global_pct','local_pct']
years=[2015,2018,2021,2025]
def chart(chinese=False):
    if chinese:
        available={f.name for f in fm.fontManager.ttflist}
        options=['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC','Source Han Sans CN','DengXian']
        match=next((z for z in options if z in available),None)
        if match is None:
            print("Install Noto Sans CJK SC for the optional Chinese edition.")
            return
        mpl.rcParams["font.family"]=[match]
    names=['上游','中游','下游'] if chinese else ['Upstream','Midstream','Downstream']
    headings=['级联传播范围','全球进口缺口率','单个买方最高进口缺口率'] if chinese else ['Cascade reach','Global import shortfall','Peak importer shortfall']
    units=['平均波及的其他经济体数量','各起点的平均值（%）','先取各次最高值，再求平均（%）'] if chinese else ['Mean number of other economies','Mean across origins (%)','Mean of origin-specific maxima (%)']
    labels=['真实网络模拟值','随机网络均值','随机网络中间 95% 的范围'] if chinese else ['Observed network','Mean of rewired networks','Central 95% of rewired networks']
    fig=plt.figure(figsize=(13.0,7.5),facecolor="white")
    data=pd.read_csv(ROOT/'tables/primary.csv')
    assert len(data)==36
    top,bottom=.835,.124
    axes=fig.subplots(1,3,gridspec_kw={'wspace':.11,'left':.179,'right':.982,'top':top,'bottom':bottom})
    ypos=np.array([j*4.58+k for j in range(3) for k in range(4)])
    # Slight vertical dodge leaves the simulated mean visible even where it equals the observed value.
    def coords(z):
        return top-(z+.63)/(ypos[-1]+1.26)*(top-bottom)
    for j in range(3):
        y=coords(j*4.58+1.5)
        fig.text(.019,y,names[j],fontsize=11 if not chinese else 13,color=colors[j],weight='bold',ha='left',va='center')
        for k,yr in enumerate(years):
            fig.text(.155,coords(ypos[4*j+k]),str(yr),fontsize=10.2,color=ink,ha='right',va='center')
        if j<2:
            t=coords(j*4.58+3.79)
            fig.add_artist(Line2D([.018,.982],[t,t],lw=.8,color='#CEDBE3',transform=fig.transFigure))
    xs=[[0,2,4,6,8],[0,.005,.010,.015,.020],[0,.05,.10,.15,.20,.25]]
    labs=[['0','2','4','6','8'],['0','0.005','0.010','0.015','0.020'],['0','0.05','0.10','0.15','0.20','0.25']]
    for j,(ax,k) in enumerate(zip(axes,metrics)):
        x0=ax.get_position().x0
        fig.text(x0,.886,'abc'[j],fontsize=17,color=ink,weight='bold',va='center')
        fig.text(x0+.024,.884,headings[j],fontsize=12.65 if not chinese else 13.1,color=ink,weight='bold',va='center')
        ax.set_xlabel(units[j],labelpad=11,fontsize=10.2 if not chinese else 10.6,color=sub)
        ax.set(xlim=(-xs[j][-1]*.025,xs[j][-1]*1.025),ylim=(ypos[-1]+.63,-.63))
        ax.set_xticks(xs[j],labs[j],fontsize=9.7,color=sub)
        ax.tick_params(axis='x',pad=8)
        ax.set_yticks([])
        ax.grid(axis='x',color=grid,lw=.78,zorder=0)
        d=data[data.metric==k].set_index(['stage','year'])
        for u,s in enumerate(stages):
            for v,yr in enumerate(years):
                a=d.loc[s,yr]
                assert 0<=a.q025<=a.null_mean<=a.q975<=xs[j][-1] and 0<=a.observed<=xs[j][-1]
                y=ypos[u*4+v]
                ax.plot([a.q025,a.q975],[y+.10]*2,lw=3.0,solid_capstyle='butt',color=bar,zorder=2)
                ax.vlines([a.q025,a.q975],y+.01,y+.19,color=bar,lw=1.1,zorder=2)
                ax.scatter(a.null_mean,y+.10,s=26,marker="D",fc=mu,ec='white',lw=.42,zorder=3)
                ax.scatter(a.observed,y-.125,s=56,marker="o",fc=colors[u],ec="white",lw=.8,zorder=4)
    # The three circle colours repeat the stage names on the left.
    from matplotlib.legend_handler import HandlerTuple
    dots=tuple(Line2D([],[],marker='o',color=c,markersize=6.7,lw=0) for c in colors)
    diamond=Line2D([],[],marker='D',lw=0,markersize=5.5,color=mu)
    line=Line2D([],[],lw=3.0,solid_capstyle='butt',color=bar)
    fig.legend([dots,diamond,line],labels,handler_map={tuple:HandlerTuple(ndivide=None,pad=.35)},
               frameon=False,ncol=3,loc='center',bbox_to_anchor=(.525,.965),
               handlelength=2.55,columnspacing=2.6,handletextpad=.75,fontsize=10.7,labelcolor=ink)
    fig.add_artist(Line2D([.018,.982],[.929,.929],lw=.88,color='#CEDBE3',transform=fig.transFigure))
    tag="CN" if chinese else "EN"
    for suffix in ['png','pdf']:
        fig.savefig(out/f"Strength_null_{tag}.{suffix}",facecolor='white',dpi=400)
    plt.close(fig)
if __name__=='__main__':
    chart()
    chart(True)
