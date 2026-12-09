import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np, pandas as pd
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':6.5,'axes.titlesize':7,'axes.labelsize':6.5,
 'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':6,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.titleweight':'normal','axes.titlelocation':'left'})
DS={'GSE131907':'#2a78d6','GSE274934':'#eb6834','LuCA':'#1baf7a'}
METH={'mean-z':'#eb6834','UCell':'#2a78d6','scanpy':'#1baf7a','AUCell':'#6250d6'}
CT={'Epithelial':'#d1495b','T/NK':'#2a78d6','Myeloid':'#1baf7a','B':'#6250d6','Plasma':'#e87ba4','Fibroblast':'#eda100','Mast':'#7a5230','Endothelial':'#3bb8c4'}
STATE={'Stress_AP1':'#d1495b','Ciliated':'#2a78d6','Epithelial_core':'#1baf7a','Proliferative':'#6250d6','AT2_like':'#eda100','Other':'#9e9e9e'}
STATE_LAB={'Stress_AP1':'Stress-associated','Ciliated':'Ciliated-like','Epithelial_core':'Epithelial core','Proliferative':'Proliferative','AT2_like':'AT2-like','Other':'Other'}
GREY='#9e9e9e'; INK='#222222'
def panel(ax,letter,x=-0.18,y=1.08): ax.text(x,y,letter,transform=ax.transAxes,fontsize=9,fontweight='bold',va='bottom',ha='left')
def save(fig,stem):
    fig.savefig(stem+'.pdf',bbox_inches='tight'); fig.savefig(stem+'.png',dpi=300,bbox_inches='tight'); fig.savefig(stem+'.tiff',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
def dotplot(ax,mean,frac,cmap='Reds',vmax=None,size_max=40,scale_rows=False):
    M=mean.copy()
    if scale_rows: M=(M-M.min())/(M.max()-M.min()+1e-9)
    ny,nx=M.shape; X,Y=np.meshgrid(np.arange(nx),np.arange(ny))
    sc=ax.scatter(X.ravel(),Y.ravel(),s=(frac.values.ravel()*size_max)+0.5,c=M.values.ravel(),cmap=cmap,vmin=0,vmax=vmax if vmax else M.values.max(),edgecolors='none')
    ax.set_xticks(range(nx)); ax.set_xticklabels(M.columns,rotation=90,fontstyle='italic'); ax.set_yticks(range(ny)); ax.set_yticklabels(M.index)
    ax.set_xlim(-0.6,nx-0.4); ax.set_ylim(ny-0.4,-0.6); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    return sc
def size_legend(ax,fracs=(0.1,0.25,0.5),size_max=40,loc=(1.02,0.0),title='Fraction\nexpressing'):
    h=[ax.scatter([],[],s=f*size_max+0.5,c='#555555') for f in fracs]
    ax.legend(h,[f'{int(f*100)}%' for f in fracs],title=title,loc='lower left',bbox_to_anchor=loc,handletextpad=0.2,labelspacing=0.6,title_fontsize=6)
