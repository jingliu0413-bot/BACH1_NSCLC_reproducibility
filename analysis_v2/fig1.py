from sty import *
import matplotlib.gridspec as gs
from matplotlib.patches import FancyBboxPatch
a=pd.read_pickle('res/atlas_obs_bach1.pkl'); P=pd.read_pickle('in/rev_atlas_panel_X.pkl')
e=pd.read_pickle('res/epi_obs_annot.pkl'); E=pd.read_pickle('res/epi_marker_expr.pkl')
fig=plt.figure(figsize=(7.2,9.6))
G=gs.GridSpec(4,6,figure=fig,height_ratios=[0.25,1.2,1.15,1.45],hspace=0.5,wspace=1.1)
# a workflow
ax=fig.add_subplot(G[0,:]); ax.axis('off'); ax.set_xlim(-0.1,10.1); ax.set_ylim(0.1,1.15)
boxes=[('scRNA-seq: GSE131907\n+ GSE274934 (raw UMI,\nharmonized genes)',0.0,'#e8f0fb'),('Atlas and\nepithelial reclustering',1.75,'#e8f0fb'),('Malignant epithelium\n(author labels + CNV)',3.5,'#fbe9e4'),
       ('BACH1 expression\ntumour vs normal',5.25,'#fbe9e4'),('BACH1 score–hypoxia\npatient and cell level',7.0,'#efeafb'),('Validation: LuCA,\nTCGA, state context;\ncandidate regulation',8.6,'#e6f6ef')]
for t,x,c in boxes:
    ax.add_patch(FancyBboxPatch((x,0.2),1.45 if x<8.6 else 1.4,0.85,boxstyle='round,pad=0.02,rounding_size=0.08',fc=c,ec='#888888',lw=0.5)); ax.text(x+(0.72 if x<8.6 else 0.7),0.62,t,ha='center',va='center',fontsize=5.2)
for x in [1.47,3.22,4.97,6.72,8.47]: ax.annotate('',xy=(x+0.24,0.62),xytext=(x+0.02,0.62),arrowprops=dict(arrowstyle='-|>',lw=0.6,color='#555555'))
panel(ax,'a',x=-0.02,y=0.95)
# b atlas UMAP
ax=fig.add_subplot(G[1,0:3]); rng=np.random.default_rng(0); o=rng.permutation(len(a))
ax.scatter(a.umap1.values[o],a.umap2.values[o],s=0.15,c=a.major_celltype_auto.astype(str).map(CT).values[o],rasterized=True,lw=0)
for ct,g in a.groupby('major_celltype_auto',observed=True): ax.text(g.umap1.median(),g.umap2.median(),ct,fontsize=5.5,ha='center',va='center',bbox=dict(fc='white',ec='none',alpha=0.6,pad=0.3))
ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('UMAP 1');ax.set_ylabel('UMAP 2'); ax.set_title(f'Integrated atlas ({len(a):,} cells, 31 samples)'); panel(ax,'b',x=-0.08)
# c broad markers
ax=fig.add_subplot(G[1,3:6]); mk=['EPCAM','KRT18','KRT19','CD3D','NKG7','LYZ','CD68','MS4A1','CD79A','JCHAIN','MZB1','COL1A1','DCN','TPSAB1','CPA3','PECAM1','VWF']
order=['Epithelial','T/NK','Myeloid','B','Plasma','Fibroblast','Mast','Endothelial']
mean=P[mk].groupby(a.major_celltype_auto.astype(str).values).mean().loc[order]; frac=(P[mk]>0).groupby(a.major_celltype_auto.astype(str).values).mean().loc[order]
sc=dotplot(ax,(mean-mean.min())/(mean.max()-mean.min()),frac,cmap='Reds',vmax=1,size_max=28); ax.set_title('Canonical markers'); panel(ax,'c',x=-0.25)
cb=fig.colorbar(sc,ax=ax,fraction=0.03,pad=0.02); cb.set_label('Scaled mean',fontsize=5.5); cb.ax.tick_params(labelsize=5)
# d epithelial UMAP by Leiden cluster
ax=fig.add_subplot(G[2,0:2]); cl=e.epi_leiden_r0_6.astype(int)
cmap=plt.get_cmap('tab20'); cols=[mpl.colors.to_hex(cmap(i%20)) if i<20 else mpl.colors.to_hex(plt.get_cmap('tab20b')(i%20)) for i in range(26)]
ax.scatter(e.umap1,e.umap2,s=0.3,c=[cols[i] for i in cl],rasterized=True,lw=0)
for k,g in e.groupby(cl):
    if len(g)>=200: ax.text(g.umap1.median(),g.umap2.median(),str(k),fontsize=5.5,ha='center',va='center',fontweight='bold')
ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('UMAP 1');ax.set_ylabel('UMAP 2'); ax.set_title(f'Epithelial Leiden clusters (n=26)'); panel(ax,'d',x=-0.1)
# e malignant vs non-malignant UMAP
ax=fig.add_subplot(G[2,2:4]); grp=np.where(e.primary,'Malignant',np.where(e.sample_origin=='nLung','Normal lung','Tumour, non-malignant'))
gc_={'Malignant':'#d1495b','Tumour, non-malignant':'#9fb7d9','Normal lung':'#bdbdbd'}
for k in ['Normal lung','Tumour, non-malignant','Malignant']:
    mm=grp==k; ax.scatter(e.umap1[mm],e.umap2[mm],s=0.3,c=gc_[k],rasterized=True,lw=0,label=f'{k} ({mm.sum():,})')
ax.legend(markerscale=8,loc='upper left',bbox_to_anchor=(0,-0.02),fontsize=5.3,handletextpad=0.1); ax.set_xticks([]);ax.set_yticks([]); ax.set_title('Malignant definition'); panel(ax,'e',x=-0.1)
# f cluster composition
ax=fig.add_subplot(G[2,4:6]); S=pd.read_csv('res/T_epi_cluster_summary.csv',index_col=0)
comp=pd.crosstab(cl,grp,normalize='index')[['Malignant','Tumour, non-malignant','Normal lung']]*100
y=np.arange(len(comp)); left=np.zeros(len(comp))
for k in comp.columns: ax.barh(y,comp[k],left=left,color=gc_[k],height=0.8,lw=0); left+=comp[k].values
ax.set_yticks(y); ax.set_yticklabels([str(i) for i in comp.index],fontsize=4.8)
ax2=ax.twinx(); ax2.set_ylim(ax.get_ylim()); ax2.set_yticks(y); ax2.set_yticklabels([f'{S.loc[i,"n_patients"]} pts, max {S.loc[i,"largest_patient_fraction"]*100:.0f}%' for i in comp.index],fontsize=4.3); ax2.spines['right'].set_visible(False); ax2.tick_params(length=0)
ax.set_ylim(len(comp)-0.5,-0.5); ax2.set_ylim(len(comp)-0.5,-0.5); ax.set_xlabel('% of cluster cells'); ax.set_xlim(0,100); ax.set_ylabel('Cluster'); ax.set_title('Cluster composition'); panel(ax,'f',x=-0.3)
# g marker dotplot by cluster (scaled)
G3=G[3,:].subgridspec(1,3,width_ratios=[1,0.42,1],wspace=0.05)
ax=fig.add_subplot(G3[0,0]); mk2=['EPCAM','KRT8','KRT18','KRT19','SFTPC','NAPSA','LAMP3','AGER','SCGB1A1','FOXJ1','CAPS','KRT5','TP63','KRT17','CEACAM5','CEACAM6','MDK','S100P','KRT6A','MKI67','TOP2A']
keep=S.index[S.n_cells>=200]
mean=E[mk2].groupby(cl.values).mean().loc[keep]; frac=(E[mk2]>0).groupby(cl.values).mean().loc[keep]
mean.index=[f'{i} ({comp.loc[i,"Malignant"]:.0f}% mal.)' for i in keep]; frac.index=mean.index
sc=dotplot(ax,(mean-mean.min())/(mean.max()-mean.min()),frac,cmap='Reds',vmax=1,size_max=22); ax.set_title('Lineage and malignancy-associated markers by cluster'); ax.tick_params(axis='y',labelsize=5); panel(ax,'g',x=-0.32)
for xv in [3.5,10.5,13.5]: ax.axvline(xv,color='#cccccc',lw=0.5)
# h by annotation group
ax=fig.add_subplot(G3[0,2]); vc=e.annot_split.value_counts(); grpk=[g for g in ['Normal lung: AT2','Normal lung: AT1','Normal lung: Club/secretory','Normal lung: Ciliated','Tumour, non-malignant: AT2','Tumour, non-malignant: AT1','Tumour, non-malignant: Club/secretory','Tumour, non-malignant: Ciliated','Tumour, non-malignant: Epithelial core','Tumour, non-malignant: Stress-associated','Tumour, non-malignant: EMT/stromal-like','Malignant: AT2-like','Malignant: Epithelial core','Malignant: Stress-associated','Malignant: Proliferative','Malignant: Ciliated-like'] if vc.get(g,0)>=50]
mean=E[mk2].groupby(e.annot_split.values).mean().loc[grpk]; frac=(E[mk2]>0).groupby(e.annot_split.values).mean().loc[grpk]
ab=lambda g:g.replace('Normal lung: ','NL ').replace('Tumour, non-malignant: ','T-NM ').replace('Malignant: ','MAL ')
mean.index=[f'{ab(g)} ({vc[g]:,})' for g in grpk]; frac.index=mean.index
sc=dotplot(ax,(mean-mean.min())/(mean.max()-mean.min()),frac,cmap='Reds',vmax=1,size_max=22); ax.set_title('Same markers by annotation'); ax.tick_params(axis='y',labelsize=5); panel(ax,'h',x=-0.55)
for xv in [3.5,10.5,13.5]: ax.axvline(xv,color='#cccccc',lw=0.5)
size_legend(ax,size_max=22,loc=(1.02,0.0))
save(fig,'fig/Figure1')
