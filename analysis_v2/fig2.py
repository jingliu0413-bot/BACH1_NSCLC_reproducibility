from sty import *
import matplotlib.gridspec as gs
a=pd.read_pickle('res/atlas_obs_bach1.pkl'); e=pd.read_pickle('res/epi_obs_annot.pkl'); m=pd.read_pickle('in/rev_mal_obs.pkl')
T2=pd.read_csv('res/T_bach1_paired_tumour_normal_pseudobulk.csv'); pb=pd.read_csv('res/T_bach1_epithelial_category_patient_pseudobulk.csv')
fig=plt.figure(figsize=(7.2,5.4)); G=gs.GridSpec(2,3,figure=fig,hspace=0.55,wspace=0.75,width_ratios=[1.05,1.25,0.95])
order=['Epithelial','T/NK','Myeloid','B','Plasma','Fibroblast','Mast','Endothelial']
a['grp']=np.where(a.dataset=='GSE274934','GSE274934\ntumour',np.where(a.sample_origin=='nLung','GSE131907\nnormal lung','GSE131907\ntumour'))
cols=['GSE131907\nnormal lung','GSE131907\ntumour','GSE274934\ntumour']
pct=a.groupby(['major_celltype_auto','grp'],observed=True).BACH1.apply(lambda x:(x>0).mean()).unstack().loc[order,cols]
mean=a.groupby(['major_celltype_auto','grp'],observed=True).BACH1.mean().unstack().loc[order,cols]
ax=fig.add_subplot(G[0,0]); sc=dotplot(ax,mean,pct,cmap='Reds',size_max=90); ax.set_xticklabels(['Normal\nGSE\n131907','Tumour\nGSE\n131907','Tumour\nGSE\n274934'],rotation=0,fontstyle='normal',fontsize=5)
for i in range(len(order)):
    for j in range(3): ax.text(j+0.28,i-0.32,f'{pct.iloc[i,j]*100:.0f}%',fontsize=4.4,va='center',color='#444444')
cb=fig.colorbar(sc,ax=ax,fraction=0.05,pad=0.08); cb.set_label('Mean log-norm BACH1',fontsize=5.5); cb.ax.tick_params(labelsize=5)
ax.set_title('BACH1 by cell type and tissue'); panel(ax,'a',x=-0.45)
# b paired differences % detected (10 paired GSE131907 patients)
ax=fig.add_subplot(G[0,1]); g7=a[a.dataset=='GSE131907']
pairs=g7.groupby('patient',observed=True).sample_origin.nunique(); pp=pairs[pairs==2].index
rows=[]
for i,ct in enumerate(order):
    d=g7[(g7.major_celltype_auto==ct)&g7.patient.isin(pp)]
    q=d.groupby(['patient','sample_origin'],observed=True).agg(pct=('BACH1',lambda x:(x>0).mean()*100),n=('BACH1','size')).reset_index(); q=q[q.n>=10]
    w=q.pivot(index='patient',columns='sample_origin',values='pct').dropna(); dlt=(w['tLung']-w['nLung']).values
    ax.scatter(dlt,np.full(len(dlt),i)+np.random.default_rng(i).uniform(-0.15,0.15,len(dlt)),s=7,c=CT[ct],lw=0,alpha=0.85)
    ax.plot([np.median(dlt)]*2,[i-0.3,i+0.3],color=INK,lw=1.2)
    r=T2[(T2.cell_type==ct)&(T2.metric=='pct')]
    if len(r): ax.text(27,i,f"{int(r.n_tumour_higher.iloc[0])}/{int(r.n_pairs.iloc[0])}, FDR {r.bh_fdr.iloc[0]:.2g}",fontsize=4.8,va='center')
ax.set_xlim(-28,45); ax.set_xticks([-20,0,20]); ax.axvline(0,color=GREY,lw=0.6,ls='--'); ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.invert_yaxis()
ax.set_xlabel('Tumour − normal lung\nBACH1-detected cells (percentage points)'); ax.set_title('Paired patients (GSE131907, n≤10)'); panel(ax,'b',x=-0.35)
# c epithelial categories per patient
ax=fig.add_subplot(G[0,2]); cats=['Epithelial (normal lung)','Epithelial (tumour, non-malignant)','Malignant epithelial']; xl=['Normal\nlung','Tumour\nnon-mal.','Malignant']
for ds in ['GSE131907','GSE274934']:
    q=pb[pb.dataset==ds].pivot(index='patient',columns='epi_cat',values='pct').reindex(columns=cats)
    for p,r in q.iterrows():
        xs=[i for i,c in enumerate(cats) if not np.isnan(r[c])]; ys=[r[cats[i]] for i in xs]
        ax.plot(np.array(xs)+(0.08 if ds=='GSE274934' else 0),ys,'-o',color=DS[ds],ms=2.5,lw=0.5,alpha=0.8)
for i,c in enumerate(cats):
    v=pb[pb.epi_cat==c].pct; ax.plot([i-0.25,i+0.25],[v.median()]*2,color=INK,lw=1.2)
ax.set_xticks(range(3)); ax.set_xticklabels(xl,fontsize=5.2); ax.set_xlim(-0.4,2.4); ax.set_ylabel('BACH1-detected cells (%)'); ax.set_title('Epithelial compartments')
ax.text(0.02,0.98,'GSE131907: malignant > paired\nnormal lung, 9/9, P=0.0039;\ndepth-adjusted OR 1.63',transform=ax.transAxes,fontsize=5,va='top')
ax.plot([],[],'-o',color=DS['GSE131907'],ms=2.5,label='GSE131907'); ax.plot([],[],'-o',color=DS['GSE274934'],ms=2.5,label='GSE274934'); ax.legend(loc='upper left',bbox_to_anchor=(0,0.78),fontsize=5)
panel(ax,'c',x=-0.3)
# d epithelial clusters
ax=fig.add_subplot(G[1,0:2]); S=pd.read_csv('res/T_epi_cluster_summary.csv',index_col=0); S=S[S.n_cells>=200]
cm=plt.get_cmap('Reds'); colors=[cm(0.2+0.75*v/100) for v in S.pct_primary_malignant]
ax.bar(range(len(S)),S.pct_BACH1_detected,color=colors,width=0.75,lw=0)
ax.set_xticks(range(len(S))); ax.set_xticklabels(S.index,fontsize=5.5); ax.set_xlabel('Epithelial Leiden cluster'); ax.set_ylabel('BACH1-detected cells (%)')
for i,(k,r) in enumerate(S.iterrows()): ax.text(i,r.pct_BACH1_detected+0.6,f'{r.pct_normal_lung:.0f}' if r.pct_normal_lung>=5 else '',ha='center',fontsize=4.5,color='#666666')
sm=mpl.cm.ScalarMappable(cmap=mpl.colors.LinearSegmentedColormap.from_list('r',[cm(0.2),cm(0.95)]),norm=mpl.colors.Normalize(0,100)); cb=fig.colorbar(sm,ax=ax,fraction=0.02,pad=0.01); cb.set_label('% malignant cells',fontsize=5.5); cb.ax.tick_params(labelsize=5)
ax.set_title('BACH1 detection across epithelial clusters (numbers: % normal-lung cells)'); panel(ax,'d',x=-0.08)
# e malignant UMAP
ax=fig.add_subplot(G[1,2]); o=np.argsort(m.BACH1_expr.values)
s=ax.scatter(m.umap1.values[o],m.umap2.values[o],c=m.BACH1_expr.values[o],s=0.4,cmap='magma_r',vmin=0,vmax=np.quantile(m.BACH1_expr[m.BACH1_expr>0],0.95),rasterized=True,lw=0)
ax.set_xticks([]);ax.set_yticks([]); ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2'); ax.set_title(f'BACH1 in malignant cells (n={len(m):,}; 19.3% detected)')
cb=fig.colorbar(s,ax=ax,fraction=0.04,pad=0.02); cb.set_label('Log-norm BACH1',fontsize=5.5); cb.ax.tick_params(labelsize=5); panel(ax,'e',x=-0.12)
save(fig,'fig/Figure2')
